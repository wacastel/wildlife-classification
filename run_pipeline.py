import os
import ijson
from PIL import Image
from transformers import pipeline
# Import the evaluation function we wrote earlier
from evaluate_model import evaluate_and_plot 

class SanitizeStream:
    """
    A file-like wrapper that intercepts read() calls, handles chunk boundaries,
    and aggressively sanitizes invalid JSON 'NaN' values into 'null'.
    """
    def __init__(self, file_obj):
        self.file_obj = file_obj
        self.buffer = b""

    def read(self, size=-1):
        # ijson sometimes asks to read everything (size=-1). 
        # We enforce a 64KB chunk size to protect your Mac's RAM.
        if size == -1:
            size = 65536 
            
        chunk = self.file_obj.read(size)
        
        # If we hit the end of the file and the buffer is empty, close out.
        if not chunk and not self.buffer:
            return b""
            
        # Prepend any held-back bytes from the previous chunk
        data = self.buffer + chunk
        
        # Aggressively replace ALL instances of NaN.
        # (In the Serengeti dataset, the string "NaN" won't appear organically in filenames)
        data = data.replace(b'NaN', b'null')
        
        # To prevent chunk boundaries from splitting the word "NaN" 
        # (e.g., chunk ends in "Na", next starts with "N"), 
        # we hold back the last 3 bytes for the next read cycle.
        if chunk and len(data) > 3:
            self.buffer = data[-3:]
            return data[:-3]
        else:
            self.buffer = b""
            return data

def build_ground_truth_lookup(lila_metadata_path):
    print(f"Streaming ground truth metadata from {lila_metadata_path} (This might take a minute, but your RAM is safe)...")
    
    categories = {}
    images = {}
    truth_lookup = {}

    # 1. Stream the Categories
    print("Extracting categories...")
    with open(lila_metadata_path, 'rb') as f:
        # Wrap our file in the custom stream sanitizer
        sanitized_f = SanitizeStream(f)
        for cat in ijson.items(sanitized_f, 'categories.item'):
            categories[cat['id']] = cat['name'].lower()
            
    # 2. Stream the Images
    print("Extracting image filenames...")
    with open(lila_metadata_path, 'rb') as f:
        sanitized_f = SanitizeStream(f)
        for img in ijson.items(sanitized_f, 'images.item'):
            images[img['id']] = img['file_name']
            
    # 3. Stream the Annotations
    print("Extracting annotations and building final lookup table...")
    with open(lila_metadata_path, 'rb') as f:
        sanitized_f = SanitizeStream(f)
        for ann in ijson.items(sanitized_f, 'annotations.item'):
            img_id = ann['image_id']
            cat_id = ann['category_id']
            
            if img_id in images and cat_id in categories:
                filename = images[img_id]
                animal_name = categories[cat_id]
                
                # Format the key to exactly match our local cropped filenames
                flat_filename = "cropped_" + filename.replace("/", "_")
                truth_lookup[flat_filename] = animal_name
                
    print(f"Success! Built lookup table for {len(truth_lookup)} labeled images.")
    
    return truth_lookup

def run_end_to_end_evaluation(crop_folder, truth_lookup):
    print("\nInitializing CLIP Zero-Shot Classifier...")
    # We use a slightly larger, more capable CLIP model here for better wildlife accuracy
    classifier = pipeline("zero-shot-image-classification", model="openai/clip-vit-large-patch14")
    
    # The classes we want CLIP to choose from (The prompts)
    inference_classes = ["lion", "cheetah", "leopard", "zebra", "impala", "elephant", "human", "empty", "gazellegrants"]
    
    # The classes for our evaluation matrix (Adding 'unknown' to handle low-confidence overrides)
    eval_classes = inference_classes + ["unknown"]
    
    y_true = []
    y_pred = []

    print("\nStarting Inference on Stage 1 Crops...")
    for filename in os.listdir(crop_folder):
        if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
            
        # We just check the raw "cropped_..." filename against our flattened dictionary keys.
        if filename not in truth_lookup:
            print(f"Warning: No ground truth found for {filename}. Skipping.")
            continue
            
        actual_label = truth_lookup[filename]
        
        # Ensure the actual label is in our target classes, otherwise group as 'empty' or ignore
        if actual_label not in inference_classes:
             print(f"Skipped {filename} | Reason: True label '{actual_label}' is not in inference_classes.")
             continue

        img_path = os.path.join(crop_folder, filename)
        
        try:
            image = Image.open(img_path)
            # Run CLIP inference using only the animal labels
            results = classifier(image, candidate_labels=inference_classes)
            
            # Grab the highest confidence prediction and its score
            predicted_label = results[0]['label'] 
            confidence = results[0]['score']
            
            # --- THE CONFIDENCE THRESHOLD LOGIC ---
            # If the model is less than 70% sure, override the prediction to prevent false logging
            if confidence < 0.70:
                predicted_label = "unknown"
            
            # Store the results
            y_true.append(actual_label)
            y_pred.append(predicted_label)
            
            print(f"Analyzed {filename} | True: {actual_label:<13} | Pred: {predicted_label:<13} (Conf: {confidence:.2f})")
            
        except Exception as e:
            print(f"Failed to process {filename}: {e}")

    # Finally, pass the collected arrays to our plotting script!
    # We pass 'eval_classes' here so the Confusion Matrix includes the 'unknown' row/column
    print("\nGenerating Evaluation Metrics...")
    evaluate_and_plot(y_true, y_pred, eval_classes)

if __name__ == "__main__":
    # 1. Update this to wherever you saved the Serengeti metadata JSON
    LILA_METADATA_FILE = "SnapshotSerengeti_S1-11_v2.1.json" 
    CROP_FOLDER = "./stage1_crops"
    
    # Run the pipeline
    truth_dict = build_ground_truth_lookup(LILA_METADATA_FILE)
    run_end_to_end_evaluation(CROP_FOLDER, truth_dict)
