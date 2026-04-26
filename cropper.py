import json
import requests
from PIL import Image
from io import BytesIO
import os

# The unified base URLs for LILA BC. We'll use Google Cloud Storage here.
BASE_URL = "https://storage.googleapis.com/public-datasets-lila/snapshotserengeti-unzipped/"

def extract_and_crop_animals(json_path, output_dir, max_images=5, conf_threshold=0.85):
    os.makedirs(output_dir, exist_ok=True)

    print("Loading JSON... (If your machine hangs here, we need to switch to an iterative parser like 'ijson')")
    with open(json_path, 'r') as f:
        data = json.load(f)

    print("JSON loaded successfully. Hunting for animals...")
    processed_count = 0

    # The MD format stores images in a list under the 'images' key
    for image_data in data['images']:
        if processed_count >= max_images:
            break

        # Skip frames where wind blew the grass and nothing was detected
        if 'detections' not in image_data or not image_data['detections']:
            continue

        for detection in image_data['detections']:
            # MegaDetector Categories: '1': Animal, '2': Person, '3': Vehicle
            # Note: Depending on the MD version, category might be an int or a string
            if str(detection['category']) == '1' and detection['conf'] >= conf_threshold:

                # 1. Fetch the image from the cloud into RAM
                img_url = BASE_URL + image_data['file']
                print(f"Fetching: {img_url}")
                response = requests.get(img_url)

                if response.status_code != 200:
                    print(f"Failed to download {img_url}. Skipping.")
                    continue

                # 2. Open the image and get its absolute pixel dimensions
                img = Image.open(BytesIO(response.content))
                img_width, img_height = img.size

                # 3. The Bounding Box Math
                # MD returns normalized [xmin, ymin, width, height] (values between 0.0 and 1.0)
                # PIL's crop() expects absolute [left, top, right, bottom]
                bbox = detection['bbox']
                xmin_ratio, ymin_ratio, w_ratio, h_ratio = bbox

                left = xmin_ratio * img_width
                top = ymin_ratio * img_height
                right = (xmin_ratio + w_ratio) * img_width
                bottom = (ymin_ratio + h_ratio) * img_height

                # 4. Crop the image strictly to the animal
                cropped_img = img.crop((left, top, right, bottom))
                
                # 5. Save it locally
                # Flatten the directory structure by replacing slashes with underscores
                filename = image_data['file'].replace("/", "_")
                output_path = os.path.join(output_dir, f"cropped_{filename}")

                cropped_img.save(output_path)
                print(f"Success: Saved cropped animal to {output_path}\n")

                processed_count += 1
                
                # We found the animal in this frame, break to move to the next image
                break 

if __name__ == "__main__":
    # Point this to your massive 4.8GB downloaded file
    MEGADETECTOR_FILE = "snapshot-serengeti-2025-03-22-v1000.0.0-redwood_detections.filtered.json" 
    OUTPUT_FOLDER = "./stage1_crops"
    
    extract_and_crop_animals(
        json_path=MEGADETECTOR_FILE, 
        output_dir=OUTPUT_FOLDER, 
        max_images=5,       # Keeping it small for the first test run
        conf_threshold=0.90 # Only crop if MD is 90% sure it's an animal
    )
