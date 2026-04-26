import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np

def evaluate_and_plot(y_true, y_pred, class_names):
    """
    Calculates ML metrics and plots a confusion matrix.
    
    y_true: List of actual labels (from LILA BC ground truth)
    y_pred: List of predicted labels (from your CLIP model)
    class_names: List of all possible categories in order
    """
    
    # 1. Print the Classification Report (Precision, Recall, F1)
    print("\n--- Classification Report ---")
    
    # ADD the labels parameter here:
    print(classification_report(y_true, y_pred, labels=class_names, target_names=class_names, zero_division=0))
    
    
    # 2. Calculate the Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=class_names)
    
    # 3. Plotting the Confusion Matrix
    plt.figure(figsize=(10, 8))
    
    # Create a heatmap using Seaborn
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, 
                yticklabels=class_names,
                linewidths=1, linecolor='black')
    
    # Formatting the plot
    plt.title('Zero-Shot Model Confusion Matrix', fontsize=16, pad=20)
    plt.ylabel('Actual (Ground Truth)', fontsize=14, weight='bold')
    plt.xlabel('Predicted (Model Output)', fontsize=14, weight='bold')
    
    # Rotate x-axis labels for better readability
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    
    # Save the plot to disk
    plt.savefig('confusion_matrix_results.png', dpi=300)
    print("Saved confusion matrix plot to 'confusion_matrix_results.png'")
    
    # Display the plot in a window
    plt.show()

# --- Mock Data to Test the Script ---
if __name__ == "__main__":
    # We will use this to test the plotting logic before running the real model
    target_classes = ["lion", "cheetah", "zebra", "empty"]
    
    # Mocking 10 images of ground truth from LILA BC
    mock_actual_labels = ["lion", "lion", "cheetah", "zebra", "zebra", "zebra", "empty", "empty", "empty", "empty"]
    
    # Mocking what CLIP might predict (Notice a few mistakes we intentionally introduced)
    mock_predicted_labels = ["lion", "cheetah", "cheetah", "zebra", "zebra", "lion", "empty", "empty", "zebra", "empty"]
    
    evaluate_and_plot(mock_actual_labels, mock_predicted_labels, target_classes)
