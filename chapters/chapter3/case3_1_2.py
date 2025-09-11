# Emotion Recognition Evaluation Metrics
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import numpy as np
from tqdm import tqdm

def evaluate_emotion_recognition(y_true, y_pred):
    """Evaluate emotion recognition model with ACC, Macro and Micro PRF"""
    # Calculate accuracy
    accuracy = accuracy_score(y_true, y_pred)
    
    # Calculate Macro-averaged PRF
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='macro', zero_division=0
    )
    
    # Calculate Micro-averaged PRF
    micro_precision, micro_recall, micro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='micro', zero_division=0
    )
    
    # Print results
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro Precision: {macro_precision:.4f}")
    print(f"Macro Recall: {macro_recall:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Micro Precision: {micro_precision:.4f}")
    print(f"Micro Recall: {micro_recall:.4f}")
    print(f"Micro F1: {micro_f1:.4f}")
    
    return {
        'accuracy': accuracy,
        'macro_precision': macro_precision,
        'macro_recall': macro_recall,
        'macro_f1': macro_f1,
        'micro_precision': micro_precision,
        'micro_recall': micro_recall,
        'micro_f1': micro_f1
    }

def generate_sample_predictions(n_samples=1000, n_classes=3):
    """Generate sample predictions for demonstration"""
    # Generate random true labels
    y_true = np.random.randint(0, n_classes, n_samples)
    
    # Generate predictions with some noise (simulating model predictions)
    noise_level = 0.2
    y_pred = y_true.copy()
    
    # Add noise to predictions
    for i in tqdm(range(n_samples), desc="Generating predictions"):
        if np.random.random() < noise_level:
            y_pred[i] = np.random.randint(0, n_classes)
    
    return y_true, y_pred

if __name__ == '__main__':
    # Test the evaluation function
    print("Testing emotion recognition evaluation metrics...")

    # Generate sample data
    y_true, y_pred = generate_sample_predictions(n_samples=1000, n_classes=3)

    # Evaluate the model
    results = evaluate_emotion_recognition(y_true, y_pred)

    print(f"\nEvaluation completed successfully!")
    print(f"Total samples: {len(y_true)}")
    print(f"Number of classes: 3")