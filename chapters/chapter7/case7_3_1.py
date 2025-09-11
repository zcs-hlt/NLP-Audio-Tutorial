# WER (Word Error Rate) Evaluation System
import numpy as np
from tqdm import tqdm

# External package for WER calculation
try:
    import jiwer
    JIWER_AVAILABLE = True
except ImportError:
    JIWER_AVAILABLE = False
    print("Warning: jiwer package not available. Only manual WER calculation will be used.")

class WEREvaluator:
    """WER (Word Error Rate) evaluator with manual and external package implementations"""
    
    def __init__(self, use_external_package=True):
        self.use_external_package = use_external_package and JIWER_AVAILABLE
        if self.use_external_package:
            print("Using jiwer package for WER calculation")
        else:
            print("Using manual DP implementation for WER calculation")
    
    def compute_wer_manual(self, predicted, target):
        """Manual WER calculation using dynamic programming"""
        pred_words = predicted.lower().split()
        target_words = target.lower().split()
        
        # Handle empty cases
        if len(target_words) == 0:
            return 1.0 if len(pred_words) > 0 else 0.0
        if len(pred_words) == 0:
            return 1.0
        
        # Create DP table
        m, n = len(pred_words), len(target_words)
        dp = np.zeros((m + 1, n + 1))
        
        # Initialize first row and column
        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j
        
        # Fill DP table
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if pred_words[i-1] == target_words[j-1]:
                    dp[i][j] = dp[i-1][j-1]
                else:
                    dp[i][j] = min(
                        dp[i-1][j] + 1,      # deletion
                        dp[i][j-1] + 1,      # insertion
                        dp[i-1][j-1] + 1     # substitution
                    )
        
        # WER = edit distance / number of words in target
        wer = dp[m][n] / len(target_words)
        return wer
    
    def compute_wer_external(self, predicted, target):
        """WER calculation using external package (jiwer)"""
        if not JIWER_AVAILABLE:
            raise ImportError("jiwer package not available")
        
        # Calculate WER using jiwer
        wer = jiwer.wer(target, predicted)
        return wer
    
    def compute_wer(self, predicted, target):
        """Compute WER using specified method"""
        if self.use_external_package:
            return self.compute_wer_external(predicted, target)
        else:
            return self.compute_wer_manual(predicted, target)
    
    def compute_wer_batch(self, predictions, targets):
        """Compute WER for a batch of predictions and targets"""
        wers = []
        
        for pred, target in tqdm(zip(predictions, targets), 
                                total=len(predictions), 
                                desc="Computing WER"):
            wer = self.compute_wer(pred, target)
            wers.append(wer)
        
        return wers
    
    def compute_wer_statistics(self, predictions, targets):
        """Compute WER statistics for a batch"""
        wers = self.compute_wer_batch(predictions, targets)
        
        stats = {
            'mean_wer': np.mean(wers),
            'std_wer': np.std(wers),
            'min_wer': np.min(wers),
            'max_wer': np.max(wers),
            'median_wer': np.median(wers),
            'perfect_matches': sum(1 for wer in wers if wer == 0.0),
            'total_samples': len(wers)
        }
        
        return stats, wers

class ASREvaluator:
    """ASR evaluator with WER calculation"""
    
    def __init__(self, model, vocab, device, use_external_package=True):
        self.model = model
        self.vocab = vocab
        self.device = device
        self.idx_to_char = {idx: char for char, idx in vocab.items()}
        self.wer_evaluator = WEREvaluator(use_external_package)
    
    def evaluate(self, test_loader):
        """Evaluate model performance"""
        self.model.eval()
        
        all_predictions = []
        all_targets = []
        all_pred_texts = []
        all_target_texts = []
        
        print("Evaluating model...")
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Processing batches"):
                features = batch['features'].to(self.device)
                text_indices = batch['text_indices'].to(self.device)
                feature_lengths = batch['feature_lengths'].to(self.device)
                text_lengths = batch['text_lengths'].to(self.device)
                
                # Forward pass
                logits = self.model(features, feature_lengths)
                
                # Decode
                decoded = self.model.decode(logits, feature_lengths)
                
                # Process each sample in batch
                for i, pred_seq in enumerate(decoded):
                    true_seq = text_indices[i, :text_lengths[i]].cpu().numpy()
                    
                    # Convert to text
                    pred_text = self.indices_to_text(pred_seq)
                    true_text = self.indices_to_text(true_seq)
                    
                    all_predictions.append(pred_seq)
                    all_targets.append(true_seq)
                    all_pred_texts.append(pred_text)
                    all_target_texts.append(true_text)
        
        # Compute WER statistics
        print("Computing WER statistics...")
        wer_stats, wers = self.wer_evaluator.compute_wer_statistics(all_pred_texts, all_target_texts)
        
        return {
            'wer_stats': wer_stats,
            'individual_wers': wers,
            'predictions': all_predictions,
            'targets': all_targets,
            'pred_texts': all_pred_texts,
            'target_texts': all_target_texts
        }
    
    def indices_to_text(self, indices):
        """Convert indices to text"""
        text = ""
        for idx in indices:
            if idx in self.idx_to_char and self.idx_to_char[idx] != '<blank>':
                text += self.idx_to_char[idx]
        return text
    
    def compare_wer_methods(self, predictions, targets):
        """Compare manual vs external package WER calculation"""
        print("Comparing WER calculation methods...")
        
        # Manual calculation
        manual_evaluator = WEREvaluator(use_external_package=False)
        manual_wers = manual_evaluator.compute_wer_batch(predictions, targets)
        manual_mean = np.mean(manual_wers)
        
        # External package calculation (if available)
        if JIWER_AVAILABLE:
            external_evaluator = WEREvaluator(use_external_package=True)
            external_wers = external_evaluator.compute_wer_batch(predictions, targets)
            external_mean = np.mean(external_wers)
            
            # Compare results
            diff = abs(manual_mean - external_mean)
            print(f"Manual WER mean: {manual_mean:.6f}")
            print(f"External WER mean: {external_mean:.6f}")
            print(f"Difference: {diff:.6f}")
            
            return {
                'manual_mean': manual_mean,
                'external_mean': external_mean,
                'difference': diff,
                'manual_wers': manual_wers,
                'external_wers': external_wers
            }
        else:
            print(f"Manual WER mean: {manual_mean:.6f}")
            print("External package not available for comparison")
            return {
                'manual_mean': manual_mean,
                'external_mean': None,
                'difference': None,
                'manual_wers': manual_wers,
                'external_wers': None
            }

if __name__ == '__main__':
    # Test WER evaluation system
    print("Testing WER evaluation system...")
    
    # Create sample data
    sample_predictions = [
        "hello world",
        "how are you",
        "good morning",
        "thank you very much",
        "see you later"
    ]
    
    sample_targets = [
        "hello world",
        "how are you doing",
        "good morning",
        "thank you",
        "see you tomorrow"
    ]
    
    print(f"Sample predictions: {sample_predictions}")
    print(f"Sample targets: {sample_targets}")
    
    # Test manual WER calculation
    print("\n=== Testing Manual WER Calculation ===")
    manual_evaluator = WEREvaluator(use_external_package=False)
    
    for i, (pred, target) in enumerate(zip(sample_predictions, sample_targets)):
        wer = manual_evaluator.compute_wer(pred, target)
        print(f"Sample {i+1}: WER = {wer:.4f}")
        print(f"  Prediction: '{pred}'")
        print(f"  Target: '{target}'")
    
    # Test batch WER calculation
    print("\n=== Testing Batch WER Calculation ===")
    wer_stats, wers = manual_evaluator.compute_wer_statistics(sample_predictions, sample_targets)
    
    print(f"WER Statistics:")
    print(f"  Mean WER: {wer_stats['mean_wer']:.4f}")
    print(f"  Std WER: {wer_stats['std_wer']:.4f}")
    print(f"  Min WER: {wer_stats['min_wer']:.4f}")
    print(f"  Max WER: {wer_stats['max_wer']:.4f}")
    print(f"  Median WER: {wer_stats['median_wer']:.4f}")
    print(f"  Perfect matches: {wer_stats['perfect_matches']}/{wer_stats['total_samples']}")
    
    # Test external package WER calculation (if available)
    if JIWER_AVAILABLE:
        print("\n=== Testing External Package WER Calculation ===")
        external_evaluator = WEREvaluator(use_external_package=True)
        
        for i, (pred, target) in enumerate(zip(sample_predictions, sample_targets)):
            wer = external_evaluator.compute_wer(pred, target)
            print(f"Sample {i+1}: WER = {wer:.4f}")
        
        # Compare methods
        print("\n=== Comparing WER Calculation Methods ===")
        comparison = external_evaluator.compare_wer_methods(sample_predictions, sample_targets)
        
        if comparison['external_mean'] is not None:
            print(f"Method comparison completed successfully!")
            print(f"Difference between methods: {comparison['difference']:.6f}")
        else:
            print("External package not available for comparison")
    else:
        print("\n=== External Package Not Available ===")
        print("jiwer package not installed. Only manual calculation available.")
        print("To install: pip install jiwer")
    
    # Test edge cases
    print("\n=== Testing Edge Cases ===")
    edge_cases = [
        ("", ""),  # Empty strings
        ("hello", ""),  # Empty target
        ("", "hello"),  # Empty prediction
        ("hello world", "hello world"),  # Perfect match
        ("abc def", "xyz uvw"),  # Complete mismatch
    ]
    
    for i, (pred, target) in enumerate(edge_cases):
        wer = manual_evaluator.compute_wer(pred, target)
        print(f"Edge case {i+1}: WER = {wer:.4f}")
        print(f"  Prediction: '{pred}'")
        print(f"  Target: '{target}'")
    
    print(f"\nWER evaluation system test completed successfully!")
