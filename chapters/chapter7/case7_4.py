# Complete ASR Training System
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import json
import math
import argparse
from pathlib import Path
from tqdm import tqdm

# Import modules from previous sections
from case7_1_2 import SLUEVoxCelebASRDataset, SLUEVoxCelebASRDataProcessor, AudioFeatureExtractor, ASRConfig
from case7_2_1 import CTCNetwork, CTCBeamSearch
from case7_3_1 import WEREvaluator, ASREvaluator

class OptimizedCTCNetwork(nn.Module):
    """Optimized CTC network with Transformer architecture"""
    
    def __init__(self, config):
        super(OptimizedCTCNetwork, self).__init__()
        
        self.config = config
        self.input_dim = config.feature_dim
        self.hidden_dim = config.hidden_dim
        self.num_layers = config.num_layers
        self.num_classes = config.vocab_size
        
        # Input normalization
        self.input_norm = nn.LayerNorm(self.input_dim)
        
        # Input projection layer
        self.input_projection = nn.Linear(self.input_dim, self.hidden_dim)
        
        # Positional encoding
        self.positional_encoding = PositionalEncoding(self.hidden_dim)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=8,
            dim_feedforward=self.hidden_dim * 4,
            dropout=config.dropout,
            activation='relu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=self.num_layers)
        
        # Output layer
        self.output_layer = nn.Linear(self.hidden_dim, self.num_classes)
        
        # Dropout
        self.dropout = nn.Dropout(config.dropout)
        
        # CTC loss
        self.ctc_loss = nn.CTCLoss(blank=0, reduction='mean')
    
    def forward(self, x, lengths=None):
        # x: (batch_size, time_steps, input_dim)
        batch_size, time_steps, _ = x.shape
        
        # Input normalization
        x = self.input_norm(x)
        
        # Input projection
        x = self.input_projection(x)
        x = self.dropout(x)
        
        # Positional encoding
        x = self.positional_encoding(x)
        
        # Create attention mask
        if lengths is not None:
            mask = self._create_padding_mask(lengths, time_steps)
        else:
            mask = None
        
        # Transformer encoding
        x = self.transformer(x, src_key_padding_mask=mask)
        
        # Output layer
        logits = self.output_layer(x)
        
        return logits
    
    def _create_padding_mask(self, lengths, max_length):
        """Create padding mask"""
        batch_size = lengths.size(0)
        mask = torch.zeros(batch_size, max_length, dtype=torch.bool)
        
        for i, length in enumerate(lengths):
            mask[i, length:] = True
        
        return mask
    
    def compute_loss(self, logits, targets, target_lengths, input_lengths):
        """Compute CTC loss"""
        # Convert logits format to (T, N, C)
        logits = logits.permute(1, 0, 2)
        
        # Compute loss
        loss = self.ctc_loss(logits, targets, input_lengths, target_lengths)
        
        return loss
    
    def decode(self, logits, input_lengths, beam_size=1):
        """Decode using greedy decoding"""
        # Get most probable path
        _, predicted = torch.max(logits, dim=-1)  # (batch_size, time_steps)
        
        batch_size = predicted.shape[0]
        decoded_sequences = []
        
        for i in range(batch_size):
            sequence = predicted[i, :input_lengths[i]].cpu().numpy()
            # Merge repeats and remove blanks
            decoded = self._merge_repeats_and_remove_blanks(sequence)
            decoded_sequences.append(decoded)
        
        return decoded_sequences
    
    def _merge_repeats_and_remove_blanks(self, sequence, blank=0):
        """Merge repeated tokens and remove blank tokens"""
        if not sequence:
            return []
        
        result = []
        prev_token = None
        
        for token in sequence:
            if token != blank and token != prev_token:
                result.append(token)
            prev_token = token
        
        return result

class PositionalEncoding(nn.Module):
    """Positional encoding for Transformer"""
    
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        return x + self.pe[:x.size(0), :]

class EarlyStopping:
    """Early stopping mechanism"""
    
    def __init__(self, patience=10, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')
    
    def __call__(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
        
        return self.counter >= self.patience

class ASRInference:
    """ASR inference system"""
    
    def __init__(self, config, device, model_path=None):
        self.config = config
        self.device = device
        
        # Load vocabulary
        self.vocab = self._load_vocab()
        self.idx_to_char = {idx: char for char, idx in self.vocab.items()}
        
        # Create feature extractor
        self.feature_extractor = AudioFeatureExtractor(config)
        
        # Create model
        self.model = OptimizedCTCNetwork(config)
        if model_path and os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=device))
        self.model.to(device)
        self.model.eval()
        
        # Create decoder
        self.decoder = CTCBeamSearch(config.beam_size)
    
    def _load_vocab(self):
        """Load vocabulary"""
        # Create basic vocabulary if not exists
        chars = list("abcdefghijklmnopqrstuvwxyz0123456789 .,!?")
        vocab = {char: idx + 1 for idx, char in enumerate(chars)}
        vocab['<blank>'] = 0
        return vocab
    
    def predict(self, audio_path):
        """Predict text from audio file"""
        import librosa
        
        # Load audio
        y, sr = librosa.load(audio_path, sr=self.config.sample_rate)
        
        # Extract features
        features = self.feature_extractor.extract_features(y, sr)
        features = torch.FloatTensor(features).unsqueeze(0).to(self.device)
        
        # Model inference
        with torch.no_grad():
            logits = self.model(features, torch.tensor([features.size(1)]))
            decoded = self.model.decode(logits, torch.tensor([features.size(1)]))
        
        # Convert to text
        text = self.indices_to_text(decoded[0])
        
        return text
    
    def indices_to_text(self, indices):
        """Convert indices to text"""
        text = ""
        for idx in indices:
            if idx in self.idx_to_char and self.idx_to_char[idx] != '<blank>':
                text += self.idx_to_char[idx]
        return text

def optimized_training(model, train_loader, val_loader, config, device):
    """Optimized training function with mixed precision and advanced techniques"""
    
    # Mixed precision training
    scaler = torch.cuda.amp.GradScaler() if device.type == 'cuda' else None
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=config.learning_rate, 
        weight_decay=0.01,
        betas=(0.9, 0.999)
    )
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6
    )
    
    # Early stopping
    early_stopping = EarlyStopping(patience=15, min_delta=1e-4)
    
    # Training history
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_wer': [],
        'learning_rate': []
    }
    
    best_val_loss = float('inf')
    
    print("Starting optimized training...")
    for epoch in range(config.num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        
        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{config.num_epochs} [Train]')
        for batch_idx, batch in enumerate(train_pbar):
            features = batch['features'].to(device)
            text_indices = batch['text_indices'].to(device)
            feature_lengths = batch['feature_lengths'].to(device)
            text_lengths = batch['text_lengths'].to(device)
            
            optimizer.zero_grad()
            
            # Mixed precision forward pass
            if scaler is not None:
                with torch.cuda.amp.autocast():
                    logits = model(features, feature_lengths)
                    loss = model.compute_loss(logits, text_indices, text_lengths, feature_lengths)
                
                # Mixed precision backward pass
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(features, feature_lengths)
                loss = model.compute_loss(logits, text_indices, text_lengths, feature_lengths)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            
            train_loss += loss.item()
            
            # Update progress bar
            train_pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        train_loss /= len(train_loader)
        history['train_loss'].append(train_loss)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        total_wer = 0.0
        num_samples = 0
        
        val_pbar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{config.num_epochs} [Val]')
        with torch.no_grad():
            for batch in val_pbar:
                features = batch['features'].to(device)
                text_indices = batch['text_indices'].to(device)
                feature_lengths = batch['feature_lengths'].to(device)
                text_lengths = batch['text_lengths'].to(device)
                
                # Forward pass
                logits = model(features, feature_lengths)
                loss = model.compute_loss(logits, text_indices, text_lengths, feature_lengths)
                val_loss += loss.item()
                
                # Compute WER
                decoded = model.decode(logits, feature_lengths)
                for i, pred_seq in enumerate(decoded):
                    true_seq = text_indices[i, :text_lengths[i]].cpu().numpy()
                    wer = compute_wer_manual(pred_seq, true_seq)
                    total_wer += wer
                    num_samples += 1
                
                val_pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        val_loss /= len(val_loader)
        avg_wer = total_wer / num_samples if num_samples > 0 else 0
        
        history['val_loss'].append(val_loss)
        history['val_wer'].append(avg_wer)
        history['learning_rate'].append(optimizer.param_groups[0]['lr'])
        
        # Learning rate scheduling
        scheduler.step()
        
        print(f'Epoch {epoch+1}: Train Loss: {train_loss:.4f}, '
              f'Val Loss: {val_loss:.4f}, Val WER: {avg_wer:.4f}, '
              f'LR: {optimizer.param_groups[0]["lr"]:.6f}')
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), f'{config.save_dir}/best_model.pth')
            print(f"Saved best model with validation loss: {val_loss:.4f}")
        
        # Early stopping check
        if early_stopping(val_loss):
            print("Early stopping triggered, training ended")
            break
    
    return history

def compute_wer_manual(predicted, target):
    """Manual WER calculation using dynamic programming"""
    pred_words = predicted.lower().split() if isinstance(predicted, str) else [str(x) for x in predicted]
    target_words = target.lower().split() if isinstance(target, str) else [str(x) for x in target]
    
    # Handle empty cases
    if len(target_words) == 0:
        return 1.0 if len(pred_words) > 0 else 0.0
    if len(pred_words) == 0:
        return 1.0
    
    # Create DP table
    m, n = len(pred_words), len(target_words)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    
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

def create_data_loaders(config):
    """Create data loaders for training and validation"""
    # Create data processor
    data_processor = SLUEVoxCelebASRDataProcessor(config)
    
    # Create datasets
    train_dataset = SLUEVoxCelebASRDataset(
        data_path=config.train_data_path,
        data_processor=data_processor,
        split='train'
    )
    
    val_dataset = SLUEVoxCelebASRDataset(
        data_path=config.val_data_path,
        data_processor=data_processor,
        split='val'
    )
    
    # Create data loaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=train_dataset.collate_fn,
        num_workers=2
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=val_dataset.collate_fn,
        num_workers=2
    )
    
    return train_loader, val_loader

def main():
    """Main function for complete ASR training system"""
    parser = argparse.ArgumentParser(description='Complete ASR Training System')
    parser.add_argument('--mode', type=str, default='train', 
                       choices=['train', 'evaluate', 'inference'],
                       help='Running mode')
    parser.add_argument('--config', type=str, default=None,
                       help='Config file path')
    parser.add_argument('--audio_path', type=str, default=None,
                       help='Audio file path for inference')
    parser.add_argument('--model_path', type=str, default=None,
                       help='Model path for inference')
    
    args = parser.parse_args()
    
    # Load configuration
    config = ASRConfig()
    if args.config and os.path.exists(args.config):
        with open(args.config, 'r') as f:
            config_dict = json.load(f)
            for key, value in config_dict.items():
                setattr(config, key, value)
    
    # Create output directory
    os.makedirs(config.save_dir, exist_ok=True)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    if args.mode == 'train':
        # Training mode
        print("Starting training...")
        
        # Create data loaders
        train_loader, val_loader = create_data_loaders(config)
        
        # Create model
        model = OptimizedCTCNetwork(config)
        model.to(device)
        
        print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        # Train model
        history = optimized_training(model, train_loader, val_loader, config, device)
        
        # Save training history
        with open(f'{config.save_dir}/training_history.json', 'w') as f:
            json.dump(history, f, indent=2)
        
        print("Training completed!")
    
    elif args.mode == 'evaluate':
        # Evaluation mode
        print("Starting evaluation...")
        
        # Create data loaders
        _, test_loader = create_data_loaders(config)
        
        # Load model
        model = OptimizedCTCNetwork(config)
        model_path = args.model_path or f'{config.save_dir}/best_model.pth'
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.to(device)
        
        # Create evaluator
        wer_evaluator = WEREvaluator(use_external_package=False)
        
        # Evaluate model
        model.eval()
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Evaluating"):
                features = batch['features'].to(device)
                text_indices = batch['text_indices'].to(device)
                feature_lengths = batch['feature_lengths'].to(device)
                text_lengths = batch['text_lengths'].to(device)
                
                # Forward pass
                logits = model(features, feature_lengths)
                
                # Decode
                decoded = model.decode(logits, feature_lengths)
                
                # Collect predictions and targets
                for i, pred_seq in enumerate(decoded):
                    true_seq = text_indices[i, :text_lengths[i]].cpu().numpy()
                    all_predictions.append(pred_seq)
                    all_targets.append(true_seq)
        
        # Compute WER statistics
        wer_stats, wers = wer_evaluator.compute_wer_statistics(
            [str(p) for p in all_predictions], 
            [str(t) for t in all_targets]
        )
        
        print(f"Evaluation completed!")
        print(f"WER Statistics:")
        print(f"  Mean WER: {wer_stats['mean_wer']:.4f}")
        print(f"  Std WER: {wer_stats['std_wer']:.4f}")
        print(f"  Min WER: {wer_stats['min_wer']:.4f}")
        print(f"  Max WER: {wer_stats['max_wer']:.4f}")
        print(f"  Perfect matches: {wer_stats['perfect_matches']}/{wer_stats['total_samples']}")
    
    elif args.mode == 'inference':
        # Inference mode
        if args.audio_path is None:
            print("Inference mode requires audio path!")
            return
        
        print("Starting inference...")
        
        # Create inference system
        model_path = args.model_path or f'{config.save_dir}/best_model.pth'
        inference = ASRInference(config, device, model_path)
        
        # Execute inference
        text = inference.predict(args.audio_path)
        
        print(f"Audio file: {args.audio_path}")
        print(f"Recognition result: {text}")

if __name__ == '__main__':
    # Test the complete system
    print("Testing Complete ASR Training System...")
    
    # Create sample configuration
    config = ASRConfig()
    config.vocab_size = 50
    config.batch_size = 4
    config.num_epochs = 2
    config.save_dir = './test_checkpoints'
    
    # Create output directory
    os.makedirs(config.save_dir, exist_ok=True)
    
    # Test model creation
    print("Testing model creation...")
    model = OptimizedCTCNetwork(config)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test forward pass
    print("Testing forward pass...")
    batch_size, time_steps, feature_dim = 2, 100, config.feature_dim
    dummy_features = torch.randn(batch_size, time_steps, feature_dim)
    dummy_lengths = torch.randint(50, time_steps, (batch_size,))
    
    with torch.no_grad():
        logits = model(dummy_features, dummy_lengths)
        print(f"Model output logits shape: {logits.shape}")
    
    # Test WER calculation
    print("Testing WER calculation...")
    sample_predictions = ["hello world", "how are you"]
    sample_targets = ["hello world", "how are you doing"]
    
    wer_evaluator = WEREvaluator(use_external_package=False)
    wers = wer_evaluator.compute_wer_batch(sample_predictions, sample_targets)
    print(f"Sample WERs: {wers}")
    
    print("Complete ASR training system test completed successfully!")
