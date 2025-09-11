# SLUE-VoxCeleb ASR Data Processing System
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import librosa
import numpy as np
from tqdm import tqdm
import os

class AudioFeatureExtractor:
    """Audio feature extractor for ASR"""
    
    def __init__(self, config=None, sample_rate=16000, feature_dim=80):
        if config:
            self.sample_rate = config.sample_rate
            self.feature_dim = config.feature_dim
            self.max_length = int(config.max_audio_length * config.sample_rate)
        else:
            self.sample_rate = sample_rate
            self.feature_dim = feature_dim
            self.max_length = int(30.0 * sample_rate)  # Default 30 seconds
    
    def extract_features(self, y, sr):
        """Extract audio features"""
        # Resample
        if sr != self.sample_rate:
            y = librosa.resample(y, orig_sr=sr, target_sr=self.sample_rate)
        
        # Truncate or pad
        if len(y) > self.max_length:
            y = y[:self.max_length]
        else:
            # Padding
            padding_length = self.max_length - len(y)
            y = np.pad(y, (0, padding_length), mode='constant')
        
        # Extract Mel spectrogram
        mel_spect = librosa.feature.melspectrogram(
            y=y, 
            sr=self.sample_rate, 
            n_mels=self.feature_dim,
            n_fft=2048,
            hop_length=512,
            win_length=2048
        )
        
        # Convert to dB
        mel_spect_db = librosa.power_to_db(mel_spect, ref=np.max)
        
        # Normalize
        mel_spect_db = (mel_spect_db - mel_spect_db.mean()) / mel_spect_db.std()
        
        return mel_spect_db.T  # Transpose to (time_steps, feature_dim)
    
    def extract_mfcc(self, y, sr):
        """Extract MFCC features"""
        # Resample
        if sr != self.sample_rate:
            y = librosa.resample(y, orig_sr=sr, target_sr=self.sample_rate)
        
        # Truncate or pad
        if len(y) > self.max_length:
            y = y[:self.max_length]
        else:
            padding_length = self.max_length - len(y)
            y = np.pad(y, (0, padding_length), mode='constant')
        
        # Extract MFCC
        mfcc = librosa.feature.mfcc(
            y=y, 
            sr=self.sample_rate, 
            n_mfcc=self.feature_dim,
            n_fft=2048,
            hop_length=512
        )
        
        # Calculate first and second order deltas
        mfcc_delta = librosa.feature.delta(mfcc)
        mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
        
        # Combine features
        features = np.concatenate([mfcc, mfcc_delta, mfcc_delta2], axis=0)
        
        # Normalize
        features = (features - features.mean()) / features.std()
        
        return features.T  # Transpose to (time_steps, feature_dim)
    
    def extract_features_from_path(self, audio_path):
        """Extract features from audio file path"""
        # Load audio
        y, sr = librosa.load(audio_path, sr=None)
        
        # Extract features
        features = self.extract_features(y, sr)
        
        return features

class ASRConfig:
    """ASR system configuration"""
    def __init__(self):
        # Audio configuration
        self.sample_rate = 16000
        self.feature_dim = 80
        self.max_audio_length = 30.0  # seconds
        
        # Model configuration
        self.hidden_dim = 512
        self.num_layers = 3
        self.dropout = 0.5
        self.vocab_size = 50  # Will be set based on vocabulary
        
        # Training configuration
        self.batch_size = 32
        self.learning_rate = 0.001
        self.num_epochs = 100
        
        # Decoding configuration
        self.beam_size = 10
        self.lm_weight = 0.5
        
        # Path configuration
        self.model_path = None
        self.save_dir = './checkpoints'

class SLUEVoxCelebASRDataset(Dataset):
    """SLUE-VoxCeleb dataset for ASR task"""
    
    def __init__(self, data_df, feature_extractor, vocab, max_audio_length=30.0, max_text_length=100):
        self.data_df = data_df
        self.feature_extractor = feature_extractor
        self.vocab = vocab
        self.max_audio_length = max_audio_length
        self.max_text_length = max_text_length
        self.sample_rate = feature_extractor.sample_rate
        
        # Create character to index mapping
        self.char_to_idx = {char: idx for idx, char in enumerate(vocab)}
        self.idx_to_char = {idx: char for char, idx in self.char_to_idx.items()}
    
    def __len__(self):
        return len(self.data_df)
    
    def __getitem__(self, idx):
        row = self.data_df.iloc[idx]
        audio_path = row['file_path']
        text = row['processed_text']
        
        # Load audio
        y, sr = librosa.load(audio_path, sr=None)
        
        # Extract features
        features = self.feature_extractor.extract_features(y, sr)
        
        # Convert text to indices
        text_indices = self.text_to_indices(text)
        
        return {
            'features': features,
            'text_indices': text_indices,
            'text': text,
            'audio_path': audio_path
        }
    
    def text_to_indices(self, text):
        """Convert text to indices"""
        indices = []
        for char in text.lower():
            if char in self.char_to_idx:
                indices.append(self.char_to_idx[char])
            else:
                indices.append(self.char_to_idx['<unk>'])
        return indices
    
    def indices_to_text(self, indices):
        """Convert indices to text"""
        text = ""
        for idx in indices:
            if idx in self.idx_to_char and self.idx_to_char[idx] != '<blank>':
                text += self.idx_to_char[idx]
        return text
    
    def get_vocab_size(self):
        """Get vocabulary size"""
        return len(self.vocab)
    
    @staticmethod
    def collate_fn(batch):
        """Data collation function"""
        # Get maximum lengths
        max_feature_length = max(item['features'].shape[0] for item in batch)
        max_text_length = max(len(item['text_indices']) for item in batch)
        
        # Prepare batch data
        features = []
        text_indices = []
        feature_lengths = []
        text_lengths = []
        texts = []
        audio_paths = []
        
        for item in batch:
            # Process features
            feature = item['features']
            feature_length = feature.shape[0]
            
            # Pad features
            if feature_length < max_feature_length:
                padding = np.zeros((max_feature_length - feature_length, feature.shape[1]))
                feature = np.concatenate([feature, padding], axis=0)
            
            features.append(feature)
            feature_lengths.append(feature_length)
            
            # Process text
            text_idx = item['text_indices']
            text_length = len(text_idx)
            
            # Pad text
            if text_length < max_text_length:
                padding = [0] * (max_text_length - text_length)
                text_idx = text_idx + padding
            
            text_indices.append(text_idx)
            text_lengths.append(text_length)
            texts.append(item['text'])
            audio_paths.append(item['audio_path'])
        
        return {
            'features': torch.FloatTensor(features),
            'text_indices': torch.LongTensor(text_indices),
            'feature_lengths': torch.LongTensor(feature_lengths),
            'text_lengths': torch.LongTensor(text_lengths),
            'texts': texts,
            'audio_paths': audio_paths
        }

class SLUEVoxCelebASRDataProcessor:
    """SLUE-VoxCeleb ASR data processing system"""
    
    def __init__(self, config=None):
        self.config = config if config else ASRConfig()
        self.feature_extractor = AudioFeatureExtractor(
            sample_rate=self.config.sample_rate,
            feature_dim=self.config.feature_dim
        )
        self.vocab = None
        self.char_to_idx = None
        self.idx_to_char = None
    
    def load_slue_voxceleb_asr_data(self, data_path):
        """Load SLUE-VoxCeleb dataset for ASR task"""
        # Read TSV file
        df = pd.read_csv(data_path, sep='\t')
        
        # Filter valid data (only keep samples with text transcription)
        df_filtered = df[df['normalized_text'].notna() & (df['normalized_text'] != '')].copy()
        
        # Add audio file paths (adjust based on actual audio file location)
        df_filtered['file_path'] = df_filtered['id'].apply(
            lambda x: f"data/slue-voxceleb/{x}.wav"  # Adjust based on actual path
        )
        
        return df_filtered
    
    def preprocess_asr_data(self, df):
        """Preprocess ASR data"""
        # Text preprocessing
        df['processed_text'] = df['normalized_text'].str.lower()
        
        # Build vocabulary
        all_text = ' '.join(df['processed_text'].tolist())
        chars = list(set(all_text))
        chars.sort()
        
        # Add special tokens
        self.vocab = ['<blank>', '<unk>', '<sos>', '<eos>'] + chars
        
        # Create character to index mapping
        self.char_to_idx = {char: idx for idx, char in enumerate(self.vocab)}
        self.idx_to_char = {idx: char for char, idx in self.char_to_idx.items()}
        
        # Update config vocab size
        self.config.vocab_size = len(self.vocab)
        
        return df, self.vocab
    
    def create_dataset(self, df, max_audio_length=30.0):
        """Create ASR dataset"""
        dataset = SLUEVoxCelebASRDataset(
            data_df=df,
            feature_extractor=self.feature_extractor,
            vocab=self.vocab,
            max_audio_length=max_audio_length
        )
        return dataset
    
    def create_data_loaders(self, dataset, batch_size=32, train_ratio=0.8, val_ratio=0.1):
        """Create train, validation, and test data loaders"""
        # Split dataset
        total_size = len(dataset)
        train_size = int(train_ratio * total_size)
        val_size = int(val_ratio * total_size)
        test_size = total_size - train_size - val_size
        
        # Create splits
        train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
            dataset, [train_size, val_size, test_size]
        )
        
        # Create data loaders with collate function
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=SLUEVoxCelebASRDataset.collate_fn)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=SLUEVoxCelebASRDataset.collate_fn)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=SLUEVoxCelebASRDataset.collate_fn)
        
        return train_loader, val_loader, test_loader
    
    def get_dataset_statistics(self, df):
        """Get dataset statistics"""
        stats = {
            'total_samples': len(df),
            'avg_text_length': df['processed_text'].str.len().mean(),
            'max_text_length': df['processed_text'].str.len().max(),
            'min_text_length': df['processed_text'].str.len().min(),
            'vocab_size': len(self.vocab) if self.vocab else 0,
            'unique_speakers': df['speaker_id'].nunique() if 'speaker_id' in df.columns else 0
        }
        return stats


if __name__ == '__main__':
    # Test SLUE-VoxCeleb ASR data processing system
    print("Testing SLUE-VoxCeleb ASR data processing system...")
    
    # Create sample data for demonstration
    sample_data = {
        'id': [f'asr_sample_{i}' for i in range(100)],
        'normalized_text': [f'Sample text {i} for ASR testing' for i in range(100)],
        'speaker_id': [f'speaker_{i%20}' for i in range(100)],
        'split': ['train'] * 80 + ['test'] * 20,
        'start_second': [0.0] * 100,
        'end_second': [5.0] * 100
    }
    
    # Create sample TSV file
    sample_df = pd.DataFrame(sample_data)
    sample_tsv_path = 'sample_asr_data.tsv'
    sample_df.to_csv(sample_tsv_path, sep='\t', index=False)
    
    # Create sample audio files for demonstration
    print("Creating sample audio files...")
    sample_rate = 16000
    duration = 5.0
    t = np.linspace(0, duration, int(sample_rate * duration))
    
    audio_files = []
    for i in range(20):
        # Generate different audio signals
        freq = 440 + i * 50
        y = np.sin(2 * np.pi * freq * t) + 0.1 * np.random.randn(len(t))
        y = y / np.max(np.abs(y))
        
        filename = f"data/slue-voxceleb/asr_sample_{i%20}.wav"
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        librosa.output.write_wav(filename, y, sample_rate)
        audio_files.append(filename)
    
    # Initialize ASR data processor
    print("Initializing ASR data processor...")
    processor = SLUEVoxCelebASRDataProcessor()
    
    # Load and preprocess data
    print("Loading and preprocessing data...")
    df = processor.load_slue_voxceleb_asr_data(sample_tsv_path)
    df_processed, vocab = processor.preprocess_asr_data(df)
    
    print(f"ASR dataset size: {len(df_processed)}")
    print(f"Vocabulary size: {len(vocab)}")
    print(f"Sample vocabulary: {vocab[:10]}")
    
    # Get dataset statistics
    stats = processor.get_dataset_statistics(df_processed)
    print(f"Dataset statistics: {stats}")
    
    # Create dataset
    print("Creating ASR dataset...")
    dataset = processor.create_dataset(df_processed, max_audio_length=10.0)
    
    print(f"Dataset size: {len(dataset)}")
    print(f"Vocabulary size: {dataset.get_vocab_size()}")
    
    # Test data loading
    print("\nTesting data loading...")
    for i in range(min(3, len(dataset))):
        sample = dataset[i]
        print(f"Sample {i}: Features shape: {sample['features'].shape}, "
              f"Text indices length: {len(sample['text_indices'])}, "
              f"Text: {sample['text']}")
    
    # Create data loaders
    print("\nCreating data loaders...")
    train_loader, val_loader, test_loader = processor.create_data_loaders(
        dataset, batch_size=4, train_ratio=0.8, val_ratio=0.1
    )
    
    print(f"Train loader: {len(train_loader)} batches")
    print(f"Validation loader: {len(val_loader)} batches")
    print(f"Test loader: {len(test_loader)} batches")
    
    # Test batch loading
    print("\nTesting batch loading...")
    for batch_idx, batch in enumerate(train_loader):
        print(f"Batch {batch_idx}: Features shape: {batch['features'].shape}, "
              f"Feature lengths: {batch['feature_lengths']}, "
              f"Text lengths: {batch['text_lengths']}, "
              f"Number of texts: {len(batch['texts'])}")
        if batch_idx >= 2:  # Test first 3 batches
            break
    
    print(f"\nSLUE-VoxCeleb ASR data processing system test completed successfully!")
    print(f"Sample TSV file created: {sample_tsv_path}")
    
    # Clean up sample files
    os.remove(sample_tsv_path)
    for audio_file in audio_files:
        os.remove(audio_file)
    os.rmdir("data/slue-voxceleb")
    os.rmdir("data")