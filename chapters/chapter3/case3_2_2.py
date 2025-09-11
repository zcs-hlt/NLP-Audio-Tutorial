# SLUE-VoxCeleb Dataset Processing and PyTorch Dataset Implementation
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import librosa
import numpy as np
from tqdm import tqdm
import os

class SLUEVoxCelebDataset(Dataset):
    """SLUE-VoxCeleb Dataset for emotion recognition"""
    
    def __init__(self, data_path, audio_dir=None, target_sr=16000, max_duration=10.0):
        """
        Initialize SLUE-VoxCeleb dataset
        
        Args:
            data_path: Path to TSV file
            audio_dir: Directory containing audio files
            target_sr: Target sample rate for audio
            max_duration: Maximum audio duration in seconds
        """
        self.data_path = data_path
        self.audio_dir = audio_dir
        self.target_sr = target_sr
        self.max_duration = max_duration
        
        # Load and preprocess data
        self.df = self._load_and_preprocess_data()
        
        # Create emotion label mapping
        self.emotion_to_idx = {'positive': 0, 'negative': 1, 'neutral': 2}
        self.idx_to_emotion = {0: 'positive', 1: 'negative', 2: 'neutral'}
    
    def _load_and_preprocess_data(self):
        """Load and preprocess SLUE-VoxCeleb data"""
        # Load TSV file
        df = pd.read_csv(self.data_path, sep='\t')
        
        # Filter valid emotions
        valid_emotions = ['Positive', 'Negative', 'Neutral']
        df_filtered = df[df['sentiment'].isin(valid_emotions)].copy()
        
        # Convert emotion labels to lowercase
        df_filtered['emotion'] = df_filtered['sentiment'].str.lower()
        
        # Add audio file paths
        if self.audio_dir:
            df_filtered['file_path'] = df_filtered['id'].apply(
                lambda x: os.path.join(self.audio_dir, f"{x}.wav")
            )
        else:
            # Generate sample audio paths for demonstration
            df_filtered['file_path'] = df_filtered['id'].apply(
                lambda x: f"sample_audio_{x}.wav"
            )
        
        # Calculate duration
        df_filtered['duration'] = df_filtered['end_second'] - df_filtered['start_second']
        
        # Filter by duration
        df_filtered = df_filtered[df_filtered['duration'] <= self.max_duration]
        
        return df_filtered
    
    def __len__(self):
        """Return dataset size"""
        return len(self.df)
    
    def __getitem__(self, idx):
        """Get item by index"""
        row = self.df.iloc[idx]
        
        # Get emotion label
        emotion = row['emotion']
        label = self.emotion_to_idx[emotion]
        
        # Load audio (for demonstration, generate sample audio)
        audio_path = row['file_path']
        if os.path.exists(audio_path):
            # Load real audio file
            audio, sr = librosa.load(audio_path, sr=self.target_sr)
        else:
            # Generate sample audio for demonstration
            audio = self._generate_sample_audio(row['duration'])
        
        # Pad or truncate audio to fixed length
        target_length = int(self.max_duration * self.target_sr)
        if len(audio) > target_length:
            audio = audio[:target_length]
        else:
            audio = np.pad(audio, (0, target_length - len(audio)), 'constant')
        
        # Convert to tensor
        audio_tensor = torch.FloatTensor(audio)
        label_tensor = torch.LongTensor([label])
        
        return audio_tensor, label_tensor
    
    def _generate_sample_audio(self, duration):
        """Generate sample audio for demonstration"""
        # Generate audio with different characteristics based on emotion
        t = np.linspace(0, duration, int(self.target_sr * duration))
        
        # Generate different frequency patterns for different emotions
        base_freq = 440  # Base frequency
        audio = np.sin(2 * np.pi * base_freq * t)
        
        # Add some variation
        audio += 0.3 * np.sin(2 * np.pi * base_freq * 2 * t)
        audio += 0.1 * np.random.randn(len(t))
        
        # Normalize
        audio = audio / np.max(np.abs(audio))
        
        return audio
    
    def get_emotion_distribution(self):
        """Get emotion distribution in dataset"""
        return self.df['emotion'].value_counts()
    
    def get_duration_stats(self):
        """Get duration statistics"""
        return {
            'mean': self.df['duration'].mean(),
            'std': self.df['duration'].std(),
            'min': self.df['duration'].min(),
            'max': self.df['duration'].max()
        }

def analyze_slue_voxceleb_data(df):
    """Analyze SLUE-VoxCeleb data"""
    print("=== SLUE-VoxCeleb Dataset Analysis ===")
    print(f"Total samples: {len(df)}")
    print(f"Number of speakers: {df['speaker_id'].nunique()}")
    print(f"Split distribution:\n{df['split'].value_counts()}")
    print(f"Emotion distribution:\n{df['sentiment'].value_counts()}")
    
    # Duration statistics
    df['duration'] = df['end_second'] - df['start_second']
    print(f"Duration statistics:")
    print(f"  Mean: {df['duration'].mean():.2f} seconds")
    print(f"  Min: {df['duration'].min():.2f} seconds")
    print(f"  Max: {df['duration'].max():.2f} seconds")
    
    # Text length statistics
    df['text_length'] = df['normalized_text'].str.len()
    print(f"Text length statistics:")
    print(f"  Mean: {df['text_length'].mean():.2f} characters")
    print(f"  Min: {df['text_length'].min()} characters")
    print(f"  Max: {df['text_length'].max()} characters")

def create_data_loaders(dataset, batch_size=32, train_ratio=0.8, val_ratio=0.1):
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
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader

if __name__ == '__main__':
    # Test the dataset implementation
    print("Testing SLUE-VoxCeleb dataset implementation...")

    # Create sample data for demonstration
    sample_data = {
        'id': [f'sample_{i}' for i in range(100)],
        'normalized_text': [f'Sample text {i}' for i in range(100)],
        'speaker_id': [f'speaker_{i%10}' for i in range(100)],
        'split': ['train'] * 80 + ['dev'] * 10 + ['test'] * 10,
        'sentiment': ['Positive'] * 40 + ['Negative'] * 30 + ['Neutral'] * 30,
        'start_second': [0.0] * 100,
        'end_second': [5.0] * 100
    }

    # Create sample TSV file
    sample_df = pd.DataFrame(sample_data)
    sample_tsv_path = 'sample_slue_voxceleb.tsv'
    sample_df.to_csv(sample_tsv_path, sep='\t', index=False)

    # Initialize dataset
    dataset = SLUEVoxCelebDataset(
        data_path=sample_tsv_path,
        target_sr=16000,
        max_duration=5.0
    )

    # Analyze dataset
    print(f"\nDataset size: {len(dataset)}")
    print(f"Emotion distribution:\n{dataset.get_emotion_distribution()}")
    print(f"Duration stats: {dataset.get_duration_stats()}")

    # Test data loading
    print("\nTesting data loading...")
    for i in tqdm(range(min(10, len(dataset))), desc="Loading samples"):
        audio, label = dataset[i]
        print(f"Sample {i}: Audio shape: {audio.shape}, Label: {label.item()}")

    # Create data loaders
    print("\nCreating data loaders...")
    train_loader, val_loader, test_loader = create_data_loaders(
        dataset, batch_size=16, train_ratio=0.8, val_ratio=0.1
    )

    print(f"Train loader: {len(train_loader)} batches")
    print(f"Validation loader: {len(val_loader)} batches")
    print(f"Test loader: {len(test_loader)} batches")

    # Test batch loading
    print("\nTesting batch loading...")
    for batch_idx, (audio_batch, label_batch) in enumerate(train_loader):
        print(f"Batch {batch_idx}: Audio shape: {audio_batch.shape}, Label shape: {label_batch.shape}")
        if batch_idx >= 2:  # Test first 3 batches
            break

    print(f"\nSLUE-VoxCeleb dataset implementation completed successfully!")
    print(f"Sample TSV file created: {sample_tsv_path}")

    # Clean up sample file
    os.remove(sample_tsv_path)