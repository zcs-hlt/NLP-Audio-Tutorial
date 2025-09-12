# Wav2Vec2-based Emotion Recognition Data Processing
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor
import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm

class Wav2Vec2FeatureExtractor:
    """Wav2Vec2 feature extractor"""
    
    def __init__(self, model_name="facebook/wav2vec2-base"):
        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
        self.model = Wav2Vec2Model.from_pretrained(model_name)
        
    def extract_features(self, audio_path, sample_rate=16000):
        """Extract Wav2Vec2 features"""
        # Load audio
        y, sr = librosa.load(audio_path, sr=sample_rate)
        
        # Use Wav2Vec2 feature extractor
        inputs = self.feature_extractor(y, sampling_rate=sample_rate, return_tensors="pt")
        
        # Extract features
        with torch.no_grad():
            outputs = self.model(**inputs)
            features = outputs.last_hidden_state.squeeze(0)  # (seq_len, hidden_size)
        
        return features.numpy()
    
    def extract_features_batch(self, audio_paths, sample_rate=16000):
        """Extract features in batch"""
        all_features = []
        
        for audio_path in tqdm(audio_paths, desc="Extracting features"):
            features = self.extract_features(audio_path, sample_rate)
            all_features.append(features)
        
        return all_features

class Wav2Vec2Dataset(Dataset):
    """Wav2Vec2 dataset class"""
    
    def __init__(self, data_df, feature_extractor, max_length=160000, sample_rate=16000):
        self.data_df = data_df
        self.feature_extractor = feature_extractor
        self.max_length = max_length  # Maximum audio length (samples)
        self.sample_rate = sample_rate
        
        # Emotion label mapping
        self.emotion_to_idx = {
            'positive': 0, 'negative': 1, 'neutral': 2
        }
        self.idx_to_emotion = {0: 'positive', 1: 'negative', 2: 'neutral'}
    
    def __len__(self):
        return len(self.data_df)
    
    def __getitem__(self, idx):
        row = self.data_df.iloc[idx]
        audio_path = row['file_path']
        emotion = row['emotion']
        
        # Load audio
        y, sr = librosa.load(audio_path, sr=self.sample_rate)
        
        # Truncate or pad to fixed length
        if len(y) > self.max_length:
            y = y[:self.max_length]
        else:
            # Padding
            padding_length = self.max_length - len(y)
            y = np.pad(y, (0, padding_length), mode='constant')
        
        # Use Wav2Vec2 feature extractor
        inputs = self.feature_extractor(
            y, 
            sampling_rate=self.sample_rate, 
            return_tensors="pt",
            padding=True,
            max_length=self.max_length
        )
        
        # Get input values and attention mask
        input_values = inputs.input_values.squeeze(0)
        attention_mask = inputs.attention_mask.squeeze(0)
        
        # Label
        label = torch.LongTensor([self.emotion_to_idx[emotion]])
        
        return {
            'input_values': input_values,
            'attention_mask': attention_mask,
            'labels': label
        }
    
    def get_emotion_distribution(self):
        """Get emotion distribution in dataset"""
        return self.data_df['emotion'].value_counts()


def collate_fn_wav2vec2(batch):
    """Wav2Vec2 data collation function"""
    input_values = torch.stack([item['input_values'] for item in batch])
    attention_mask = torch.stack([item['attention_mask'] for item in batch])
    labels = torch.cat([item['labels'] for item in batch])
    
    return {
        'input_values': input_values,
        'attention_mask': attention_mask,
        'labels': labels
    }

def create_data_loaders(dataset, batch_size=8, train_ratio=0.8, val_ratio=0.1):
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
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn_wav2vec2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn_wav2vec2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn_wav2vec2)
    
    return train_loader, val_loader, test_loader

if __name__ == '__main__':
    # Initialize feature extractor
    feature_extractor = Wav2Vec2FeatureExtractor()
    
    # Load SLUE-VoxCeleb dataset
    df = pd.read_csv("../data/slue-voxceleb/slue-voxceleb_fine-tune.tsv", sep='\t')
    df['emotion'] = df['sentiment'].str.lower()
    
    # Initialize dataset
    dataset = Wav2Vec2Dataset(
        data_df=df,
        feature_extractor=feature_extractor.feature_extractor,
        max_length=80000,  # 5 seconds at 16kHz
        sample_rate=16000
    )
    
    print(f"Dataset size: {len(dataset)}")
    print(f"Emotion distribution: {dataset.get_emotion_distribution()}")
    
    # Create data loaders
    train_loader, val_loader, test_loader = create_data_loaders(
        dataset, batch_size=4, train_ratio=0.8, val_ratio=0.1
    )
    
    print(f"Train loader: {len(train_loader)} batches")
    print(f"Validation loader: {len(val_loader)} batches")
    print(f"Test loader: {len(test_loader)} batches")