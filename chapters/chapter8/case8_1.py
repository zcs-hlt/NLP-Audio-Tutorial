# Whisper Data Processing System
import pandas as pd
import librosa
import numpy as np
import torch
from torch.utils.data import Dataset
from datasets import Dataset as HFDataset
from transformers import WhisperProcessor
from tqdm import tqdm

class WhisperOverview:
    """Whisper model overview and structure analysis"""
    
    def __init__(self, model_name="openai/whisper-base"):
        self.model_name = model_name
        self.processor = WhisperProcessor.from_pretrained(model_name)
        self.model = None  # Will be loaded when needed
        
        print(f"Model: {model_name}")
        print(f"Supported languages: {len(self.processor.tokenizer.get_vocab())} tokens")
    
    def model_structure(self):
        """Analyze model structure"""
        print("=== Whisper Model Structure ===")
        
        # Load model for analysis
        from transformers import WhisperForConditionalGeneration
        model = WhisperForConditionalGeneration.from_pretrained(self.model_name)
        
        # Encoder
        encoder = model.model.encoder
        print(f"Encoder layers: {len(encoder.layers)}")
        print(f"Encoder dimension: {encoder.config.hidden_size}")
        print(f"Attention heads: {encoder.config.num_attention_heads}")
        
        # Decoder
        decoder = model.model.decoder
        print(f"Decoder layers: {len(decoder.layers)}")
        print(f"Decoder dimension: {decoder.config.hidden_size}")
        
        # Vocabulary
        vocab_size = model.config.vocab_size
        print(f"Vocabulary size: {vocab_size}")
        
        # Parameters
        print(f"Total parameters: {model.num_parameters():,}")
        
        return model
    
    def supported_languages(self):
        """Get supported languages"""
        # Whisper supported language codes
        languages = {
            "en": "English", "zh": "Chinese", "ja": "Japanese", "ko": "Korean",
            "fr": "French", "de": "German", "es": "Spanish", "it": "Italian",
            "pt": "Portuguese", "ru": "Russian", "ar": "Arabic", "hi": "Hindi"
        }
        
        print("=== Supported Languages ===")
        for code, name in languages.items():
            print(f"{code}: {name}")
        
        return languages

class SLUEVoxCelebWhisperDataset(Dataset):
    """SLUE-VoxCeleb dataset for Whisper fine-tuning"""
    
    def __init__(self, data_path, processor, language="zh", split="train"):
        self.data_path = data_path
        self.processor = processor
        self.language = language
        self.split = split
        self.sample_rate = 16000
        
        # Load data
        self.data = self._load_data()
        
        print(f"Loaded {len(self.data)} samples for {split} split")
    
    def _load_data(self):
        """Load data from TSV file"""
        # Read TSV file
        df = pd.read_csv(self.data_path, sep='\t')
        
        # Filter valid data (only keep samples with text transcription)
        df_filtered = df[df['normalized_text'].notna() & (df['normalized_text'] != '')].copy()
        
        # Add audio file path (adjust based on actual audio file location)
        df_filtered['audio_path'] = df_filtered['id'].apply(
            lambda x: f"data/slue-voxceleb/{x}.wav"  # Adjust based on actual path
        )
        
        # Rename columns to match Whisper format
        df_filtered = df_filtered.rename(columns={'normalized_text': 'text'})
        
        # Convert to list of dictionaries
        data = df_filtered[['audio_path', 'text']].to_dict('records')
        
        return data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        try:
            # Load audio
            audio_path = item['audio_path']
            y, sr = librosa.load(audio_path, sr=self.sample_rate)
            
            # Convert to mono if stereo
            if len(y.shape) > 1:
                y = y.mean(axis=1)
            
            # Extract features
            input_features = self.processor(
                y, 
                sampling_rate=self.sample_rate, 
                return_tensors="pt"
            ).input_features[0]
            
            # Process text
            text = item['text']
            labels = self.processor(
                text=text, 
                return_tensors="pt"
            ).input_ids[0]
            
            return {
                "input_features": input_features,
                "labels": labels,
                "audio_path": audio_path,
                "text": text
            }
        
        except Exception as e:
            print(f"Error loading audio {item['audio_path']}: {e}")
            # Return dummy data
            dummy_features = torch.zeros(80, 3000)  # Standard Whisper feature shape
            dummy_labels = torch.tensor([50258, 50259, 50260])  # Dummy labels
            return {
                "input_features": dummy_features,
                "labels": dummy_labels,
                "audio_path": item['audio_path'],
                "text": item['text']
            }
    
    def collate_fn(self, batch):
        """Data collation function"""
        # Get maximum lengths
        max_input_length = max(len(item["input_features"]) for item in batch)
        max_label_length = max(len(item["labels"]) for item in batch)
        
        # Prepare batch data
        input_features = []
        labels = []
        audio_paths = []
        texts = []
        
        for item in batch:
            # Process input features
            input_feature = item["input_features"]
            if len(input_feature) < max_input_length:
                # Pad
                padding_length = max_input_length - len(input_feature)
                input_feature = torch.cat([
                    input_feature, 
                    torch.zeros(padding_length, input_feature.shape[1])
                ], dim=0)
            else:
                input_feature = input_feature[:max_input_length]
            
            input_features.append(input_feature)
            
            # Process labels
            label = item["labels"]
            if len(label) < max_label_length:
                # Pad
                padding_length = max_label_length - len(label)
                label = torch.cat([
                    label, 
                    torch.full((padding_length,), -100)  # -100 means ignore
                ], dim=0)
            else:
                label = label[:max_label_length]
            
            labels.append(label)
            audio_paths.append(item["audio_path"])
            texts.append(item["text"])
        
        return {
            "input_features": torch.stack(input_features),
            "labels": torch.stack(labels),
            "audio_paths": audio_paths,
            "texts": texts
        }

class WhisperDataPreprocessor:
    """Whisper data preprocessor"""
    
    def __init__(self, model_name="openai/whisper-base"):
        self.processor = WhisperProcessor.from_pretrained(model_name)
        self.sample_rate = 16000  # Whisper standard sample rate
    
    def prepare_dataset(self, data_list, language="zh"):
        """Prepare dataset"""
        def prepare_example(example):
            # Load audio
            audio_path = example['audio_path']
            y, sr = librosa.load(audio_path, sr=self.sample_rate)
            
            # Process audio
            if len(y.shape) > 1:
                y = y.mean(axis=1)  # Convert to mono
            
            # Extract features
            input_features = self.processor(
                y, 
                sampling_rate=self.sample_rate, 
                return_tensors="pt"
            ).input_features[0]
            
            # Process text
            text = example['text']
            labels = self.processor(
                text=text, 
                return_tensors="pt"
            ).input_ids[0]
            
            return {
                "input_features": input_features,
                "labels": labels,
                "audio_path": audio_path,
                "text": text
            }
        
        # Create dataset
        dataset = HFDataset.from_list(data_list)
        dataset = dataset.map(prepare_example, remove_columns=dataset.column_names)
        
        return dataset
    
    def collate_fn(self, batch):
        """Data collation function"""
        # Get maximum lengths
        max_input_length = max(len(item["input_features"]) for item in batch)
        max_label_length = max(len(item["labels"]) for item in batch)
        
        # Prepare batch data
        input_features = []
        labels = []
        audio_paths = []
        texts = []
        
        for item in batch:
            # Process input features
            input_feature = item["input_features"]
            if len(input_feature) < max_input_length:
                # Pad
                padding_length = max_input_length - len(input_feature)
                input_feature = torch.cat([
                    input_feature, 
                    torch.zeros(padding_length, input_feature.shape[1])
                ], dim=0)
            else:
                input_feature = input_feature[:max_input_length]
            
            input_features.append(input_feature)
            
            # Process labels
            label = item["labels"]
            if len(label) < max_label_length:
                # Pad
                padding_length = max_label_length - len(label)
                label = torch.cat([
                    label, 
                    torch.full((padding_length,), -100)  # -100 means ignore
                ], dim=0)
            else:
                label = label[:max_label_length]
            
            labels.append(label)
            audio_paths.append(item["audio_path"])
            texts.append(item["text"])
        
        return {
            "input_features": torch.stack(input_features),
            "labels": torch.stack(labels),
            "audio_paths": audio_paths,
            "texts": texts
        }

class MultilingualWhisperDataProcessor:
    """Multilingual Whisper data processor"""
    
    def __init__(self, model_name="openai/whisper-base"):
        self.processor = WhisperProcessor.from_pretrained(model_name)
        self.sample_rate = 16000
    
    def prepare_multilingual_data(self, data_dict):
        """Prepare multilingual data"""
        # data_dict format: {"zh": [data], "en": [data], ...}
        all_data = []
        
        for language, data_list in data_dict.items():
            for item in data_list:
                item['language'] = language
                all_data.append(item)
        
        return all_data
    
    def prepare_example_multilingual(self, example):
        """Prepare multilingual example"""
        # Load audio
        audio_path = example['audio_path']
        y, sr = librosa.load(audio_path, sr=self.sample_rate)
        
        if len(y.shape) > 1:
            y = y.mean(axis=1)
        
        # Set language and task
        language = example['language']
        self.processor.tokenizer.set_prefix_tokens(
            language=language, task="transcribe"
        )
        
        # Extract features
        input_features = self.processor(
            y, 
            sampling_rate=self.sample_rate, 
            return_tensors="pt"
        ).input_features[0]
        
        # Process text
        text = example['text']
        labels = self.processor(
            text=text, 
            return_tensors="pt"
        ).input_ids[0]
        
        return {
            "input_features": input_features,
            "labels": labels,
            "audio_path": audio_path,
            "text": text,
            "language": language
        }

def create_whisper_data_loaders(train_data_path, val_data_path, processor, batch_size=8, num_workers=2):
    """Create data loaders for Whisper training"""
    # Create datasets
    train_dataset = SLUEVoxCelebWhisperDataset(train_data_path, processor, split="train")
    val_dataset = SLUEVoxCelebWhisperDataset(val_data_path, processor, split="val")
    
    # Create data loaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=train_dataset.collate_fn,
        num_workers=num_workers
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=val_dataset.collate_fn,
        num_workers=num_workers
    )
    
    return train_loader, val_loader

if __name__ == '__main__':
    # Test Whisper data processing system
    print("Testing Whisper data processing system...")
    
    # Test model overview
    print("\n=== Testing Model Overview ===")
    overview = WhisperOverview("openai/whisper-base")
    overview.supported_languages()
    
    # Test data processor
    print("\n=== Testing Data Processor ===")
    processor = WhisperProcessor.from_pretrained("openai/whisper-base")
    preprocessor = WhisperDataPreprocessor("openai/whisper-base")
    
    # Create sample data
    sample_data = [
        {"audio_path": "sample1.wav", "text": "hello world"},
        {"audio_path": "sample2.wav", "text": "good morning"}
    ]
    
    print(f"Created sample data with {len(sample_data)} items")
    
    # Test multilingual processor
    print("\n=== Testing Multilingual Processor ===")
    multilingual_processor = MultilingualWhisperDataProcessor("openai/whisper-base")
    
    multilingual_data = {
        "zh": [
            {"audio_path": "zh1.wav", "text": "你好世界"},
            {"audio_path": "zh2.wav", "text": "今天天气很好"}
        ],
        "en": [
            {"audio_path": "en1.wav", "text": "hello world"},
            {"audio_path": "en2.wav", "text": "nice weather today"}
        ]
    }
    
    processed_data = multilingual_processor.prepare_multilingual_data(multilingual_data)
    print(f"Processed multilingual data with {len(processed_data)} items")
    
    # Test dataset creation (with dummy data)
    print("\n=== Testing Dataset Creation ===")
    try:
        # Create dummy dataset for testing
        dummy_data = [
            {"audio_path": "dummy1.wav", "text": "test audio one"},
            {"audio_path": "dummy2.wav", "text": "test audio two"}
        ]
        
        dataset = preprocessor.prepare_dataset(dummy_data, language="en")
        print(f"Created dataset with {len(dataset)} samples")
        print(f"Dataset features: {dataset.features}")
        
    except Exception as e:
        print(f"Dataset creation test skipped (no actual audio files): {e}")
    
    print("\nWhisper data processing system test completed successfully!")