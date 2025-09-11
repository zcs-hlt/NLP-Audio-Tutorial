# Complete Wav2Vec2 Emotion Recognition Training System
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
import librosa
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# Import components from previous modules
from case4_1_1 import Wav2Vec2Dataset, collate_fn_wav2vec2, Wav2Vec2FeatureExtractor
from case4_2_1 import Wav2Vec2ForEmotionClassification

def create_simple_optimizer(model, learning_rate=1e-4):
    """Create simple optimizer"""
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    return optimizer

def evaluate_emotion_recognition(y_true, y_pred, emotion_labels):
    """Evaluate emotion recognition model"""
    accuracy = accuracy_score(y_true, y_pred)
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='macro', zero_division=0
    )
    micro_precision, micro_recall, micro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='micro', zero_division=0
    )
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro Precision: {macro_precision:.4f}")
    print(f"Macro Recall: {macro_recall:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Micro Precision: {micro_precision:.4f}")
    print(f"Micro Recall: {micro_recall:.4f}")
    print(f"Micro F1: {micro_f1:.4f}")
    
    return {
        'accuracy': accuracy,
        'macro_precision': macro_precision, 'macro_recall': macro_recall, 'macro_f1': macro_f1,
        'micro_precision': micro_precision, 'micro_recall': micro_recall, 'micro_f1': micro_f1
    }

def train_wav2vec2_emotion_model(model, train_loader, val_loader, num_epochs=30):
    """Train Wav2Vec2 emotion recognition model"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    # Create optimizer
    optimizer = create_simple_optimizer(model, learning_rate=1e-4)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=3, factor=0.5, verbose=True
    )
    
    # Loss function
    criterion = nn.CrossEntropyLoss()
    
    # Training history
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_accuracy': []
    }
    
    best_val_accuracy = 0.0
    
    print(f"Starting training for {num_epochs} epochs...")
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
        for batch_idx, batch in enumerate(train_pbar):
            input_values = batch['input_values'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].squeeze().to(device)
            
            optimizer.zero_grad()
            
            outputs = model(input_values, attention_mask=attention_mask)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        train_loss /= len(train_loader)
        history['train_loss'].append(train_loss)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        
        val_pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]")
        with torch.no_grad():
            for batch in val_pbar:
                input_values = batch['input_values'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].squeeze().to(device)
                
                outputs = model(input_values, attention_mask=attention_mask)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                val_pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{correct/total:.4f}'})
        
        val_loss /= len(val_loader)
        val_accuracy = correct / total
        
        history['val_loss'].append(val_loss)
        history['val_accuracy'].append(val_accuracy)
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        print(f'Epoch {epoch+1}: Train Loss: {train_loss:.4f}, '
              f'Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.4f}')
        
        # Save best model
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            torch.save(model.state_dict(), 'best_emotion_model.pth')
            print(f"Saved best model with validation accuracy: {val_accuracy:.4f}")
    
    print(f"\nTraining completed!")
    print(f"Best validation accuracy: {best_val_accuracy:.4f}")
    return history

class EnsembleEmotionModel:
    """Ensemble emotion recognition model"""
    
    def __init__(self, models, weights=None):
        self.models = models
        self.weights = weights if weights is not None else [1.0] * len(models)
        
        # Normalize weights
        total_weight = sum(self.weights)
        self.weights = [w / total_weight for w in self.weights]
    
    def predict(self, input_values, attention_mask=None):
        """Ensemble prediction"""
        all_logits = []
        
        for model in self.models:
            model.eval()
            with torch.no_grad():
                logits = model(input_values, attention_mask=attention_mask)
                all_logits.append(logits)
        
        # Weighted average
        ensemble_logits = torch.zeros_like(all_logits[0])
        for logits, weight in zip(all_logits, self.weights):
            ensemble_logits += weight * logits
        
        return ensemble_logits
    
    def predict_proba(self, input_values, attention_mask=None):
        """Predict probabilities"""
        logits = self.predict(input_values, attention_mask)
        probabilities = torch.softmax(logits, dim=1)
        return probabilities

class CompleteFinetuningSystem:
    """Complete finetuning system"""
    
    def __init__(self, model_name="facebook/wav2vec2-base", num_classes=3):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Create model
        self.model = Wav2Vec2ForEmotionClassification(model_name, num_classes)
        self.model.to(self.device)
        
        # Feature extractor
        self.feature_extractor = Wav2Vec2FeatureExtractor(model_name)
        
        # Emotion labels
        self.emotion_labels = ['positive', 'negative', 'neutral']
    
    def prepare_data(self, data_df, batch_size=8, val_split=0.2):
        """Prepare data"""
        # Split data
        train_df, val_df = train_test_split(data_df, test_size=val_split, random_state=42)
        
        # Create datasets
        train_dataset = Wav2Vec2Dataset(train_df, self.feature_extractor.feature_extractor)
        val_dataset = Wav2Vec2Dataset(val_df, self.feature_extractor.feature_extractor)
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset, 
            batch_size=batch_size, 
            shuffle=True, 
            collate_fn=collate_fn_wav2vec2
        )
        val_loader = DataLoader(
            val_dataset, 
            batch_size=batch_size, 
            shuffle=False, 
            collate_fn=collate_fn_wav2vec2
        )
        
        return train_loader, val_loader
    
    def finetune(self, train_loader, val_loader, num_epochs=30, save_path='finetuned_model.pth'):
        """Finetune model"""
        history = train_wav2vec2_emotion_model(
            self.model, train_loader, val_loader, num_epochs
        )
        
        # Save final model
        torch.save(self.model.state_dict(), save_path)
        print(f"Model saved to: {save_path}")
        
        return history
    
    def evaluate(self, test_loader):
        """Evaluate model"""
        self.model.eval()
        all_predictions = []
        all_labels = []
        
        eval_pbar = tqdm(test_loader, desc="Evaluating")
        with torch.no_grad():
            for batch in eval_pbar:
                input_values = batch['input_values'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].squeeze().to(self.device)
                
                outputs = self.model(input_values, attention_mask=attention_mask)
                _, predicted = torch.max(outputs.data, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate evaluation metrics
        results = evaluate_emotion_recognition(all_labels, all_predictions, self.emotion_labels)
        
        return results
    
    def predict(self, audio_path, return_probabilities=False):
        """Predict single audio"""
        # Load audio
        y, sr = librosa.load(audio_path, sr=16000)
        
        # Use feature extractor
        inputs = self.feature_extractor.feature_extractor(
            y, 
            sampling_rate=16000, 
            return_tensors="pt",
            padding=True
        )
        
        input_values = inputs.input_values.to(self.device)
        attention_mask = inputs.attention_mask.to(self.device)
        
        # Predict
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(input_values, attention_mask=attention_mask)
            probabilities = torch.softmax(outputs, dim=1)
            predicted = torch.argmax(outputs, dim=1)
        
        emotion = self.emotion_labels[predicted.item()]
        
        if return_probabilities:
            return emotion, probabilities.cpu().numpy()
        else:
            return emotion
    
    def save_model(self, path):
        """Save model"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'emotion_labels': self.emotion_labels
        }, path)
        print(f"Complete model saved to: {path}")
    
    def load_model(self, path):
        """Load model"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.emotion_labels = checkpoint['emotion_labels']
        print(f"Model loaded from {path}")

if __name__ == '__main__':
    # Complete Wav2Vec2 emotion recognition training system
    print("Starting complete Wav2Vec2 emotion recognition training system...")
    
    # Create sample data for demonstration
    sample_data = {
        'id': [f'sample_{i}' for i in range(200)],
        'normalized_text': [f'Sample text {i}' for i in range(200)],
        'speaker_id': [f'speaker_{i%40}' for i in range(200)],
        'split': ['train'] * 160 + ['test'] * 40,
        'sentiment': ['Positive'] * 80 + ['Negative'] * 70 + ['Neutral'] * 50,
        'start_second': [0.0] * 200,
        'end_second': [5.0] * 200
    }
    
    # Create sample TSV file
    sample_df = pd.DataFrame(sample_data)
    sample_tsv_path = 'sample_wav2vec2_training_data.tsv'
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
        
        filename = f"sample_audio_{i}.wav"
        librosa.output.write_wav(filename, y, sample_rate)
        audio_files.append(filename)
    
    # Add audio file paths to dataframe
    sample_df['file_path'] = [f"sample_audio_{i%20}.wav" for i in range(200)]
    sample_df['emotion'] = sample_df['sentiment'].str.lower()
    
    # Initialize complete finetuning system
    print("Initializing complete finetuning system...")
    system = CompleteFinetuningSystem(model_name="facebook/wav2vec2-base")
    
    # Prepare data
    print("Preparing data...")
    train_loader, val_loader = system.prepare_data(sample_df, batch_size=4, val_split=0.2)
    
    print(f"Train loader: {len(train_loader)} batches")
    print(f"Validation loader: {len(val_loader)} batches")
    
    # Finetune model
    print("Starting model finetuning...")
    history = system.finetune(train_loader, val_loader, num_epochs=5, save_path='finetuned_emotion_model.pth')
    
    # Test prediction
    print("\nTesting prediction...")
    test_audio = audio_files[0]
    emotion, probabilities = system.predict(test_audio, return_probabilities=True)
    print(f"Predicted emotion for {test_audio}: {emotion}")
    print(f"Probabilities: {probabilities}")
    
    # Test ensemble model
    print("\nTesting ensemble model...")
    model1 = Wav2Vec2ForEmotionClassification("facebook/wav2vec2-base")
    model2 = Wav2Vec2ForEmotionClassification("facebook/wav2vec2-base")
    ensemble = EnsembleEmotionModel([model1, model2], weights=[0.5, 0.5])
    
    # Test ensemble prediction
    sample_batch = next(iter(train_loader))
    ensemble_logits = ensemble.predict(sample_batch['input_values'], sample_batch['attention_mask'])
    ensemble_probs = ensemble.predict_proba(sample_batch['input_values'], sample_batch['attention_mask'])
    print(f"Ensemble logits shape: {ensemble_logits.shape}")
    print(f"Ensemble probabilities shape: {ensemble_probs.shape}")
    
    print(f"\nComplete Wav2Vec2 emotion recognition training system test completed successfully!")
    print(f"Sample TSV file created: {sample_tsv_path}")
    
    # Clean up sample files
    import os
    os.remove(sample_tsv_path)
    for audio_file in audio_files:
        os.remove(audio_file)
