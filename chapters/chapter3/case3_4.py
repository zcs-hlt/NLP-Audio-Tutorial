# Complete Emotion Recognition System
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import librosa
import numpy as np
import os
from tqdm import tqdm

# Import components from previous modules
from case3_1_2 import evaluate_emotion_recognition
from case3_2_2 import SLUEVoxCelebDataset, create_data_loaders
from case3_3_1 import AudioTransformer
    
import pdb
pdb.set_trace()
class EmotionRecognitionSystem:
    """Complete emotion recognition system"""
    
    def __init__(self, model_path=None, feature_dim=13, num_classes=3):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Create model
        self.model = AudioTransformer(
            input_dim=feature_dim,
            d_model=128,
            num_heads=4,
            num_layers=2,
            num_classes=num_classes
        )
        
        if model_path:
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        
        self.model.to(self.device)
        self.model.eval()
        
        # Emotion labels
        self.emotion_labels = ['positive', 'negative', 'neutral']
    
    def predict(self, audio_path, return_probabilities=False):
        """Predict emotion from audio file"""
        # Load audio
        y, sr = librosa.load(audio_path, sr=16000)
        
        # Extract MFCC features
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        
        # Pad or truncate to fixed length
        target_length = 100
        if mfcc.shape[1] > target_length:
            mfcc = mfcc[:, :target_length]
        else:
            mfcc = np.pad(mfcc, ((0, 0), (0, target_length - mfcc.shape[1])), 'constant')
        
        # Convert to tensor
        mfcc_tensor = torch.FloatTensor(mfcc).transpose(0, 1).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(mfcc_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            predicted = torch.argmax(outputs, dim=1)
        
        emotion = self.emotion_labels[predicted.item()]
        
        if return_probabilities:
            return emotion, probabilities.cpu().numpy()
        else:
            return emotion
    
    def batch_predict(self, audio_paths):
        """Batch prediction"""
        results = []
        
        for audio_path in audio_paths:
            try:
                emotion = self.predict(audio_path)
                results.append({
                    'audio_path': audio_path,
                    'emotion': emotion,
                    'status': 'success'
                })
            except Exception as e:
                results.append({
                    'audio_path': audio_path,
                    'emotion': None,
                    'status': f'error: {str(e)}'
                })
        
        return results
    
    def save_model(self, model_path):
        """Save model"""
        torch.save(self.model.state_dict(), model_path)
        print(f"Model saved to: {model_path}")
    
    def load_model(self, model_path):
        """Load model"""
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        print(f"Model loaded from: {model_path}")
    
    def train_model(self, train_loader, val_loader, num_epochs=10, learning_rate=0.001, save_path=None):
        """Train the emotion recognition model"""
        self.model.train()
        
        # Loss function and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
        
        # Training history
        train_losses = []
        val_losses = []
        val_accuracies = []
        best_val_acc = 0.0
        
        print(f"Starting training for {num_epochs} epochs...")
        
        for epoch in range(num_epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
            for batch_idx, (features, labels) in enumerate(pbar):
                features, labels = features.to(self.device), labels.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(features)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                pbar.set_postfix({'Loss': f'{loss.item():.4f}'})
            
            train_loss /= len(train_loader)
            train_losses.append(train_loss)
            
            # Validation phase
            self.model.eval()
            val_loss = 0.0
            correct = 0
            total = 0
            
            with torch.no_grad():
                for features, labels in val_loader:
                    features, labels = features.to(self.device), labels.to(self.device)
                    outputs = self.model(features)
                    loss = criterion(outputs, labels)
                    
                    val_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()
            
            val_loss /= len(val_loader)
            val_accuracy = correct / total
            
            val_losses.append(val_loss)
            val_accuracies.append(val_accuracy)
            
            # Learning rate scheduling
            scheduler.step(val_loss)
            
            print(f'Epoch {epoch+1}: Train Loss: {train_loss:.4f}, '
                  f'Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.4f}')
            
            # Save best model
            if val_accuracy > best_val_acc:
                best_val_acc = val_accuracy
                if save_path:
                    self.save_model(save_path)
                    print(f"New best model saved with validation accuracy: {val_accuracy:.4f}")
        
        print(f"\nTraining completed!")
        print(f"Best validation accuracy: {best_val_acc:.4f}")
        
        return {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'val_accuracies': val_accuracies,
            'best_val_acc': best_val_acc
        }
    
    def evaluate_model(self, test_loader):
        """Evaluate the model on test set"""
        self.model.eval()
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for features, labels in tqdm(test_loader, desc="Evaluating"):
                features, labels = features.to(self.device), labels.to(self.device)
                outputs = self.model(features)
                _, predicted = torch.max(outputs.data, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate evaluation metrics
        results = evaluate_emotion_recognition(all_labels, all_predictions)
        return results

if __name__ == '__main__':
    # Complete emotion recognition system training and evaluation
    print("Starting complete emotion recognition system training...")

    # Create sample data for demonstration
    sample_data = {
        'id': [f'sample_{i}' for i in range(200)],
        'normalized_text': [f'Sample text {i}' for i in range(200)],
        'speaker_id': [f'speaker_{i%20}' for i in range(200)],
        'split': ['train'] * 160 + ['test'] * 40,
        'sentiment': ['Positive'] * 80 + ['Negative'] * 70 + ['Neutral'] * 50,
        'start_second': [0.0] * 200,
        'end_second': [5.0] * 200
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

    print(f"Dataset size: {len(dataset)}")
    print(f"Emotion distribution:\n{dataset.get_emotion_distribution()}")

    # Create data loaders
    print("\nCreating data loaders...")
    train_loader, val_loader, test_loader = create_data_loaders(
        dataset, batch_size=8, train_ratio=0.8, val_ratio=0.1
    )

    print(f"Train loader: {len(train_loader)} batches")
    print(f"Validation loader: {len(val_loader)} batches")
    print(f"Test loader: {len(test_loader)} batches")

    # Initialize system
    system = EmotionRecognitionSystem()

    # Train the model
    print("\nStarting model training...")
    model_save_path = "emotion_recognition_model.pth"
    training_history = system.train_model(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=5,
        learning_rate=0.001,
        save_path=model_save_path
    )

    # Evaluate the trained model
    print("\nEvaluating trained model...")
    test_results = system.evaluate_model(test_loader)

    # Test prediction with trained model
    print("\nTesting prediction with trained model...")
    sample_audio_path = "sample_audio.wav"
    # Generate sample audio for testing
    duration = 5.0
    sample_rate = 16000
    t = np.linspace(0, duration, int(sample_rate * duration))
    y = np.sin(2 * np.pi * 440 * t) + 0.1 * np.random.randn(len(t))
    y = y / np.max(np.abs(y))
    librosa.output.write_wav(sample_audio_path, y, sample_rate)

    # Predict emotion
    emotion, probabilities = system.predict(sample_audio_path, return_probabilities=True)
    print(f"Predicted emotion: {emotion}")
    print(f"Probabilities: {probabilities}")

    # Test batch prediction
    print("\nTesting batch prediction...")
    audio_files = [sample_audio_path] * 3
    results = system.batch_predict(audio_files)
    for result in results:
        print(f"{result['audio_path']}: {result['emotion']}")

    print(f"\nComplete emotion recognition system training and evaluation completed successfully!")
    print(f"Model saved to: {model_save_path}")
    print(f"Best validation accuracy: {training_history['best_val_acc']:.4f}")

    # Clean up sample files
    os.remove(sample_tsv_path)
    os.remove(sample_audio_path)