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
            emotion = self.predict(audio_path)
            results.append({
                'audio_path': audio_path,
                'emotion': emotion,
                'status': 'success'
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
    # Initialize emotion recognition system
    system = EmotionRecognitionSystem()
    
    # Load SLUE-VoxCeleb dataset
    dataset = SLUEVoxCelebDataset(
        data_path="../data/slue-voxceleb/slue-voxceleb_fine-tune.tsv",
        target_sr=16000,
        max_duration=5.0
    )
    
    print(f"Dataset size: {len(dataset)}")
    
    # Create data loaders
    train_loader, val_loader, test_loader = create_data_loaders(
        dataset, batch_size=8, train_ratio=0.8, val_ratio=0.1
    )
    
    # Train the model
    print("Starting model training...")
    model_save_path = "emotion_recognition_model.pth"
    training_history = system.train_model(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=10,
        learning_rate=0.001,
        save_path=model_save_path
    )
    
    # Evaluate the trained model
    print("Evaluating trained model...")
    test_results = system.evaluate_model(test_loader)
    
    print(f"Model saved to: {model_save_path}")
    print(f"Best validation accuracy: {training_history['best_val_acc']:.4f}")
    print(f"Test accuracy: {test_results['accuracy']:.4f}")