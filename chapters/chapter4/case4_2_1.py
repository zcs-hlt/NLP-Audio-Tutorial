# Wav2Vec2-based Emotion Classification Model
import torch
import torch.nn as nn
from transformers import Wav2Vec2Model

class Wav2Vec2ForEmotionClassification(nn.Module):
    """Wav2Vec2-based emotion classification model"""
    
    def __init__(self, model_name="facebook/wav2vec2-base", num_classes=3):
        super(Wav2Vec2ForEmotionClassification, self).__init__()
        
        # Load pre-trained Wav2Vec2 model
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(model_name)
        
        # Get hidden dimension
        hidden_size = self.wav2vec2.config.hidden_size
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size // 2, num_classes)
        )
        
        # Emotion labels
        self.emotion_labels = ['positive', 'negative', 'neutral']
    
    def forward(self, input_values, attention_mask=None):
        # Wav2Vec2 encoding
        outputs = self.wav2vec2(input_values, attention_mask=attention_mask)
        
        # Get last hidden state
        hidden_states = outputs.last_hidden_state  # (batch_size, seq_len, hidden_size)
        
        # Global average pooling
        if attention_mask is not None:
            # Use attention mask for masked average pooling
            mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
            sum_embeddings = torch.sum(hidden_states * mask_expanded, dim=1)
            sum_mask = mask_expanded.sum(dim=1)
            sum_mask = torch.clamp(sum_mask, min=1e-9)
            pooled_output = sum_embeddings / sum_mask
        else:
            # Simple average pooling
            pooled_output = torch.mean(hidden_states, dim=1)
        
        # Classification
        logits = self.classifier(pooled_output)
        
        return logits
    
    def get_model_info(self):
        """Get model information"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'model_name': 'Wav2Vec2ForEmotionClassification',
            'num_classes': len(self.emotion_labels),
            'emotion_labels': self.emotion_labels
        }

if __name__ == '__main__':
    # Test Wav2Vec2 emotion classification model
    print("Testing Wav2Vec2 emotion classification model...")
    
    # Initialize model
    model = Wav2Vec2ForEmotionClassification()
    
    # Get model information
    model_info = model.get_model_info()
    print(f"Model: {model_info['model_name']}")
    print(f"Total parameters: {model_info['total_parameters']:,}")
    print(f"Trainable parameters: {model_info['trainable_parameters']:,}")
    print(f"Number of classes: {model_info['num_classes']}")
    print(f"Emotion labels: {model_info['emotion_labels']}")
    
    # Test model forward pass
    print("\nTesting model forward pass...")
    batch_size = 2
    seq_length = 1000
    input_values = torch.randn(batch_size, seq_length)
    attention_mask = torch.ones(batch_size, seq_length)
    
    with torch.no_grad():
        outputs = model(input_values, attention_mask)
        print(f"Input shape: {input_values.shape}")
        print(f"Attention mask shape: {attention_mask.shape}")
        print(f"Output shape: {outputs.shape}")
        print(f"Output logits: {outputs}")
    
    # Test without attention mask
    print("\nTesting without attention mask...")
    with torch.no_grad():
        outputs_no_mask = model(input_values)
        print(f"Output shape (no mask): {outputs_no_mask.shape}")
        print(f"Output logits (no mask): {outputs_no_mask}")
    
    print(f"\nWav2Vec2 emotion classification model test completed successfully!")
