# CTC-based ASR Model Implementation
import torch
import torch.nn as nn
import torch.nn.functional as F

class CTCNetwork(nn.Module):
    """Improved CTC-based ASR network"""
    
    def __init__(self, config):
        super(CTCNetwork, self).__init__()
        
        self.config = config
        self.input_dim = config.feature_dim
        self.hidden_dim = config.hidden_dim
        self.num_layers = config.num_layers
        self.num_classes = config.vocab_size
        
        # Input projection layer
        self.input_projection = nn.Linear(self.input_dim, self.hidden_dim)
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=self.hidden_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            dropout=config.dropout if self.num_layers > 1 else 0,
            batch_first=True,
            bidirectional=True
        )
        
        # Output layer
        self.output_layer = nn.Linear(self.hidden_dim * 2, self.num_classes)
        
        # Dropout
        self.dropout = nn.Dropout(config.dropout)
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(self.hidden_dim * 2)
        
        # CTC loss
        self.ctc_loss = nn.CTCLoss(blank=0, reduction='mean')
    
    def forward(self, x, lengths=None):
        # x: (batch_size, time_steps, input_dim)
        batch_size, time_steps, _ = x.shape
        
        # Input projection
        x = self.input_projection(x)
        x = self.dropout(x)
        
        # Pack sequence
        if lengths is not None:
            x = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        
        # LSTM forward pass
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Unpack sequence
        if lengths is not None:
            lstm_out, _ = nn.utils.rnn.pad_packed_sequence(lstm_out, batch_first=True)
        
        # Layer normalization
        lstm_out = self.layer_norm(lstm_out)
        lstm_out = self.dropout(lstm_out)
        
        # Output layer
        logits = self.output_layer(lstm_out)
        
        return logits
    
    def compute_loss(self, logits, targets, target_lengths, input_lengths):
        """Compute CTC loss"""
        # Convert logits format to (T, N, C)
        logits = logits.permute(1, 0, 2)
        
        # Compute loss
        loss = self.ctc_loss(logits, targets, input_lengths, target_lengths)
        
        return loss
    
    def decode(self, logits, input_lengths, beam_size=1):
        """Decode using greedy or beam search"""
        if beam_size == 1:
            return self._greedy_decode(logits, input_lengths)
        else:
            return self._beam_search_decode(logits, input_lengths, beam_size)
    
    def _greedy_decode(self, logits, input_lengths):
        """Greedy decoding"""
        # Get most likely path
        _, predicted = torch.max(logits, dim=-1)  # (batch_size, time_steps)
        
        batch_size = predicted.shape[0]
        decoded_sequences = []
        
        for i in range(batch_size):
            sequence = predicted[i, :input_lengths[i]].cpu().numpy()
            # Merge repeats and remove blanks
            decoded = self._merge_repeats_and_remove_blanks(sequence)
            decoded_sequences.append(decoded)
        
        return decoded_sequences
    
    def _beam_search_decode(self, logits, input_lengths, beam_size):
        """Beam search decoding"""
        batch_size = logits.shape[0]
        decoded_sequences = []
        
        for i in range(batch_size):
            sequence_logits = logits[i, :input_lengths[i]]  # (time_steps, vocab_size)
            decoded = self._beam_search_single(sequence_logits, beam_size)
            decoded_sequences.append(decoded)
        
        return decoded_sequences
    
    def _beam_search_single(self, logits, beam_size):
        """Beam search for single sequence"""
        time_steps, vocab_size = logits.shape
        
        # Initialize beam
        beam = [(0, [])]  # (score, sequence)
        
        for t in range(time_steps):
            new_beam = []
            
            for score, sequence in beam:
                # Get top-k predictions
                top_k_scores, top_k_indices = torch.topk(logits[t], beam_size)
                
                for k in range(beam_size):
                    token = top_k_indices[k].item()
                    token_score = top_k_scores[k].item()
                    new_score = score + token_score
                    new_sequence = sequence + [token]
                    new_beam.append((new_score, new_sequence))
            
            # Keep top beam_size candidates
            beam = sorted(new_beam, key=lambda x: x[0], reverse=True)[:beam_size]
        
        # Get best sequence
        best_sequence = beam[0][1]
        decoded = self._merge_repeats_and_remove_blanks(best_sequence)
        
        return decoded
    
    def _merge_repeats_and_remove_blanks(self, sequence, blank=0):
        """Merge repeats and remove blanks"""
        if not sequence:
            return []
        
        result = []
        prev_token = None
        
        for token in sequence:
            if token != blank and token != prev_token:
                result.append(token)
            prev_token = token
        
        return result

class CTCBeamSearch:
    """CTC beam search decoder"""
    
    def __init__(self, beam_size=10, blank_token=0):
        self.beam_size = beam_size
        self.blank_token = blank_token
    
    def decode(self, logits, lengths):
        """Decode using beam search"""
        batch_size = logits.shape[0]
        decoded_sequences = []
        
        for i in range(batch_size):
            sequence_logits = logits[i, :lengths[i]]
            decoded = self._beam_search_single(sequence_logits)
            decoded_sequences.append(decoded)
        
        return decoded_sequences
    
    def _beam_search_single(self, logits):
        """Beam search for single sequence"""
        time_steps, vocab_size = logits.shape
        
        # Initialize beam
        beam = [(0, [])]  # (score, sequence)
        
        for t in range(time_steps):
            new_beam = []
            
            for score, sequence in beam:
                # Get top-k predictions
                top_k_scores, top_k_indices = torch.topk(logits[t], self.beam_size)
                
                for k in range(self.beam_size):
                    token = top_k_indices[k].item()
                    token_score = top_k_scores[k].item()
                    new_score = score + token_score
                    new_sequence = sequence + [token]
                    new_beam.append((new_score, new_sequence))
            
            # Keep top beam_size candidates
            beam = sorted(new_beam, key=lambda x: x[0], reverse=True)[:self.beam_size]
        
        # Get best sequence
        best_sequence = beam[0][1]
        decoded = self._merge_repeats_and_remove_blanks(best_sequence)
        
        return decoded
    
    def _merge_repeats_and_remove_blanks(self, sequence):
        """Merge repeats and remove blanks"""
        if not sequence:
            return []
        
        result = []
        prev_token = None
        
        for token in sequence:
            if token != self.blank_token and token != prev_token:
                result.append(token)
            prev_token = token
        
        return result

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
    
    def get_model_info(self):
        """Get model configuration information"""
        return {
            'input_dim': self.feature_dim,
            'hidden_dim': self.hidden_dim,
            'num_layers': self.num_layers,
            'vocab_size': self.vocab_size,
            'dropout': self.dropout,
            'beam_size': self.beam_size
        }

if __name__ == '__main__':
    # Test CTC-based ASR model
    print("Testing CTC-based ASR model...")
    
    # Initialize configuration
    config = ASRConfig()
    config.vocab_size = 50  # Example vocabulary size
    
    print(f"Model configuration: {config.get_model_info()}")
    
    # Initialize model
    model = CTCNetwork(config)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test model forward pass
    print("\nTesting model forward pass...")
    batch_size = 4
    time_steps = 100
    feature_dim = config.feature_dim
    
    # Create sample input
    x = torch.randn(batch_size, time_steps, feature_dim)
    lengths = torch.randint(50, time_steps, (batch_size,))
    
    print(f"Input shape: {x.shape}")
    print(f"Input lengths: {lengths}")
    
    # Forward pass
    with torch.no_grad():
        logits = model(x, lengths)
        print(f"Output logits shape: {logits.shape}")
    
    # Test CTC loss computation
    print("\nTesting CTC loss computation...")
    targets = torch.randint(1, config.vocab_size, (batch_size, 20))  # Example targets
    target_lengths = torch.randint(10, 20, (batch_size,))
    
    loss = model.compute_loss(logits, targets, target_lengths, lengths)
    print(f"CTC loss: {loss.item():.4f}")
    
    # Test greedy decoding
    print("\nTesting greedy decoding...")
    decoded_sequences = model.decode(logits, lengths, beam_size=1)
    print(f"Decoded sequences: {decoded_sequences}")
    
    # Test beam search decoding
    print("\nTesting beam search decoding...")
    decoded_sequences_beam = model.decode(logits, lengths, beam_size=5)
    print(f"Beam search decoded sequences: {decoded_sequences_beam}")
    
    # Test CTC beam search decoder
    print("\nTesting CTC beam search decoder...")
    beam_search_decoder = CTCBeamSearch(beam_size=10)
    beam_decoded = beam_search_decoder.decode(logits, lengths)
    print(f"Beam search decoder results: {beam_decoded}")
    
    print(f"\nCTC-based ASR model test completed successfully!")