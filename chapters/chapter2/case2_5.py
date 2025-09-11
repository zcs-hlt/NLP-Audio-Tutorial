# Audio Feature Extraction System
import librosa
import numpy as np
import json
from tqdm import tqdm

# Import feature extraction functions from previous modules
def extract_time_domain_features(y):
    """Extract time domain features"""
    features = {}
    features['mean'] = np.mean(y)
    features['std'] = np.std(y)
    features['max'] = np.max(y)
    features['min'] = np.min(y)
    features['range'] = features['max'] - features['min']
    features['peak_amplitude'] = np.max(np.abs(y))
    features['rms'] = np.sqrt(np.mean(y**2))
    features['zcr'] = np.sum(np.diff(np.signbit(y))) / len(y)
    features['skewness'] = np.mean(((y - features['mean']) / features['std'])**3)
    features['kurtosis'] = np.mean(((y - features['mean']) / features['std'])**4) - 3
    return features

def extract_energy_features(y, frame_length=2048, hop_length=512):
    """Extract energy features"""
    frames = librosa.util.frame(y, frame_length=frame_length, hop_length=hop_length)
    frame_energy = np.sum(frames**2, axis=0)
    features = {}
    features['energy_mean'] = np.mean(frame_energy)
    features['energy_std'] = np.std(frame_energy)
    features['energy_max'] = np.max(frame_energy)
    features['energy_min'] = np.min(frame_energy)
    return features

def extract_spectral_features(y, sr):
    """Extract spectral features"""
    features = {}
    features['spectral_centroid'] = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    features['spectral_bandwidth'] = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
    features['spectral_rolloff'] = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
    features['spectral_contrast'] = np.mean(librosa.feature.spectral_contrast(y=y, sr=sr))
    features['spectral_flatness'] = np.mean(librosa.feature.spectral_flatness(y=y))
    return features

def extract_mfcc_features(y, sr, n_mfcc=13):
    """Extract MFCC features"""
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
    
    features = {}
    features['mfcc_mean'] = np.mean(mfcc, axis=1)
    features['mfcc_std'] = np.std(mfcc, axis=1)
    features['mfcc_max'] = np.max(mfcc, axis=1)
    features['mfcc_min'] = np.min(mfcc, axis=1)
    features['mfcc_delta_mean'] = np.mean(mfcc_delta, axis=1)
    features['mfcc_delta_std'] = np.std(mfcc_delta, axis=1)
    features['mfcc_delta2_mean'] = np.mean(mfcc_delta2, axis=1)
    features['mfcc_delta2_std'] = np.std(mfcc_delta2, axis=1)
    return features, mfcc

def normalize_audio(y, method='peak'):
    """Normalize audio"""
    if method == 'peak':
        y_normalized = y / np.max(np.abs(y))
    elif method == 'rms':
        y_normalized = y / np.sqrt(np.mean(y**2))
    elif method == 'zscore':
        y_normalized = (y - np.mean(y)) / np.std(y)
    else:
        raise ValueError("Normalization method must be 'peak', 'rms', or 'zscore'")
    return y_normalized

class AudioFeatureExtractor:
    """Audio feature extractor"""
    
    def __init__(self, target_sr=16000):
        self.target_sr = target_sr
    
    def extract_all_features(self, audio_path):
        """Extract all features"""
        # Load audio
        y, sr = librosa.load(audio_path, sr=self.target_sr)
        
        # Normalize
        y = normalize_audio(y, method='peak')
        
        # Extract features
        features = {}
        
        # Time domain features
        features.update(extract_time_domain_features(y))
        features.update(extract_energy_features(y))
        
        # Spectral features
        features.update(extract_spectral_features(y, sr))
        
        # MFCC features
        mfcc_features, mfcc = extract_mfcc_features(y, sr)
        features.update(mfcc_features)
        
        # Add metadata
        features['duration'] = len(y) / sr
        features['sample_rate'] = sr
        features['num_samples'] = len(y)
        
        return features, mfcc
    
    def extract_features_batch(self, audio_paths):
        """Extract features in batch"""
        all_features = []
        all_mfccs = []
        
        for audio_path in tqdm(audio_paths, desc="Extracting features"):
            features, mfcc = self.extract_all_features(audio_path)
            all_features.append(features)
            all_mfccs.append(mfcc)
        
        return all_features, all_mfccs
    
    def save_features(self, features, output_path):
        """Save features to file"""
        # Convert numpy arrays to lists for JSON serialization
        features_serializable = {}
        for key, value in features.items():
            if isinstance(value, np.ndarray):
                features_serializable[key] = value.tolist()
            else:
                features_serializable[key] = value
        
        with open(output_path, 'w') as f:
            json.dump(features_serializable, f, indent=2)

# Generate sample audio files for demonstration
print("Generating sample audio files...")
sample_duration = 2.0
sample_rate = 16000
t = np.linspace(0, sample_duration, int(sample_rate * sample_duration))

# Create multiple sample audio files
audio_files = []
for i in range(3):
    # Create different audio signals
    freq = 440 + i * 220  # Different frequencies
    y = (np.sin(2 * np.pi * freq * t) + 
         0.5 * np.sin(2 * np.pi * freq * 2 * t) + 
         0.1 * np.random.randn(len(t)))
    
    # Normalize
    y = y / np.max(np.abs(y))
    
    # Save audio file
    filename = f"sample_audio_{i+1}.wav"
    librosa.output.write_wav(filename, y, sample_rate)
    audio_files.append(filename)

print(f"Generated {len(audio_files)} sample audio files")

# Test feature extraction system
print("\nTesting audio feature extraction system...")
extractor = AudioFeatureExtractor(target_sr=16000)

# Extract features from single audio file
print("Extracting features from single audio file...")
features, mfcc = extractor.extract_all_features(audio_files[0])

# Display feature summary
print(f"\nFeature Extraction Summary:")
print(f"Duration: {features['duration']:.2f} seconds")
print(f"Sample Rate: {features['sample_rate']} Hz")
print(f"RMS: {features['rms']:.4f}")
print(f"Spectral Centroid: {features['spectral_centroid']:.2f} Hz")
print(f"MFCC shape: {mfcc.shape}")

# Extract features from multiple audio files
print("\nExtracting features from multiple audio files...")
all_features, all_mfccs = extractor.extract_features_batch(audio_files)

# Save features
print("Saving features...")
extractor.save_features(features, "sample_features.json")

print(f"\nAudio feature extraction system test completed successfully!")
print(f"Processed {len(audio_files)} audio files")
print(f"Features saved to: sample_features.json")