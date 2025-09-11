# Spectral and MFCC Feature Extraction
import librosa
import numpy as np
from tqdm import tqdm

# Spectral feature extraction
def extract_spectral_features(y, sr):
    """Extract spectral features"""
    stft = librosa.stft(y)
    magnitude = np.abs(stft)
    
    features = {}
    
    # Spectral Centroid
    features['spectral_centroid'] = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    
    # Spectral Bandwidth
    features['spectral_bandwidth'] = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
    
    # Spectral Rolloff
    features['spectral_rolloff'] = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
    
    # Spectral Contrast
    features['spectral_contrast'] = np.mean(librosa.feature.spectral_contrast(y=y, sr=sr))
    
    # Spectral Flatness
    features['spectral_flatness'] = np.mean(librosa.feature.spectral_flatness(y=y))
    
    return features

# MFCC feature extraction
def extract_mfcc_features(y, sr, n_mfcc=13):
    """Extract MFCC features"""
    # Calculate MFCC
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    
    # Calculate first-order delta
    mfcc_delta = librosa.feature.delta(mfcc)
    
    # Calculate second-order delta
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
    
    features = {}
    
    # MFCC statistical features
    features['mfcc_mean'] = np.mean(mfcc, axis=1)
    features['mfcc_std'] = np.std(mfcc, axis=1)
    features['mfcc_max'] = np.max(mfcc, axis=1)
    features['mfcc_min'] = np.min(mfcc, axis=1)
    
    # Delta MFCC statistical features
    features['mfcc_delta_mean'] = np.mean(mfcc_delta, axis=1)
    features['mfcc_delta_std'] = np.std(mfcc_delta, axis=1)
    
    features['mfcc_delta2_mean'] = np.mean(mfcc_delta2, axis=1)
    features['mfcc_delta2_std'] = np.std(mfcc_delta2, axis=1)
    
    return features, mfcc

# Generate sample audio for feature extraction
print("Generating sample audio for feature extraction...")
sample_duration = 3.0
sample_rate = 22050
t = np.linspace(0, sample_duration, int(sample_rate * sample_duration))

# Create complex audio signal with multiple frequencies
y = (np.sin(2 * np.pi * 440 * t) +  # A4 note
     0.5 * np.sin(2 * np.pi * 880 * t) +  # A5 note
     0.3 * np.sin(2 * np.pi * 1320 * t) +  # E6 note
     0.1 * np.random.randn(len(t)))  # Noise

# Normalize audio
y = y / np.max(np.abs(y))

# Extract spectral features
print("Extracting spectral features...")
spectral_features = extract_spectral_features(y, sample_rate)

# Extract MFCC features
print("Extracting MFCC features...")
mfcc_features, mfcc = extract_mfcc_features(y, sample_rate, n_mfcc=13)

# Display results
print(f"\nSpectral Features:")
print(f"Spectral Centroid: {spectral_features['spectral_centroid']:.2f} Hz")
print(f"Spectral Bandwidth: {spectral_features['spectral_bandwidth']:.2f} Hz")
print(f"Spectral Rolloff: {spectral_features['spectral_rolloff']:.2f} Hz")
print(f"Spectral Contrast: {spectral_features['spectral_contrast']:.4f}")
print(f"Spectral Flatness: {spectral_features['spectral_flatness']:.4f}")

print(f"\nMFCC Features:")
print(f"MFCC shape: {mfcc.shape}")
print(f"MFCC mean (first 5): {mfcc_features['mfcc_mean'][:5]}")
print(f"MFCC std (first 5): {mfcc_features['mfcc_std'][:5]}")

print("\nSpectral and MFCC feature extraction completed successfully!")