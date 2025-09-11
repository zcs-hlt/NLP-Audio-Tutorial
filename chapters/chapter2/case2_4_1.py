# Audio Preprocessing: Resampling and Normalization
import librosa
import numpy as np
from tqdm import tqdm

# Audio resampling
def resample_audio(y, original_sr, target_sr):
    """Resample audio"""
    if original_sr == target_sr:
        return y
    
    # Use librosa for resampling
    y_resampled = librosa.resample(y, orig_sr=original_sr, target_sr=target_sr)
    
    return y_resampled

# Audio normalization
def normalize_audio(y, method='peak'):
    """Normalize audio"""
    if method == 'peak':
        # Peak normalization
        y_normalized = y / np.max(np.abs(y))
    elif method == 'rms':
        # RMS normalization
        y_normalized = y / np.sqrt(np.mean(y**2))
    elif method == 'zscore':
        # Z-score normalization
        y_normalized = (y - np.mean(y)) / np.std(y)
    else:
        raise ValueError("Normalization method must be 'peak', 'rms', or 'zscore'")
    
    return y_normalized

# Generate sample audio for preprocessing
print("Generating sample audio for preprocessing...")
sample_duration = 2.0
sample_rate = 44100
t = np.linspace(0, sample_duration, int(sample_rate * sample_duration))

# Create audio signal with varying amplitude
y = (np.sin(2 * np.pi * 440 * t) +  # A4 note
     0.5 * np.sin(2 * np.pi * 880 * t) +  # A5 note
     0.1 * np.random.randn(len(t)))  # Noise

# Add some amplitude variation
y = y * (1 + 0.5 * np.sin(2 * np.pi * 0.5 * t))

print(f"Original audio - Duration: {sample_duration}s, Sample Rate: {sample_rate}Hz")
print(f"Original audio - Length: {len(y)}, Max: {np.max(np.abs(y)):.3f}")

# Test resampling
print("\nTesting resampling...")
y_16k = resample_audio(y, sample_rate, 16000)
print(f"Resampled audio - Sample Rate: 16000Hz, Length: {len(y_16k)}")

# Test different normalization methods
print("\nTesting normalization methods...")

# Peak normalization
y_peak = normalize_audio(y, method='peak')
print(f"Peak normalization - Max: {np.max(np.abs(y_peak)):.3f}")

# RMS normalization
y_rms = normalize_audio(y, method='rms')
print(f"RMS normalization - RMS: {np.sqrt(np.mean(y_rms**2)):.3f}")

# Z-score normalization
y_zscore = normalize_audio(y, method='zscore')
print(f"Z-score normalization - Mean: {np.mean(y_zscore):.3f}, Std: {np.std(y_zscore):.3f}")

# Test resampling and normalization together
print("\nTesting combined preprocessing...")
y_combined = resample_audio(y, sample_rate, 22050)
y_combined = normalize_audio(y_combined, method='peak')
print(f"Combined preprocessing - Sample Rate: 22050Hz, Length: {len(y_combined)}, Max: {np.max(np.abs(y_combined)):.3f}")

print("\nAudio preprocessing completed successfully!")