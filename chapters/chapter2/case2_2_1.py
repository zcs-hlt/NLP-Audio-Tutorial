# Audio Visualization: Waveform, Spectrogram and Mel Spectrogram
import matplotlib.pyplot as plt
import librosa
import librosa.display
import numpy as np
from tqdm import tqdm

# Waveform visualization
def plot_waveform(y, sr, title="Waveform"):
    """Plot waveform"""
    plt.figure(figsize=(12, 4))
    librosa.display.waveshow(y, sr=sr)
    plt.title(title)
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.tight_layout()
    plt.show()

# Spectrogram visualization
def plot_spectrogram(y, sr, title="Spectrogram"):
    """Plot spectrogram"""
    D = librosa.stft(y)
    S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)
    
    plt.figure(figsize=(12, 6))
    librosa.display.specshow(S_db, sr=sr, x_axis='time', y_axis='hz')
    plt.colorbar(format='%+2.0f dB')
    plt.title(title)
    plt.tight_layout()
    plt.show()

# Mel spectrogram visualization
def plot_mel_spectrogram(y, sr, title="Mel Spectrogram"):
    """Plot mel spectrogram"""
    mel_spect = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    mel_spect_db = librosa.power_to_db(mel_spect, ref=np.max)
    
    plt.figure(figsize=(12, 6))
    librosa.display.specshow(mel_spect_db, sr=sr, x_axis='time', y_axis='mel')
    plt.colorbar(format='%+2.0f dB')
    plt.title(title)
    plt.tight_layout()
    plt.show()

# Generate sample audio for visualization
print("Generating sample audio for visualization...")
sample_duration = 3.0
sample_rate = 22050
t = np.linspace(0, sample_duration, int(sample_rate * sample_duration))

# Create a more complex audio signal
y = (np.sin(2 * np.pi * 440 * t) +  # A4 note
     0.5 * np.sin(2 * np.pi * 880 * t) +  # A5 note
     0.3 * np.sin(2 * np.pi * 1320 * t) +  # E6 note
     0.1 * np.random.randn(len(t)))  # Noise

# Normalize audio
y = y / np.max(np.abs(y))

print("Audio generated successfully!")
print(f"Duration: {sample_duration}s, Sample Rate: {sample_rate}Hz")

# Visualize all three types
print("\nGenerating visualizations...")

print("1. Waveform visualization...")
plot_waveform(y, sample_rate, "Sample Audio Waveform")

print("2. Spectrogram visualization...")
plot_spectrogram(y, sample_rate, "Sample Audio Spectrogram")

print("3. Mel Spectrogram visualization...")
plot_mel_spectrogram(y, sample_rate, "Sample Audio Mel Spectrogram")

print("All visualizations completed successfully!")

# Time domain feature extraction
def extract_time_domain_features(y):
    """Extract time domain features"""
    features = {}
    
    # Basic statistics
    features['mean'] = np.mean(y)
    features['std'] = np.std(y)
    features['max'] = np.max(y)
    features['min'] = np.min(y)
    features['range'] = features['max'] - features['min']
    
    # Peak amplitude
    features['peak_amplitude'] = np.max(np.abs(y))
    
    # RMS
    features['rms'] = np.sqrt(np.mean(y**2))
    
    # Zero Crossing Rate
    features['zcr'] = np.sum(np.diff(np.signbit(y))) / len(y)
    
    # Skewness and kurtosis
    features['skewness'] = np.mean(((y - features['mean']) / features['std'])**3)
    features['kurtosis'] = np.mean(((y - features['mean']) / features['std'])**4) - 3
    
    return features

# Energy feature extraction
def extract_energy_features(y, frame_length=2048, hop_length=512):
    """Extract energy features"""
    # Frame the signal
    frames = librosa.util.frame(y, frame_length=frame_length, hop_length=hop_length)
    
    # Calculate energy for each frame
    frame_energy = np.sum(frames**2, axis=0)
    
    features = {}
    features['energy_mean'] = np.mean(frame_energy)
    features['energy_std'] = np.std(frame_energy)
    features['energy_max'] = np.max(frame_energy)
    features['energy_min'] = np.min(frame_energy)
    
    return features

# Extract features from the generated audio
print("\nExtracting time domain features...")
time_features = extract_time_domain_features(y)
print("Time domain features extracted successfully!")

print("Extracting energy features...")
energy_features = extract_energy_features(y)
print("Energy features extracted successfully!")

print(f"\nTime Domain Features Summary:")
print(f"Mean: {time_features['mean']:.4f}")
print(f"RMS: {time_features['rms']:.4f}")
print(f"Zero Crossing Rate: {time_features['zcr']:.4f}")

print(f"\nEnergy Features Summary:")
print(f"Energy Mean: {energy_features['energy_mean']:.4f}")
print(f"Energy Std: {energy_features['energy_std']:.4f}")

print("\nAudio processing and feature extraction completed successfully!")