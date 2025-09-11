# Audio Signal Processing: Basic Representation and File Operations
import librosa
import soundfile as sf
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# Load audio file
def load_audio(file_path, target_sr=16000):
    """Load audio file and resample to target sample rate"""
    y, sr = librosa.load(file_path, sr=target_sr)
    return y, sr

# Save audio file
def save_audio(y, sr, file_path, format='wav'):
    """Save audio file"""
    sf.write(file_path, y, sr, format=format.upper())

# Audio signal analysis
def analyze_audio(y, sr):
    """Analyze basic audio signal properties"""
    duration = len(y) / sr
    return {
        'length': len(y),
        'sample_rate': sr,
        'duration': duration,
        'dtype': y.dtype,
        'min_value': y.min(),
        'max_value': y.max(),
        'rms': np.sqrt(np.mean(y**2))
    }

# Generate sample audio for demonstration
print("Generating sample audio...")
sample_duration = 2.0  # seconds
sample_rate = 16000
t = np.linspace(0, sample_duration, int(sample_rate * sample_duration))
# Generate a simple sine wave with some noise
y = np.sin(2 * np.pi * 440 * t) + 0.1 * np.random.randn(len(t))

# Analyze audio
audio_info = analyze_audio(y, sample_rate)

# Display results
print(f"Audio Length: {audio_info['length']} samples")
print(f"Sample Rate: {audio_info['sample_rate']} Hz")
print(f"Duration: {audio_info['duration']:.2f} seconds")
print(f"Data Type: {audio_info['dtype']}")
print(f"Value Range: [{audio_info['min_value']:.3f}, {audio_info['max_value']:.3f}]")
print(f"RMS: {audio_info['rms']:.3f}")

# Save sample audio
save_audio(y, sample_rate, "sample_audio.wav")
print("Sample audio saved as 'sample_audio.wav'")

# Load and analyze the saved audio
print("\nLoading saved audio...")
loaded_y, loaded_sr = load_audio("sample_audio.wav")
loaded_info = analyze_audio(loaded_y, loaded_sr)

print(f"Loaded Audio - Length: {loaded_info['length']}, Sample Rate: {loaded_info['sample_rate']} Hz")
print(f"Audio processing completed successfully!")