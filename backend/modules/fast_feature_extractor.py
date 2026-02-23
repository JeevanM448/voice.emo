import librosa
import numpy as np
import logging

logger = logging.getLogger(__name__)

def extract_fast_features(audio_path, sample_rate=16000):
    """
    Optimized Feature Extraction:
    Extracts MFCC, Pitch, Energy, and ZCR for lightweight models.
    """
    try:
        # Load audio (already truncated and resampled by audio_processor)
        y, sr = librosa.load(audio_path, sr=sample_rate)
        
        # 1. MFCC (13 coeffs is standard for lightweight)
        # Optimized: Reduce n_fft and hop_length for faster computation if precision allows
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfccs_mean = np.mean(mfccs.T, axis=0)
        
        # 2. Pitch (Fundamental Frequency)
        pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
        # Extract mean pitch where magnitude is dominant
        pitch_mean = np.mean(pitches[magnitudes > np.median(magnitudes)]) if np.any(magnitudes) else 0
        
        # 3. Energy (Root Mean Square)
        rms = librosa.feature.rms(y=y)
        rms_mean = np.mean(rms)
        
        # 4. Zero Crossing Rate
        zcr = librosa.feature.zero_crossing_rate(y)
        zcr_mean = np.mean(zcr)
        
        # Combine into a single feature vector
        features = np.hstack([mfccs_mean, pitch_mean, rms_mean, zcr_mean])
        
        return features
        
    except Exception as e:
        logger.error(f"Feature extraction failed: {e}")
        return None

def get_feature_names():
    return [f"mfcc_{i}" for i in range(13)] + ["pitch", "energy", "zcr"]
