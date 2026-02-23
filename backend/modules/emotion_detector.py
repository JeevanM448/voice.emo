import torch
import torch.nn as nn
import librosa
import numpy as np
import os
import logging
import joblib
import json

# Re-define the architecture (must match training script)
class EmotionCNN(nn.Module):
    def __init__(self, n_classes=7):
        super(EmotionCNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv1d(120, 64, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            
            nn.Conv1d(64, 128, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),
            
            nn.Conv1d(128, 256, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.dropout = nn.Dropout(0.4)
        self.fc = nn.Linear(256, n_classes)
        
    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        return x

# Global variables for model and parameters
model = None
device = torch.device("cpu")
scaler = None
label_mapping = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_custom_model():
    global model, device, scaler, label_mapping
    # Paths relative to this file (backend/modules/emotion_detector.py)
    base_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    model_path = os.path.join(base_path, "best_emotion_model.pth")
    scaler_path = os.path.join(base_path, "scaler.joblib")
    mapping_path = os.path.join(base_path, "label_mapping.json")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    
    try:
        if os.path.exists(mapping_path):
            with open(mapping_path, 'r') as f:
                label_mapping = json.load(f)
            logger.info("Label mapping loaded.")
        else:
            logger.error(f"Mapping file not found at {mapping_path}")
            return

        if os.path.exists(model_path):
            n_classes = len(label_mapping)
            model = EmotionCNN(n_classes=n_classes)
            model.load_state_dict(torch.load(model_path, map_location=device))
            model.to(device)
            model.eval()
            logger.info(f"Custom CNN Model loaded successfully from {model_path}")
        else:
            logger.warning(f"Model file not found at {model_path}.")
            
        if os.path.exists(scaler_path):
            scaler = joblib.load(scaler_path)
            logger.info("Scaler loaded.")
        else:
            logger.error(f"Scaler not found at {scaler_path}")
    except Exception as e:
        logger.error(f"Error loading model assets: {e}")

# Call load once
load_custom_model()

def detect_emotion(audio_path):
    """
    Predicts emotion using the custom CNN model (MFCC + Delta + Delta-Delta).
    """
    global model, device, scaler, label_mapping
    
    if model is None or scaler is None or label_mapping is None:
        load_custom_model()
        if model is None or scaler is None or label_mapping is None:
            return "Error (Model Assets Not Loaded)"

    try:
        # Preprocessing settings (must match training)
        SAMPLE_RATE = 16000
        N_MFCC = 40
        MAX_PAD_LEN = 162
        
        # 1. Load and Preprocess
        audio, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
        audio, _ = librosa.effects.trim(audio)
        
        # 2. Extract Features (MFCC + Delta + Delta-Delta)
        mfccs = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=N_MFCC)
        delta_mfccs = librosa.feature.delta(mfccs)
        delta2_mfccs = librosa.feature.delta(mfccs, order=2)
        
        combined = np.concatenate((mfccs, delta_mfccs, delta2_mfccs), axis=0)
        
        # Padding or Truncating
        if combined.shape[1] < MAX_PAD_LEN:
            padding = MAX_PAD_LEN - combined.shape[1]
            combined = np.pad(combined, ((0, 0), (0, padding)), mode='constant')
        else:
            combined = combined[:, :MAX_PAD_LEN]
            
        # 3. Scaling (must match training reshaped format: N_steps, N_features)
        combined_reshaped = combined.T.reshape(-1, 120)
        combined_scaled = scaler.transform(combined_reshaped)
        combined_final = combined_scaled.reshape(MAX_PAD_LEN, 120).T
        
        # 4. Inference
        input_tensor = torch.FloatTensor(combined_final).unsqueeze(0).to(device)
        with torch.no_grad():
            outputs = model(input_tensor)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
            
            prediction_idx = np.argmax(probs)
            confidence = probs[prediction_idx]
            
            logger.info(f"Raw Probabilities: {probs}")
            logger.info(f"Predicted: {label_mapping[str(prediction_idx)]} | Confidence: {confidence:.4f}")
                
            return label_mapping.get(str(prediction_idx), "Neutral")

    except Exception as e:
        logger.error(f"Inference error: {e}")
        return "Error"

