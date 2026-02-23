import torch
import librosa
import numpy as np
import joblib
import json
import torch.nn as nn

# Re-define the model architecture (must match training)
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

def predict_emotion(audio_path, model_path='best_emotion_model.pth', scaler_path='scaler.joblib', mapping_path='label_mapping.json'):
    # Load assets
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    
    with open(mapping_path, 'r') as f:
        mapping = json.load(f)
    
    scaler = joblib.load(scaler_path)
    
    model = EmotionCNN(n_classes=len(mapping))
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    # Preprocess
    SAMPLE_RATE = 16000
    N_MFCC = 40
    MAX_PAD_LEN = 162
    
    audio, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    audio, _ = librosa.effects.trim(audio)
    
    mfccs = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=N_MFCC)
    delta_mfccs = librosa.feature.delta(mfccs)
    delta2_mfccs = librosa.feature.delta(mfccs, order=2)
    
    combined = np.concatenate((mfccs, delta_mfccs, delta2_mfccs), axis=0)
    
    if combined.shape[1] < MAX_PAD_LEN:
        padding = MAX_PAD_LEN - combined.shape[1]
        combined = np.pad(combined, ((0, 0), (0, padding)), mode='constant')
    else:
        combined = combined[:, :MAX_PAD_LEN]
        
    # Scale (reshape to N, Features then back)
    # Scaler was fit on (N * 162, 120)
    combined_reshaped = combined.T.reshape(-1, 120)
    combined_scaled = scaler.transform(combined_reshaped)
    combined_final = combined_scaled.reshape(MAX_PAD_LEN, 120).T
    
    # Predict
    input_tensor = torch.FloatTensor(combined_final).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probs, 1)
        
    emotion = mapping[str(predicted.item())]
    return emotion, confidence.item()

if __name__ == "__main__":
    # Test with a sample if available
    import glob
    test_files = glob.glob("Angry/*.wav")
    if test_files:
        res, conf = predict_emotion(test_files[0])
        print(f"Test File: {test_files[0]}")
        print(f"Predicted: {res} ({conf*100:.2f}%)")
    else:
        print("No test file found in Angry/ folder.")
