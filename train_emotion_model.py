import os
import glob
import numpy as np
import librosa
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix, accuracy_score
import json

# Configuration
EMOTIONS = ['Angry', 'Disgusted', 'Fearful', 'Happy', 'Neutral', 'Sad', 'Surprised']
SAMPLE_RATE = 16000
N_MFCC = 40
MAX_PAD_LEN = 162  # Approximately 5 seconds of audio with default hop_length (512)
BATCH_SIZE = 128
EPOCHS = 80
PATIENCE = 10
LEARNING_RATE = 0.001
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

def extract_features(file_path):
    try:
        # Load audio (mono, 16000 Hz)
        audio, sr = librosa.load(file_path, sr=SAMPLE_RATE, mono=True)
        
        # Trim silence
        audio, _ = librosa.effects.trim(audio)
        
        # Extract MFCC
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)
        
        # Delta and Delta-Delta
        delta_mfccs = librosa.feature.delta(mfccs)
        delta2_mfccs = librosa.feature.delta(mfccs, order=2)
        
        # Stack all features (C, T)
        combined = np.concatenate((mfccs, delta_mfccs, delta2_mfccs), axis=0)
        
        # Padding or Truncating
        if combined.shape[1] < MAX_PAD_LEN:
            padding = MAX_PAD_LEN - combined.shape[1]
            combined = np.pad(combined, ((0, 0), (0, padding)), mode='constant')
        else:
            combined = combined[:, :MAX_PAD_LEN]
            
        return combined
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

def prepare_data():
    features = []
    labels = []
    
    print("Loading audio files and extracting features...")
    for emotion in EMOTIONS:
        folder_path = os.path.join('.', emotion)
        if not os.path.exists(folder_path):
            print(f"Warning: Folder {emotion} not found.")
            continue
            
        files = glob.glob(os.path.join(folder_path, '*.wav')) + glob.glob(os.path.join(folder_path, '*.mp3'))
        print(f"Processing {len(files)} files for emotion: {emotion}")
        
        for file in files:
            feat = extract_features(file)
            if feat is not None:
                features.append(feat)
                labels.append(emotion)
                
    return np.array(features), np.array(labels)

# Define Model
class EmotionCNN(nn.Module):
    def __init__(self, n_classes=7):
        super(EmotionCNN, self).__init__()
        # Input shape: (Batch, 120, 162)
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

def main():
    # 1. Load data
    X, y = prepare_data()
    print(f"Total samples: {len(X)}")
    
    # 2. Encode labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    n_classes = len(le.classes_)
    
    # Save label mapping
    label_mapping = {int(i): label for i, label in enumerate(le.classes_)}
    with open('label_mapping.json', 'w') as f:
        json.dump(label_mapping, f)
    print("Label mapping saved to label_mapping.json")
    
    # 3. Stratified 80/20 train-test split
    X_train, X_val, y_train, y_val = train_test_split(X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42)
    
    # 4. Normalize features (fit only on training data)
    # StandardScaler expects (N, Features). Our data is (N, C, T).
    # We will normalize per channel across all time steps and samples.
    # Ref: (N, 120, 162) -> (N * 162, 120)
    orig_shape_train = X_train.shape
    orig_shape_val = X_val.shape
    
    X_train_reshaped = X_train.transpose(0, 2, 1).reshape(-1, 120)
    X_val_reshaped = X_val.transpose(0, 2, 1).reshape(-1, 120)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_reshaped)
    X_val_scaled = scaler.transform(X_val_reshaped)
    
    X_train = X_train_scaled.reshape(orig_shape_train[0], orig_shape_train[2], 120).transpose(0, 2, 1)
    X_val = X_val_scaled.reshape(orig_shape_val[0], orig_shape_val[2], 120).transpose(0, 2, 1)
    
    # 5. Handle class imbalance
    class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float).to(DEVICE)
    
    # Print class distribution
    unique, counts = np.unique(y, return_counts=True)
    print("\nClass distribution:")
    for emotion, count in zip(unique, counts):
        print(f"{emotion}: {count}")
        
    # 6. Create DataLoaders
    train_dataset = TensorDataset(torch.Tensor(X_train), torch.LongTensor(y_train))
    val_dataset = TensorDataset(torch.Tensor(X_val), torch.LongTensor(y_val))
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    
    # 7. Model, Loss, Optimizer
    model = EmotionCNN(n_classes=n_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Save the scaler for inference
    import joblib
    joblib.dump(scaler, 'scaler.joblib')
    print("Scaler saved to scaler.joblib")
    
    # 8. Training Loop with Early Stopping
    print("\nStarting training...")
    best_val_acc = 0
    patience_counter = 0
    
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        train_preds = []
        train_labels = []
        
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(DEVICE), batch_y.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_preds.extend(predicted.cpu().numpy())
            train_labels.extend(batch_y.cpu().numpy())
            
        train_acc = accuracy_score(train_labels, train_preds)
        
        # Validation
        model.eval()
        val_loss = 0
        val_preds = []
        val_labels = []
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(DEVICE), batch_y.to(DEVICE)
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_preds.extend(predicted.cpu().numpy())
                val_labels.extend(batch_y.cpu().numpy())
        
        val_acc = accuracy_score(val_labels, val_preds)
        
        print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {train_loss/len(train_loader):.4f}, Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")
        
        # Early Stopping and Model Saving
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'best_emotion_model.pth')
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"Early stopping at epoch {epoch+1}")
                break
                
    # 9. Final Evaluation
    print("\nTraining completed.")
    model.load_state_dict(torch.load('best_emotion_model.pth'))
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    with torch.no_grad():
        for batch_X, batch_y in val_loader:
            batch_X, batch_y = batch_X.to(DEVICE), batch_y.to(DEVICE)
            outputs = model(batch_X)
            probs = torch.softmax(outputs, dim=1) # Satisfying Softmax requirement
            _, predicted = torch.max(outputs.data, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(batch_y.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
    final_val_acc = accuracy_score(all_labels, all_preds)
    print(f"Best Validation Accuracy: {final_val_acc:.4f}")
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(all_labels, all_preds)
    print(cm)
    
    # Print label indices for CM
    print("\nLabel Mapping for Confusion Matrix:")
    for i, label in label_mapping.items():
        print(f"{i}: {label}")
        
    print("\nModel ready for inference.")

if __name__ == '__main__':
    main()

