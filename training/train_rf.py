import os
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Paths (membaca dari output preprocessing)
PREPROCESSING_OUTPUT_DIR = '../preprocessing/output'
OUTPUT_DIR = 'output'

def run_training():
    print("Memulai proses training...")
    
    # 1. Buat folder output jika belum ada
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 2. Load dataset hasil preprocessing
    try:
        X_train = pd.read_csv(os.path.join(PREPROCESSING_OUTPUT_DIR, 'X_train.csv'))
        y_train = pd.read_csv(os.path.join(PREPROCESSING_OUTPUT_DIR, 'y_train.csv'))
        X_test = pd.read_csv(os.path.join(PREPROCESSING_OUTPUT_DIR, 'X_test.csv'))
        y_test = pd.read_csv(os.path.join(PREPROCESSING_OUTPUT_DIR, 'y_test.csv'))
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Pastikan script run_preprocessing.py sudah dijalankan terlebih dahulu!")
        return

    # Pandas membaca y_train sebagai dataframe, kita ambil kolom pertamanya
    y_train = y_train.iloc[:, 0]
    y_test = y_test.iloc[:, 0]

    print(f"Data berhasil dimuat. Dimensi X_train: {X_train.shape}")
    
    # 3. Inisialisasi Model Random Forest
    print("Melatih model Random Forest...")
    rf_model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight='balanced', # Menangani jika ada imbalance dataset (normal vs fraud)
        n_jobs=-1
    )
    
    # 4. Training model
    rf_model.fit(X_train, y_train)
    print("Training selesai!")
    
    # 5. Evaluasi model
    print("\nMelakukan evaluasi pada data Testing...")
    y_pred = rf_model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    # 6. Simpan model
    model_path = os.path.join(OUTPUT_DIR, 'rf_model.pkl')
    print(f"\nMenyimpan model ke {model_path} ...")
    joblib.dump(rf_model, model_path)
    print("Selesai!")

if __name__ == "__main__":
    run_training()
