import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

# Paths
DATASET_PATH = 'dataset_traceability_mbg.csv'
OUTPUT_DIR = 'output'

def run_preprocessing():
    print("Memulai proses preprocessing...")
    
    # 1. Buat folder output jika belum ada
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 2. Load dataset
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Dataset tidak ditemukan di {DATASET_PATH}")
        
    df = pd.read_csv(DATASET_PATH)
    print(f"Dataset berhasil di-load. Shape: {df.shape}")
    
    # 3. Feature Engineering (Membuat fitur turunan selisih)
    print("Melakukan feature engineering...")
    df['selisih_tonase'] = df['tonase_surat_jalan'] - df['tonase_timbangan_riil']
    df['selisih_porsi'] = df['porsi_laporan_dapur'] - df['porsi_diterima_sekolah']
    df['selisih_waktu'] = df['waktu_tempuh_aktual'] - df['waktu_tempuh_standar']
    
    # 4. Drop kolom yang tidak relevan untuk prediksi
    cols_to_drop = ['id_transaksi', 'tanggal_distribusi']
    df.drop(columns=cols_to_drop, inplace=True, errors='ignore')
    
    # 5. Memisahkan target (y) dan fitur (X)
    X = df.drop(columns=['label_status'])
    y = df['label_status']
    
    # 6. Preprocessing columns
    categorical_features = ['nama_sekolah']
    numerical_features = [col for col in X.columns if col not in categorical_features]
    
    print("Membangun ColumnTransformer (Scaler & Encoder)...")
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
        ]
    )
    
    # 7. Split data Train & Test
    print("Melakukan Train-Test Split (80% Train, 20% Test)...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 8. Fitting preprocessor pada data training dan transform
    print("Fitting dan transforming data...")
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    # Mendapatkan nama kolom setelah encoding
    cat_columns = preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_features)
    all_columns = numerical_features + list(cat_columns)
    
    # Convert kembali ke DataFrame
    X_train_df = pd.DataFrame(X_train_processed, columns=all_columns, index=X_train.index)
    X_test_df = pd.DataFrame(X_test_processed, columns=all_columns, index=X_test.index)
    
    # 9. Simpan output (Data & Preprocessor)
    print(f"Menyimpan hasil ke direktori {OUTPUT_DIR}/ ...")
    X_train_df.to_csv(os.path.join(OUTPUT_DIR, 'X_train.csv'), index=False)
    X_test_df.to_csv(os.path.join(OUTPUT_DIR, 'X_test.csv'), index=False)
    y_train.to_csv(os.path.join(OUTPUT_DIR, 'y_train.csv'), index=False)
    y_test.to_csv(os.path.join(OUTPUT_DIR, 'y_test.csv'), index=False)
    
    # Save preprocessor artifact
    preprocessor_path = os.path.join(OUTPUT_DIR, 'preprocessor.pkl')
    joblib.dump(preprocessor, preprocessor_path)
    
    print("Preprocessing selesai!")
    print(f"Dimensi X_train: {X_train_df.shape}")
    print(f"Dimensi X_test: {X_test_df.shape}")

if __name__ == "__main__":
    run_preprocessing()
