import os
import joblib
import pandas as pd
from typing import Dict, Any

# Path ke artifacts (Asumsi API dijalankan dari dalam folder api/)
PREPROCESSOR_PATH = '../preprocessing/output/preprocessor.pkl'
MODEL_PATH = '../training/output/rf_model.pkl'

_preprocessor = None
_model = None

def load_artifacts():
    global _preprocessor, _model
    if _preprocessor is None:
        if not os.path.exists(PREPROCESSOR_PATH):
            raise FileNotFoundError(f"Preprocessor tidak ditemukan di {PREPROCESSOR_PATH}")
        _preprocessor = joblib.load(PREPROCESSOR_PATH)
        
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model tidak ditemukan di {MODEL_PATH}")
        _model = joblib.load(MODEL_PATH)

def predict_fraud(data: Dict[str, Any]) -> int:
    """
    Melakukan prediksi fraud berdasarkan data mentah (sebelum di-preprocess).
    Mengembalikan 0 (Normal) atau 1 (Fraud).
    """
    load_artifacts()
    
    # 1. Bangun DataFrame dari single input
    df = pd.DataFrame([data])
    
    # 2. Feature Engineering (Membangun fitur turunan persis seperti saat training)
    df['selisih_tonase'] = df.get('tonase_surat_jalan', 0) - df.get('tonase_timbangan_riil', 0)
    df['selisih_porsi'] = df.get('porsi_laporan_dapur', 0) - df.get('porsi_diterima_sekolah', 0)
    df['selisih_waktu'] = df.get('waktu_tempuh_aktual', 0) - df.get('waktu_tempuh_standar', 0)
    
    # Drop kolom yang tidak diperlukan jika kebetulan dikirim
    cols_to_drop = ['id_transaksi', 'tanggal_distribusi', 'label_status']
    df.drop(columns=[c for c in cols_to_drop if c in df.columns], inplace=True, errors='ignore')
    
    # 3. Transformasi Preprocessing
    try:
        X_processed = _preprocessor.transform(df)
    except Exception as e:
        # Jika ada sekolah yang belum pernah dilihat saat training (Unseen categorical feature),
        # OneHotEncoder dengan handle_unknown='ignore' akan meng-handle-nya menjadi nol semua.
        raise ValueError(f"Gagal melakukan preprocessing data: {e}")
        
    # 4. Prediksi
    if hasattr(_model, "feature_names_in_"):
        X_processed = pd.DataFrame(X_processed, columns=_model.feature_names_in_)

    prediction = _model.predict(X_processed)
    
    return int(prediction[0])
