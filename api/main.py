from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from predict import predict_fraud, load_artifacts

# Inisialisasi Aplikasi FastAPI
app = FastAPI(
    title="API Deteksi Fraud Distribusi MBG",
    description="API untuk mendeteksi kecurangan distribusi Makan Bergizi Gratis menggunakan Random Forest",
    version="1.0.0"
)

# Load model saat aplikasi startup
@app.on_event("startup")
def startup_event():
    try:
        load_artifacts()
        print("Model dan Preprocessor berhasil dimuat.")
    except Exception as e:
        print(f"Peringatan Startup: {e}")

# Schema Pydantic untuk Request Validation
class DistribusiInput(BaseModel):
    nama_sekolah: str = Field(..., description="Nama sekolah tujuan distribusi")
    tonase_surat_jalan: float = Field(..., description="Tonase bahan mentah di surat jalan")
    tonase_timbangan_riil: float = Field(..., description="Tonase bahan mentah saat ditimbang riil")
    standar_konversi: float = Field(..., description="Standar konversi porsi per satuan")
    porsi_laporan_dapur: int = Field(..., description="Jumlah porsi yang dilaporkan dapur")
    porsi_diterima_sekolah: int = Field(..., description="Jumlah porsi yang diterima sekolah")
    waktu_tempuh_standar: float = Field(..., description="Waktu tempuh standar dalam menit")
    waktu_tempuh_aktual: float = Field(..., description="Waktu tempuh aktual dalam menit")

class PrediksiResponse(BaseModel):
    status: str
    is_fraud: bool
    label: int
    message: str

@app.get("/")
def read_root():
    return {"message": "Selamat datang di API Deteksi Fraud MBG. Gunakan /docs untuk dokumentasi API."}

@app.post("/predict", response_model=PrediksiResponse)
def predict_endpoint(data: DistribusiInput):
    try:
        # Konversi Pydantic model menjadi dictionary
        input_data = data.model_dump()
        
        # Panggil fungsi prediksi
        prediction = predict_fraud(input_data)
        
        is_fraud = bool(prediction == 1)
        
        return PrediksiResponse(
            status="success",
            is_fraud=is_fraud,
            label=prediction,
            message="Terdeteksi Fraud/Kecurangan!" if is_fraud else "Distribusi Normal (Tidak ada indikasi Fraud)"
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
