# Prediksi Kategori Kualitas Udara (AQI) — Lubukbergalung, Padang

Proyek Machine Learning *end-to-end* untuk memantau dan memprediksi **kategori kualitas udara (AQI-US) 3 jam ke depan** di wilayah Lubukbergalung, Padang, Sumatera Barat berdasarkan riwayat AQI, kondisi cuaca, dan waktu lokal, dilengkapi aplikasi web interaktif berbasis **Streamlit**.

## Ringkasan Evaluasi Model
Evaluasi pada data uji kronologis (**89 titik**, 19–30 November 2026) setelah pemilihan model pada data validasi:

| Model / Baseline | Akurasi | Balanced Acc. | Macro-F1 |
|---|---|---|---|
| Baseline Persistensi (*tidak berubah*) | 0,70 | 0,59 | 0,59 |
| **SVM + Riwayat AQI (Model Terpilih)** | **0,80** | **0,65** | **0,67** |
| Decision Tree / Random Forest + Riwayat AQI | 0,79 / 0,78 | 0,56 / 0,54 | 0,56 / 0,52 |
| Hanya Cuaca + Jam (9 model) | 0,07–0,39 | 0,06–0,50 | 0,09–0,43 |

**Catatan & Temuan Utama:**
- Sinyal prediksi paling kuat berasal dari **riwayat AQI sebelumnya** (autokorelasi lag-1 ≈ 0,96), sedangkan variabel cuaca saja belum cukup informatif.
- Model **SVM** melampaui baseline persistensi pada data uji, namun recall kelas `Sedang` masih terbatas (8/21 ≈ 38,1%).
- Terjadi pergeseran distribusi kelas antar-periode (Oktober cenderung lebih tinggi, November lebih rendah), dan kelas `Tidak Sehat` tidak muncul pada periode data uji.

## Struktur Proyek
```
config/            config.yaml (path, batas kategori AQI, skema input) & params.yaml (seed, split, grid)
data/raw/          data_udara.csv (data mentah hasil scraping per jam)
data/processed/    dataset_clean.csv · dataset_3h.csv · dataset_supervised.csv
models/            model.joblib (dengan riwayat AQI) · model_weather_only.joblib
log/               training_log.json (parameter, metrik, matriks konfusi)
notebook/          data_cleansing · exploratory_data_analysis · preprocessing · modeling · insight (.ipynb)
reports/           visualisasi hasil EDA & evaluasi model
src/pipeline.py    cleaning, agregasi 3 jam, feature engineering, split kronologis
src/train.py       baseline, tuning, evaluasi, penyimpanan model & log
src/predict.py     validasi input & inference
src/streamlit/     aqi_padang_app.py (aplikasi web publik)
tests/             test_pipeline.py
requirements.txt · .gitignore
```

## Cara Menjalankan

Jalankan seluruh perintah dari direktori root proyek (`aqi-padang-classification/`).

### 1. Setup Virtual Environment & Dependensi
```powershell
cd aqi-padang-classification
python -m venv .venv

# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Windows CMD: .venv\Scripts\activate.bat
# Linux/macOS: source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Menjalankan Website (Streamlit)
```powershell
streamlit run src/streamlit/aqi_padang_app.py
```
Setelah berjalan, buka URL lokal yang tampil di terminal (umumnya `http://localhost:8501`). Tekan `Ctrl + C` untuk menghentikan server.

### 3. Menjalankan Pengujian
```powershell
pytest -v
# atau tanpa pytest:
python tests/test_pipeline.py
```

### 4. (Opsional) Melatih Ulang Model & Memperbarui Log
```powershell
python -m src.train
```

## Contoh Penggunaan Inference (`src/predict.py`)
```python
from src.predict import predict_input

predict_input(
    dict(
        aqi_now=30, aqi_prev=28, aqi_prev2=30, aqi_prev3=25,
        temperature_c=26, humidity_pct=90, pressure_hpa=972,
        wind_speed_ms=1.1, wind_direction_deg=90, hour_local=12,
    )
)
```
Input yang tidak valid (kolom hilang, kosong, bukan angka, atau di luar rentang) otomatis ditolak dengan `ValueError`.

## Metodologi & Desain Pipeline
- **Unit analisis (blok 3 jam):** Nilai AQI diperbarui tiap 3 jam per `timestamp_data`, sementara variabel cuaca berubah tiap jam (2.073 baris mentah → 589 blok waktu).
- **Pembersihan data:** Menghapus `pm25_conc` (100% kosong), kolom konstan, duplikat scraping, serta mengecualikan `aqicn` sebagai fitur (korelasi r ≈ 0,99 dengan `aqius`).
- **Pembagian data:** Split kronologis **70% train / 15% validasi / 15% test**; pemilihan hyperparameter dan model dilakukan pada set validasi.
- **Zona waktu:** `timestamp_*` dalam UTC; dikonversi ke WIB (UTC+7).

## Sumber Data & Disclaimer
Data berasal dari pengumpulan API kualitas udara (IQAir) untuk wilayah Lubukbergalung, Padang (18 September – 30 November 2026). Aplikasi ini bersifat informatif/edukatif dan **bukan** alat peringatan kesehatan resmi; rujuk informasi resmi BMKG atau KLHK untuk pengambilan keputusan kesehatan.
