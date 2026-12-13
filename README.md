# Prediksi Kategori Kualitas Udara (AQI) Lubukbergalung, Padang

Projek Machine Learning (RPL3504, Politeknik Negeri Padang) yang mengubah dataset mentah `data_udara.csv`
menjadi pipeline lengkap: cleansing → EDA → preprocessing → modeling → prototipe **Streamlit**.

**Tugas ML:** klasifikasi kategori AQI-US **3 jam ke depan** dari cuaca, jam, dan riwayat AQI.

## Hasil singkat (jujur)
| Data uji (89 titik, 19–30 Nov 2026) | Akurasi | Balanced acc. | Macro-F1 |
|---|---|---|---|
| Baseline persistensi ("tidak berubah") | 0,70 | 0,59 | 0,59 |
| SVM + riwayat AQI (model terpilih) | 0,80 | 0,65 | 0,67 |
| Decision Tree / Random Forest + riwayat AQI | 0,79 / 0,78 | 0,56 / 0,54 | 0,56 / 0,52 |
| Hanya cuaca + jam (9 model) | 0,07–0,39 | 0,06–0,50 | 0,09–0,43 |

- Hampir seluruh sinyal berasal dari **AQI sebelumnya** (autokorelasi lag-1 ≈ 0,96); cuaca nyaris tidak informatif.
- Model **SVM** melampaui baseline persistensi pada data uji, namun recall kelas 'Sedang' di data uji masih terbatas (8/21 ≈ 38,1%).
- Distribusi kelas **bergeser** (Oktober tinggi, November rendah); kelas 'Tidak Sehat*' tidak ada di data uji.
- Detail dan keterbatasan: `notebook/insight.ipynb` dan halaman *Evaluasi Model* di aplikasi.

## Struktur folder
```
config/            config.yaml (path, kategori AQI, skema input) · params.yaml (seed, split, grid)
data/raw/          data_udara.csv (data mentah)
data/processed/    dataset_clean.csv · dataset_3h.csv · dataset_supervised.csv
models/            model.joblib (dengan riwayat AQI) · model_weather_only.joblib
log/               training_log.json (parameter, metrik, matriks konfusi)
notebook/          data_cleansing · exploratory_data_analysis · preprocessing · modeling · insight (.ipynb)
reports/           gambar hasil EDA/model
src/pipeline.py    cleaning, agregasi 3 jam, fitur, split kronologis
src/train.py       baseline, tuning, evaluasi, simpan model & log
src/predict.py     validasi input + inference
src/streamlit/     aqi_padang_app.py (dashboard & prototipe)
tests/             test_pipeline.py
Dockerfile · requirements.txt · .gitignore
```

## Cara menjalankan
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.train                  # membuat ulang data olahan, model, dan log (disarankan)
streamlit run src/streamlit/aqi_padang_app.py
```
Tes: `python tests/test_pipeline.py` (atau `pytest`). Notebook: buka `notebook/` lalu *Restart & Run All*.

> Artefak `*.joblib` terikat versi scikit-learn. Jika muncul peringatan/galat saat memuat model, jalankan `python -m src.train`
> dengan versi library Anda. Hanya muat artefak joblib buatan sendiri.

## Contoh input → output (`src/predict.py`)
```python
from src.predict import predict_input
predict_input(dict(aqi_now=30, aqi_prev=28, aqi_prev2=30, aqi_prev3=25, temperature_c=26,
                   humidity_pct=90, pressure_hpa=972, wind_speed_ms=1.1,
                   wind_direction_deg=90, hour_local=12))
# {'prediction': 'Baik', 'probability': {'Baik': 0.99, ...}, 'persistence_baseline': 'Baik', ...}
```
Input tidak valid (kolom hilang, kosong, bukan angka, di luar rentang) ditolak dengan `ValueError` yang menjelaskan masalahnya.

## Keputusan desain penting
- **Unit analisis = blok 3 jam**: AQI konstan per `timestamp_data` sementara cuaca berubah tiap jam (2.073 baris mentah → 589 titik).
- **Dibuang:** `pm25_conc` (100% kosong), kolom konstan, duplikat scraping. **`aqicn` tidak dipakai sebagai fitur** (r ≈ 0,99 dengan `aqius`).
- **Split kronologis 70/15/15**, hiperparameter dipilih di validasi, model akhir dilatih ulang pada train+valid, uji dipakai sekali.
- **Baseline wajib:** mayoritas dan persistensi. Metrik hanya atas kelas yang muncul di data evaluasi.
- Waktu `timestamp_*` diasumsikan **UTC**; jam lokal = UTC+7 (WIB).

## Sumber data & etika
Data hasil scraping API kualitas udara (IQAir) untuk Lubukbergalung, 18 Sep–30 Nov 2026. Periksa ketentuan lisensi/penggunaan API
sebelum mempublikasikan data. Aplikasi ini **bukan** alat peringatan kesehatan resmi.
Bantuan AI dalam penyusunan kode/dokumentasi perlu dicantumkan sesuai ketentuan akademik.

## Keterkaitan dengan jobsheet
Bab 3 EDA → `exploratory_data_analysis.ipynb` · Bab 4 Preprocessing → `data_cleansing`, `preprocessing` ·
Bab 5 Formulasi masalah → bagian tujuan & desain di atas · Bab 6–8 Decision Tree/Regresi Logistik/ensemble → `modeling.ipynb` ·
Bab 11–12 Evaluasi & overfitting → `modeling.ipynb` (baseline, split kronologis, kurva kedalaman) ·
Bab 15–16 Responsible AI & prototipe → `insight.ipynb` (model card, smoke test), `src/streamlit/`, README ini.
