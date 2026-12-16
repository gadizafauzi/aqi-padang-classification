# Arsitektur Sistem & Alur Kode

Dokumen ini menjelaskan struktur direktori, modul Python di `src/`, serta aliran data dari CSV mentah hingga aplikasi prediksi.

---

## 1. Struktur Direktori

```text
aqi-padang-classification/
├── config/
│   ├── config.yaml              # Path file, metadata dataset, kategori AQI, skema input
│   └── params.yaml              # Random seed, rasio split, daftar fitur, grid hyperparameter
├── data/
│   ├── raw/data_udara.csv       # Data mentah hasil scraping per jam (2.073 baris)
│   └── processed/
│       ├── dataset_clean.csv    # Hasil cleaning
│       ├── dataset_3h.csv       # Hasil agregasi ke blok 3 jam (589 baris)
│       └── dataset_supervised.csv # Dataset siap latih dengan lag & target
├── docs/                        # Dokumentasi proyek untuk agent & developer
├── log/
│   └── training_log.json        # Log lengkap eksperimen, metrik, dan confusion matrix
├── models/
│   ├── model.joblib             # Model terpilih (dengan lag AQI)
│   └── model_weather_only.joblib # Model pembanding (tanpa lag AQI)
├── notebook/                    # Eksplorasi & analisis interaktif (.ipynb)
├── reports/                     # Grafik PNG hasil EDA dan evaluasi model
├── src/
│   ├── __init__.py
│   ├── pipeline.py              # Fungsi murni: load, clean, agregasi 3h, feature engineering, split
│   ├── train.py                 # Training, tuning validasi, refit, evaluasi test, simpan artefak
│   ├── predict.py               # Validasi input & inference untuk produksi/Streamlit
│   └── streamlit/
│       └── aqi_padang_app.py    # Antarmuka web publik berbasis Streamlit
└── tests/
    └── test_pipeline.py         # Smoke test & sanity check (anti-leakage, batas kategori, validasi)
```

---

## 2. Alur Pipeline Data (`src/pipeline.py`)

Semua fungsi di `src/pipeline.py` bersifat **fungsi murni** (*pure functions*) agar dapat digunakan ulang oleh `train.py`, notebook, dan unit test.

1. **`load_raw(path)`**
   Membaca `data/raw/data_udara.csv`.
2. **`clean(df)`**
   - Mengonversi `timestamp_ambil` dan `timestamp_data` (UTC).
   - Menghapus kolom yang seluruhnya `NaN` (seperti `pm25_conc`) atau bernilai konstan (`city`, `state`, `country`, `latitude`, `longitude`, `main_pollutant_us`).
   - Menghapus duplikat hasil *scraping* ulang berdasarkan seluruh kolom kecuali `timestamp_ambil`.
   - Mengurutkan baris berdasarkan `timestamp_ambil`.
3. **`to_3h_series(clean_df)`**
   - Mengelompokkan data berdasarkan `timestamp_data` (karena AQI diperbarui tiap 3 jam, sedangkan cuaca tiap jam).
   - Fitur cuaca (`temperature_c`, `pressure_hpa`, `humidity_pct`, `wind_speed_ms`) dirata-ratakan per blok 3 jam.
   - `wind_direction_deg` dihitung menggunakan **rata-rata vektor** (`arctan2(mean(sin), mean(cos)) % 360`) agar sudut 0° dan 360° tidak menghasilkan rata-rata yang keliru.
   - `aqius` diambil nilai pertamanya (konstan dalam satu blok 3 jam).
4. **`make_features(series, horizon=1)`**
   - Mengonversi `timestamp_data` dari UTC ke waktu lokal WIB (`+7 jam`) untuk menghasilkan `hour_local`.
   - Encoding siklikal waktu & arah angin: `hour_sin`, `hour_cos`, `wind_dir_sin`, `wind_dir_cos`.
   - Fitur lag AQI:
     - `aqi_now`: nilai `aqius` saat `t`
     - `aqi_prev`: nilai `aqius` saat `t - 1` (3 jam lalu)
     - `aqi_roll_mean_4`: rata-rata bergerak 4 blok terakhir (12 jam terakhir)
   - Target prediksi: `target_aqi = aqius.shift(-horizon)` lalu dipetakan ke label kategori (`target`).
   - Baris dengan nilai `NaN` pada lag atau target dihapus.
5. **`chronological_split(df)`**
   - Memotong dataset secara berurutan waktu: **70% train**, **15% valid**, **15% test**.

---

## 3. Alur Training & Evaluasi (`src/train.py`)

Saat menjalankan `python -m src.train`:

1. Menjalankan `build_all()` dan menyimpan 3 CSV hasil proses ke `data/processed/`.
2. Membagi data secara kronologis (`tr`, `va`, `te`) dan menyiapkan gabungan `trva = concat([tr, va])`.
3. Menjalankan dua skenario eksperimen:
   - **`dengan_lag_aqi`**: cuaca + waktu + lag AQI (11 fitur).
   - **`hanya_cuaca_waktu`**: cuaca + waktu saja (8 fitur).
4. Menghitung 2 *baseline* pada validasi dan test:
   - `mayoritas`: `DummyClassifier(strategy="most_frequent")`.
   - `persistensi`: memprediksi kategori 3 jam lagi sama dengan `current_category` saat ini.
5. Melakukan *grid search* pada set **validasi** untuk 9 algoritma (`decision_tree`, `random_forest`, `gradient_boosting`, `xgboost`, `svm`, `knn`, `adaboost`, `naive_bayes`, `logistic_regression`), diurutkan berdasarkan `(macro_f1, accuracy)`.
6. Memilih parameter terbaik per model, melatih ulang (*refit*) pada `train + valid`, menghitung `TimeSeriesSplit(n_splits=5)` CV pada `train + valid`, lalu mengevaluasi pada set **test**.
7. Memilih model terbaik per skenario berdasarkan **`valid_macro_f1`** (bukan skor test, agar tidak terjadi *test leakage*).
8. Menyimpan artefak ke `models/model.joblib` dan `models/model_weather_only.joblib`, serta menyimpan log lengkap ke `log/training_log.json`.

> **Catatan `XGBoost`:** `src/train.py` memiliki fallback `HAS_XGBOOST`. Jika `xgboost` tidak terinstall (tidak tercantum wajib di `requirements.txt`), pemanggilan model `xgboost` akan memunculkan `ImportError`.

---

## 4. Alur Inference (`src/predict.py`) & Aplikasi Web (`aqi_padang_app.py`)

- **`validate_input(data)`** memeriksa kelengkapan 10 key wajib (`aqi_now`, `aqi_prev`, `aqi_prev2`, `aqi_prev3`, `temperature_c`, `humidity_pct`, `pressure_hpa`, `wind_speed_ms`, `wind_direction_deg`, `hour_local`), memastikan tidak kosong/NaN/boolean, bertipe numerik, dan berada dalam rentang `config/config.yaml`.
- **`to_feature_row(data, features)`** menghitung `aqi_roll_mean_4` dari rata-rata 4 input AQI (`aqi_now`, `aqi_prev`, `aqi_prev2`, `aqi_prev3`) serta komponen `sin`/`cos` untuk `wind_direction_deg` dan `hour_local`.
- **`predict_input(data, weather_only=False)`** mengembalikan dictionary berisi:
  - `prediction`: label kategori hasil prediksi
  - `probability`: probabilitas per kelas (diurutkan dari tertinggi)
  - `persistence_baseline`: kategori AQI saat ini (`aqi_to_category(data["aqi_now"])`)
  - `model_name`: nama algoritma yang dipakai
  - `features_used`: daftar fitur yang masuk ke model
- **Streamlit (`src/streamlit/aqi_padang_app.py`)** menyediakan antarmuka publik untuk memantau kualitas udara, menampilkan saran kesehatan berdasarkan kategori AQI, dan melakukan simulasi prediksi 3 jam ke depan.
