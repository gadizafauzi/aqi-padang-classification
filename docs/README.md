# Panduan Dokumentasi Proyek — AQI Padang Classification

Dokumentasi ini dirancang agar **AI agent** maupun **developer** dapat memahami struktur, alur kerja, konvensi, dan batasan proyek **aqi-padang-classification** dengan cepat tanpa harus membaca seluruh kode sumber terlebih dahulu.

## Daftar Dokumen

| Dokumen | Fokus Utama |
|---|---|
| [ARCHITECTURE.md](./ARCHITECTURE.md) | Struktur direktori, alur pipeline data (`pipeline.py`), training (`train.py`), inference (`predict.py`), dan aplikasi Streamlit. |
| [MODEL_AND_DATA.md](./MODEL_AND_DATA.md) | Detail dataset IQAir, skema fitur, *chronological split*, hasil eksperimen, dan catatan penting (*gotchas*). |
| [WEB_SPEC.md](./WEB_SPEC.md) | Spesifikasi tampilan website Streamlit (dashboard demo ML untuk dosen), kebutuhan halaman, dan kriteria penerimaan. |
| [IMPLEMENTATION_PLAN.md](./IMPLEMENTATION_PLAN.md) | Rencana implementasi bertahap (Fase 1–5) beserta checklist progres agar agent bekerja terarah per fase. |
| [GIT_WORKFLOW.md](./GIT_WORKFLOW.md) | Panduan bagi agent & developer untuk memeriksa status, melakukan commit, dan push ke repositori GitHub. |

---

## Ringkasan Cepat (Quick Reference untuk Agent)

- **Tujuan:** Memprediksi **kategori AQI-US 3 jam ke depan** (`horizon_steps: 1`, 1 langkah = 3 jam) di **Lubukbergalung, Padang, Sumatera Barat**.
- **Target Label (`aqi_categories` di `config/config.yaml`):**
  - `0–50`: `Baik`
  - `51–100`: `Sedang`
  - `101–150`: `Tidak Sehat bagi Kelompok Sensitif`
  - `151–200`: `Tidak Sehat`
  - `201–300`: `Sangat Tidak Sehat`
  - `301–500`: `Berbahaya`
- **Model Terpilih:** `svm` (dengan `StandardScaler` + `SVC(class_weight="balanced", probability=True)`) menggunakan skenario **`dengan_lag_aqi`**.
- **Artefak Model:**
  - `models/model.joblib` → model utama (cuaca + waktu + riwayat lag AQI).
  - `models/model_weather_only.joblib` → model pembanding tanpa lag AQI (hanya cuaca + waktu).

---

## Panduan Menjalankan (Jalankan dari Root Repo `aqi-padang-classification/`)

```powershell
# 1. Masuk ke root repo, buat & aktifkan virtual environment, lalu install dependensi
cd aqi-padang-classification
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Windows CMD: .venv\Scripts\activate.bat
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 2. Jalankan aplikasi web Streamlit (umumnya di http://localhost:8501)
streamlit run src/streamlit/aqi_padang_app.py

# 3. Jalankan pengujian (smoke test & sanity check)
pytest -v
# atau tanpa pytest:
python tests/test_pipeline.py

# 4. (Opsional) Jalankan ulang pipeline + training + evaluasi + simpan model & log
python -m src.train
```

---

## Aturan & Konvensi Penting untuk Agent

1. **Jangan gunakan random split.** Data bersifat deret waktu (*time-series*); semua pembagian data wajib menggunakan `chronological_split` (70% train, 15% validasi, 15% test) dan `TimeSeriesSplit` untuk *cross-validation*.
2. **Jangan bocorkan `target_aqi` atau `aqicn`.**
   - `aqicn` dikecualikan sebagai fitur karena berkorelasi sangat tinggi (`r ≈ 0,99`) dengan `aqius`.
   - `target_aqi` adalah nilai AQI pada `t + 1` langkah (3 jam ke depan) dan hanya dipakai untuk membentuk label `target`.
3. **Konfigurasi terpusat di `config/`.**
   - Path file, batas kategori AQI, zona waktu (`+7` WIB), dan rentang validasi input ada di `config/config.yaml`.
   - Hyperparameter grid, rasio split, daftar fitur, dan `random_state: 42` ada di `config/params.yaml`.
4. **Validasi input ketat di `src/predict.py`.** Setiap pemanggilan `predict_input(data)` akan melewati `validate_input(data)` yang melempar `ValueError` jika ada kolom hilang, bernilai `None`/`NaN`, bertipe `bool`/non-angka, atau di luar rentang `input_schema`.
5. **Keamanan artefak `joblib`.** `load_artifact()` hanya memuat file `.joblib` hasil `src/train.py` milik proyek ini sendiri (di-cache dengan `@lru_cache(maxsize=2)`).
6. **Anti-AI Slop, Anti-Halusinasi, & Sumber Jelas.**
   - Jangan menulis teks generik/bertele-tele (*AI slop*), klaim yang tidak terbukti, atau mengarang angka metrik/referensi.
   - Seluruh angka evaluasi dan profil data **wajib** merujuk langsung ke `log/training_log.json`, `config/*.yaml`, atau `data/processed/*.csv`.
   - Sumber data proyek harus selalu disebutkan secara jelas (IQAir untuk wilayah Lubukbergalung, Padang, serta rujukan resmi BMKG/KLHK sebagai disclaimer).
7. **Kerjakan per fase.** Untuk tugas implementasi bertahap, ikuti dan perbarui progres di [IMPLEMENTATION_PLAN.md](./IMPLEMENTATION_PLAN.md) satu fase pada satu waktu agar tidak melebihi batas konteks agent.
