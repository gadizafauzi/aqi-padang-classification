# Spesifikasi Tampilan Website (Dashboard Demo ML) — AQI Padang Classification

Dokumen ini menjadi acuan resmi bagi **AI agent** maupun **developer** untuk memoles dan mengembangkan antarmuka web `src/streamlit/aqi_padang_app.py` sebagai **dashboard analisis dan demo Machine Learning** untuk presentasi akademik kepada dosen.

---

## 1. Tujuan & Posisi Aplikasi

- **Tujuan:** Menyajikan hasil eksperimen, metodologi *time-series*, evaluasi model, dan simulasi prediksi AQI-US 3 jam ke depan secara transparan, interaktif, dan mudah dipahami saat demo akademik.
- **Stack:** **Streamlit** (`src/streamlit/aqi_padang_app.py`) + **Plotly** (`plotly>=5.20` perlu ditambahkan ke `requirements.txt`).
- **Gaya Visual:** *Modern Clean Academic* — tema terang profesional, tipografi jelas, aksen biru/slate (`#0f294a`, `#0284c7`), serta warna semantik standar kategori AQI-US.

---

## 2. Struktur Navigasi (Top Navbar Horizontal)

Gunakan navigasi horizontal di bagian atas (*top navbar* tanpa sidebar default) dengan **5 menu**:

1. **Overview** (Halaman Utama)
2. **Eksplorasi Data**
3. **Evaluasi Model**
4. **Simulasi Prediksi** (tombol CTA utama)
5. **Metodologi**

---

## 3. Kebutuhan Fungsional per Halaman

### A. Overview
- **KPI Performa Model Terpilih (`SVM + Lag AQI`):**
  - Akurasi Test (`0,80`, delta `+0,10` vs Baseline Persistensi `0,70`)
  - Macro-F1 (`0,67`)
  - Balanced Accuracy (`0,65`)
  - Model & Skenario (`SVC · dengan_lag_aqi`)
- **Ringkasan Dataset:** Total data mentah (`2.073` baris per jam), blok 3 jam (`589` baris), dataset supervised (`585` baris), rentang tanggal pengamatan, dan proporsi split kronologis (`70% / 15% / 15%`).
- **Grafik Tren AQI Utama (Plotly):** *Line chart* interaktif `aqius` terhadap `waktu_wib`, dilengkapi garis batas horizontal ambang kategori AQI (`50` Baik, `100` Sedang, `150` Tidak Sehat bagi Kelompok Sensitif) dan tooltip informatif.

### B. Eksplorasi Data (EDA)
- **Filter Rentang Tanggal:** Memungkinkan pemfilteran data `dataset_3h.csv` secara interaktif.
- **Distribusi Kategori AQI:** *Bar chart* jumlah/proporsi kategori AQI pada periode terpilih (memperlihatkan perbedaan distribusi September–Oktober vs November).
- **Pola Diurnal (Per Jam WIB):** *Bar/line chart* rata-rata AQI berdasarkan jam lokal (`00:00–23:00 WIB`).
- **Ringkasan Variabel Cuaca:** Statistik ringkas (`min`, `mean`, `max`) untuk suhu, kelembapan, tekanan udara, dan kecepatan angin.

### C. Evaluasi Model
Seluruh angka metrik dan *confusion matrix* dibaca **secara dinamis** dari `log/training_log.json` (gunakan `@st.cache_data`), bukan *hardcoded*.
- **Perbandingan Semua Model & Skenario:**
  - Tabel dan *grouped bar chart* (Plotly) membandingkan Akurasi, Balanced Accuracy, dan Macro-F1 untuk:
    - Baseline Persistensi
    - Model terbaik `dengan_lag_aqi` (`SVM`, `Decision Tree`, `Random Forest`, dll. yang tercatat di `training_log.json`)
    - Ringkasan skenario `hanya_cuaca_waktu` (*weather-only*) untuk membuktikan kontribusi fitur lag AQI (`r ≈ 0,96`).
- **Confusion Matrix:** Heatmap interaktif (Plotly) pada data uji kronologis (`89` titik).
- **Catatan Kritis & *Distribution Shift*:** Panel khusus yang menjelaskan secara objektif bahwa periode uji (19–30 November) hanya berisi kelas `Baik` dan `Sedang`, serta recall kelas `Sedang` masih terbatas (`8/21 ≈ 38,1%`).

### D. Simulasi Prediksi
- **2 Mode Input:**
  1. Pilih waktu pengamatan dari data historis (`dataset_3h.csv`).
  2. Isi manual 10 parameter input sesuai `SCHEMA` di `src/predict.py`.
- **Output Prediksi:**
  - Memanggil `predict_input(data)` dari `src/predict.py` (tangani `ValueError` dengan `st.error`).
  - Kartu hasil prediksi berwarna sesuai kategori AQI + saran kesehatan.
  - **Grafik Distribusi Probabilitas (Plotly):** *Horizontal bar chart* menampilkan probabilitas seluruh kelas dari `out["probability"]`, bukan hanya nilai tertinggi.

### E. Metodologi
- **Alur Pipeline End-to-End:** Visualisasi/ringkasan tahapan dari `data_udara.csv` → pembersihan (`pm25_conc` dibuang, `aqicn` dikecualikan karena `r ≈ 0,99`) → agregasi 3 jam → *feature engineering* lag & rolling → `chronological_split` → tuning & evaluasi.
- **Panduan Lengkap 6 Kategori AQI-US:** Menampilkan seluruh 6 kategori (`Baik`, `Sedang`, `Tidak Sehat bagi Kelompok Sensitif`, `Tidak Sehat`, `Sangat Tidak Sehat`, `Berbahaya`) secara responsif.

---

## 4. Kebutuhan Non-Fungsional & Batasan Teknis

1. **Responsivitas:** Gunakan CSS media query (mis. `@media (max-width: 768px)`) agar `.stat-grid` dan kartu tidak bertumpuk atau terpotong di layar kecil.
2. **Performa:** Gunakan `@st.cache_data` untuk memuat `dataset_3h.csv` dan `log/training_log.json`.
3. **Integritas Backend:** Jangan mengubah signature maupun perilaku validasi `predict_input()` di `src/predict.py` atau fungsi di `src/pipeline.py`.
4. **Kepatuhan Visual:** Ikuti prinsip tata letak, kontras, dan hierarki dari skill `impeccable`.
5. **Anti-AI Slop & Anti-Halusinasi:**
   - Dilarang menulis teks pengisi generik (*AI slop*), klaim berlebihan, atau narasi yang tidak berdasar pada data proyek.
   - Seluruh angka metrik, rentang tanggal, jumlah baris, dan *confusion matrix* **wajib** dibaca langsung dari `log/training_log.json`, `config/config.yaml`, `config/params.yaml`, atau `data/processed/dataset_3h.csv`.
   - Setiap sumber data/referensi eksternal yang ditampilkan di UI harus merujuk jelas ke sumber asli proyek (data scraping API kualitas udara IQAir untuk Lubukbergalung, Padang, serta rujukan resmi BMKG/KLHK untuk peringatan kesehatan).

---

## 5. Kriteria Penerimaan (*Acceptance Criteria*)

- [ ] Aplikasi berjalan lancar via `streamlit run src/streamlit/aqi_padang_app.py` tanpa error/warning di terminal.
- [ ] Seluruh 5 menu navigasi (`Overview`, `Eksplorasi Data`, `Evaluasi Model`, `Simulasi Prediksi`, `Metodologi`) berfungsi dan menampilkan data dinamis dari `dataset_3h.csv` dan `log/training_log.json`.
- [ ] Halaman `Evaluasi Model` menampilkan perbandingan skenario lengkap, *confusion matrix*, dan penjelasan *distribution shift*.
- [ ] Halaman `Simulasi Prediksi` menampilkan bar chart probabilitas untuk semua kelas AQI.
- [ ] Seluruh pengujian di `tests/test_pipeline.py` tetap lulus (`11/11`).
