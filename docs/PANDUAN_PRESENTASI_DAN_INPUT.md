# Panduan Pengisian Data & Presentasi Proyek ke Dosen

Dokumen ini berisi panduan praktis untuk mengisi data simulasi di website serta alur presentasi proyek **aqi-padang-classification** kepada dosen.

---

## Bagian 1: Panduan Mengisi Data (Simulasi Prediksi)

Halaman **Simulasi Prediksi →** menyediakan 2 mode pengisian:

### Mode A: Gunakan Data Pengamatan Terakhir (Disarankan untuk Demo Cepat)
1. Pilih radio **"Gunakan data pengamatan terakhir"**.
2. Pilih salah satu waktu pengamatan dari dropdown (default: titik terakhir `30 Nov 2026`).
3. Website otomatis mengisi 10 parameter (`aqi_now` hingga `hour_local`) dari `data/processed/dataset_3h.csv` dan langsung menampilkan hasil prediksi serta grafik probabilitasnya.

### Mode B: Isi Kondisi Secara Manual (Untuk Uji Skenario)
Pilih radio **"Isi kondisi secara manual"**, masukkan 10 parameter sesuai batas valid `config/config.yaml`, lalu klik **"Lihat Prakiraan 3 Jam ke Depan"**:

| Field | Batas Valid | Tips Pengisian |
|---|---|---|
| `AQI Saat Ini` (`aqi_now`) | `0 – 500` | Nilai AQI-US sekarang (`t`). Ini adalah fitur paling berpengaruh (`r ≈ 0,96`). |
| `AQI 3 Jam Lalu` (`aqi_prev`) | `0 – 500` | Nilai AQI pada `t - 3 jam`. Buat konsisten dengan tren (`aqi_now`). |
| `AQI 6 Jam Lalu` (`aqi_prev2`) | `0 – 500` | Nilai AQI pada `t - 6 jam` (dipakai menghitung `aqi_roll_mean_4`). |
| `AQI 9 Jam Lalu` (`aqi_prev3`) | `0 – 500` | Nilai AQI pada `t - 9 jam` (dipakai menghitung `aqi_roll_mean_4`). |
| `Suhu Udara (°C)` | `15 – 40` | Suhu khas Padang: `24 – 33 °C`. |
| `Kelembapan (%)` | `20 – 100` | Kelembapan khas Padang: `65 – 95 %`. |
| `Tekanan Udara (hPa)` | `900 – 1100` | Tekanan khas data Lubukbergalung: `~970 – 1012 hPa`. |
| `Kecepatan Angin (m/s)` | `0 – 15` | Umumnya `0.5 – 4.0 m/s`. |
| `Arah Angin (0–360°)` | `0 – 360` | `0/360` = Utara, `90` = Timur, `180` = Selatan, `270` = Barat. |
| `Jam Lokal (WIB)` | `0 – 23` | Jam waktu Indonesia Barat (`0` = 00:00, `14` = 14:00). |

#### Contoh 3 Skenario Uji Siap Pakai Saat Demo
1. **Skenario Udara Bersih (`Baik`):**
   - `aqi_now=30, aqi_prev=28, aqi_prev2=30, aqi_prev3=25`, `temp=26, hum=90, press=972, wind=1.1, dir=90, hour=12`
2. **Skenario Transisi (`Sedang` / Waspada):**
   - `aqi_now=88, aqi_prev=82, aqi_prev2=75, aqi_prev3=70`, `temp=29, hum=78, press=1009, wind=2.1, dir=135, hour=14`
3. **Skenario Polusi Tinggi (`Tidak Sehat bagi Kelompok Sensitif`):**
   - `aqi_now=120, aqi_prev=115, aqi_prev2=110, aqi_prev3=105`, `temp=31, hum=72, press=1008, wind=0.8, dir=180, hour=15`

> [!NOTE]
> Jika pada kasus tertentu label prediksi (`SVC.predict()`) berbeda dengan kelas probabilitas tertinggi di grafik batang, hal itu wajar pada `SVC(probability=True)` karena *Platt scaling* mengestimasi probabilitas via kalibrasi internal terpisah dari batas keputusan margin SVM.

---

## Bagian 2: Panduan Presentasi Proyek ke Dosen (5–8 Menit)

### Alur Demo Live di Website (`http://localhost:8501`)
1. **Menit 0–1 (Overview):**
   - Perkenalkan tujuan proyek: klasifikasi kategori AQI-US **3 jam ke depan** di **Lubukbergalung, Padang** dari data IQAir (`2.073` baris per jam → `589` blok 3 jam → `585` baris supervised).
   - Tunjukkan 4 KPI utama: **SVM + Lag AQI** mencapai Akurasi `0,80` (`+0,10` di atas Baseline Persistensi `0,70`) dan Macro-F1 `0,67` (`+0,09`).
2. **Menit 1–2.5 (Eksplorasi Data):**
   - Demonstrasikan **Filter Rentang Tanggal**: pilih bulan **November** (`2026/11/01 – 2026/11/30`) untuk menunjukkan bahwa kualitas udara membaik drastis dibanding September–Oktober.
3. **Menit 2.5–4.5 (Evaluasi Model — Bagian Paling Penting):**
   - Tunjukkan grafik perbandingan: skenario `dengan_lag_aqi` (`SVM: 0,80`) jauh melampaui skenario `hanya_cuaca_waktu` (`0,07–0,39`).
   - Buka **Confusion Matrix** (`svm`) dan jelaskan panel **Catatan Kritis (*Distribution Shift*)** secara jujur: data uji November hanya berisi `Baik` (68) dan `Sedang` (21), dengan recall `Sedang` `8/21 (38,1%)`.
4. **Menit 4.5–5.5 (Metodologi):**
   - Tekankan pencegahan *data leakage*: `chronological_split` (`70/15/15`), `TimeSeriesSplit`, pengecualian `aqicn` (`r ≈ 0,99`), dan rata-rata vektor arah angin.
5. **Menit 5.5–7 (Simulasi Prediksi):**
   - Jalankan 1 prediksi dari data historis + 1 prediksi input manual (mis. skenario `aqi_now=120`) dan tunjukkan grafik distribusi probabilitasnya.

### Antisipasi Pertanyaan Kritis Dosen
- **Q: Kenapa tidak pakai `train_test_split` acak (random split)?**
  - **A:** Karena ini data deret waktu (*time-series*) dengan autokorelasi lag-1 sangat tinggi (`r ≈ 0,96`). *Random split* akan membocorkan informasi masa depan ke data latih (*data leakage*), sehingga evaluasi wajib menggunakan `chronological_split`.
- **Q: Kenapa `aqicn` dibuang dari fitur?**
  - **A:** Korelasi `aqicn` dengan `aqius` sangat tinggi (`r ≈ 0,99`), sehingga memasukkannya tidak menambah informasi independen dan berisiko mendominasi/membocorkan skala target.
- **Q: Kenapa fitur cuaca saja (`hanya_cuaca_waktu`) akurasinya rendah (`0,07–0,39`)?**
  - **A:** Fluktuasi AQI jangka pendek (3 jam) sangat dipengaruhi oleh kondisi udara sesaat sebelumnya (autokorelasi lag AQI), sedangkan variabel cuaca lokal saja tidak cukup menangkap sumber emisi maupun akumulasi polutan.
- **Q: Kenapa kelas `Tidak Sehat` tidak muncul di Confusion Matrix data uji?**
  - **A:** Terjadi *distribution shift* musiman/periode: pada periode Test (19–30 November 2026), kondisi udara di Lubukbergalung membaik sehingga hanya muncul kategori `Baik` dan `Sedang`. Solusi ke depan adalah memperpanjang pengumpulan data lintas musim.
