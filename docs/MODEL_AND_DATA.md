# Detail Dataset, Hasil Model, dan Catatan Penting

Dokumen ini merangkum karakteristik data, hasil evaluasi yang tercatat di `log/training_log.json` dan `README.md`, serta hal-hal penting (*gotchas*) yang perlu diperhatikan saat memodifikasi atau mengembangkan proyek ini.

---

## 1. Profil Dataset & Pembagian Kronologis

- **Lokasi:** Lubukbergalung, Padang, Sumatera Barat (zona waktu WIB / UTC+7).
- **Rentang Data Mentah:** 18 September – 30 November 2026 (`2.073` baris hasil scraping per jam → `589` blok waktu 3 jam).
- **Dataset Supervised (`dataset_supervised.csv`):** Total `585` baris setelah pembuangan nilai `NaN` dari lag (`aqi_roll_mean_4`) dan target (`shift(-1)`).

Pembagian data kronologis (`log/training_log.json`):

| Split | Jumlah Baris | Rentang Waktu | Distribusi Target |
|---|---|---|---|
| **Train (70%)** | 409 | 2026-09-18 09:00 s.d. 2026-11-08 09:00 | Sedang (256), Sensitif (116), Tidak Sehat (26), Baik (11) |
| **Valid (15%)** | 87 | 2026-11-08 12:00 s.d. 2026-11-19 06:00 | Baik (56), Sedang (31) |
| **Test (15%)** | 89 | 2026-11-19 09:00 s.d. 2026-11-30 09:00 | Baik (68), Sedang (21) |

### Pergeseran Distribusi (*Distribution Shift*)
- Pada periode **Train (September–awal November)**, kualitas udara didominasi kategori `Sedang` dan muncul kategori `Tidak Sehat bagi Kelompok Sensitif` serta `Tidak Sehat`.
- Pada periode **Valid & Test (November)**, kualitas udara membaik sehingga hanya muncul kategori `Baik` dan `Sedang`.
- Hal ini menyebabkan kelas `Tidak Sehat` dan `Tidak Sehat bagi Kelompok Sensitif` tidak diuji pada data test periode November.

---

## 2. Skema Input Inference (`config/config.yaml`)

Saat menggunakan `predict_input()` di `src/predict.py`, input harus berupa `dict` dengan 10 field berikut:

| Field | Rentang Valid | Satuan | Default | Keterangan |
|---|---|---|---|---|
| `aqi_now` | 0 – 500 | AQI-US | 65 | AQI saat ini (`t`) |
| `aqi_prev` | 0 – 500 | AQI-US | 64 | AQI 3 jam lalu (`t - 1`) |
| `aqi_prev2` | 0 – 500 | AQI-US | 63 | AQI 6 jam lalu (`t - 2`) |
| `aqi_prev3` | 0 – 500 | AQI-US | 62 | AQI 9 jam lalu (`t - 3`) |
| `temperature_c` | 15 – 40 | °C | 26 | Suhu udara |
| `humidity_pct` | 20 – 100 | % | 90 | Kelembapan relatif |
| `pressure_hpa` | 900 – 1100 | hPa | 972 | Tekanan udara |
| `wind_speed_ms` | 0 – 15 | m/s | 1.1 | Kecepatan angin |
| `wind_direction_deg` | 0 – 360 | derajat | 90 | Arah angin |
| `hour_local` | 0 – 23 | jam WIB | 12 | Jam lokal |

---

## 3. Ringkasan Hasil Evaluasi (Test Set: 89 Titik)

| Model / Skenario | Akurasi | Balanced Acc. | Macro-F1 |
|---|---|---|---|
| Baseline Persistensi (*tidak berubah*) | 0,70 | 0,59 | 0,59 |
| **SVM + Riwayat AQI (Model Terpilih)** | **0,80** | **0,65** | **0,67** |
| Decision Tree + Riwayat AQI | 0,79 | 0,56 | 0,56 |
| Random Forest + Riwayat AQI | 0,78 | 0,54 | 0,52 |
| Hanya Cuaca + Jam (9 model) | 0,07–0,39 | 0,06–0,50 | 0,09–0,43 |

---

## 4. Temuan & Catatan Pengembangan (*Gotchas*)

1. **Dominasi Fitur Lag:** Sinyal prediksi terkuat berasal dari riwayat AQI sebelumnya (autokorelasi lag-1 ≈ 0,96). Variabel cuaca saja tidak cukup untuk memprediksi AQI 3 jam ke depan secara akurat.
2. **Recall Kelas `Sedang` Masih Terbatas:** Pada data uji, model SVM terpilih hanya menangkap `8/21` (`≈ 38,1%`) kejadian kelas `Sedang`.
3. **Konsistensi Versi `scikit-learn`:** Artefak `models/*.joblib` disimpan bersama versi `sklearn` saat training (tercatat `1.9.1` di `log/training_log.json`). Jika terjadi perbedaan versi `scikit-learn` saat memuat `.joblib`, disarankan menjalankan ulang `python -m src.train`.
4. **Pengujian Sebelum Commit:** Selalu jalankan `python tests/test_pipeline.py` setelah mengubah `src/pipeline.py`, `src/predict.py`, atau `config/*.yaml` untuk memastikan tidak ada *data leakage* dan batas kategori tetap sesuai.
5. **Disclaimer Aplikasi:** Aplikasi Streamlit bersifat edukatif/informatif dan bukan sistem peringatan kesehatan resmi (rujuk BMKG/KLHK untuk keputusan resmi).
