# Rencana Implementasi Bertahap — AQI Padang Classification

Dokumen ini membagi pekerjaan pengembangan (khususnya pemolesan dashboard Streamlit sesuai [WEB_SPEC.md](./WEB_SPEC.md)) menjadi **fase-fase kecil yang terisolasi**.

> [!IMPORTANT]
> **Aturan Eksekusi untuk Agent:**
> 1. Kerjakan **maksimal 1 fase per sesi/turn** (atau sesuai fase yang diminta user) untuk menghindari batas konteks (*agent limit*).
> 2. **Buat branch baru untuk setiap fase** sebelum mulai mengedit kode (contoh: `feat/fase-1-setup`, `feat/fase-2-overview`, dst.).
> 3. Setelah menyelesaikan satu fase, **perbarui status checkbox (`[ ]` → `[x]`)** di dokumen ini, jalankan pengujian (`python tests/test_pipeline.py`), lalu **commit dan push ke branch fase tersebut** (`git push -u origin <nama-branch>`).
> 4. **Dilarang AI slop, halusinasi, atau sumber tidak jelas:** Semua metrik, nama model, dan angka wajib diambil langsung dari `log/training_log.json`, `config/*.yaml`, atau `data/processed/*.csv`.

---

## Ringkasan Progres

| Fase | Fokus Pekerjaan | Branch | Status |
|---|---|---|---|
| **Fase 1** | Setup dependensi (`plotly`), helper loader `training_log.json`, & kerangka CSS/Navbar | `feat/fase-1-setup` | `[ ]` Belum mulai |
| **Fase 2** | Halaman **Overview** (KPI dinamis, ringkasan dataset, grafik tren Plotly) | `feat/fase-2-overview` | `[ ]` Belum mulai |
| **Fase 3** | Halaman **Eksplorasi Data** & **Metodologi** (filter tanggal, pola jam, 6 kategori AQI) | `feat/fase-3-eda-metodologi` | `[ ]` Belum mulai |
| **Fase 4** | Halaman **Evaluasi Model** (perbandingan `dengan_lag_aqi` vs `hanya_cuaca_waktu`, Confusion Matrix, Distribution Shift) | `feat/fase-4-evaluasi` | `[ ]` Belum mulai |
| **Fase 5** | Halaman **Simulasi Prediksi** (bar chart probabilitas semua kelas), audit UI `impeccable`, uji, & push | `feat/fase-5-prediksi-audit` | `[ ]` Belum mulai |

---

## Detail Tugas per Fase

### Fase 1: Dependensi, Data Loader, & Kerangka Layout
- [ ] Tambahkan `plotly>=5.20` ke `requirements.txt` dan install di `.venv`.
- [ ] Di `src/streamlit/aqi_padang_app.py`, tambahkan `@st.cache_data` loader untuk `log/training_log.json` (mengakses `experiments["dengan_lag_aqi"]`, `experiments["hanya_cuaca_waktu"]`, `dataset`, `split`).
- [ ] Perbarui *top navbar* menjadi 5 menu: `Overview`, `Eksplorasi Data`, `Evaluasi Model`, `Simulasi Prediksi`, `Metodologi`.
- [ ] Rapikan CSS *Modern Clean Academic* dan tambahkan `@media (max-width: 768px)` agar grid KPI responsif.
- [ ] Verifikasi `python tests/test_pipeline.py` tetap `11/11` lulus.
- [ ] Perbarui checkbox Fase 1 di `docs/IMPLEMENTATION_PLAN.md`, lalu commit & push ke branch `feat/fase-1-setup`.

### Fase 2: Halaman Overview
- [ ] Tampilkan KPI performa model terpilih dari `log/training_log.json` (Akurasi Test, delta vs Baseline Persistensi, Macro-F1, Balanced Accuracy).
- [ ] Tampilkan ringkasan dataset (`data_udara.csv` → `dataset_3h.csv` → `dataset_supervised.csv` beserta rentang tanggal WIB dan rasio split `70/15/15`).
- [ ] Buat grafik tren AQI interaktif menggunakan **Plotly** dengan garis batas horizontal kategori AQI (`50`, `100`, `150`).
- [ ] Verifikasi `python tests/test_pipeline.py` tetap `11/11` lulus, perbarui checkbox Fase 2, lalu commit & push ke branch `feat/fase-2-overview`.

### Fase 3: Halaman Eksplorasi Data & Metodologi
- [ ] Implementasikan halaman **Eksplorasi Data**: filter rentang tanggal, grafik distribusi kategori AQI (Plotly), grafik pola rata-rata AQI per jam WIB, dan tabel statistik deskriptif variabel cuaca.
- [ ] Implementasikan halaman **Metodologi**: ringkasan alur pipeline (`pipeline.py`, `train.py`, `predict.py`), alasan pengecualian `aqicn`, dan panduan lengkap **6 kategori AQI-US** secara responsif.
- [ ] Verifikasi `python tests/test_pipeline.py` tetap `11/11` lulus, perbarui checkbox Fase 3, lalu commit & push ke branch `feat/fase-3-eda-metodologi`.

### Fase 4: Halaman Evaluasi Model
- [ ] Implementasikan tabel & *grouped bar chart* (Plotly) perbandingan model dari `experiments["dengan_lag_aqi"]`, baseline persistensi, dan ringkasan `experiments["hanya_cuaca_waktu"]`.
- [ ] Implementasikan heatmap **Confusion Matrix** interaktif (Plotly) pada data uji kronologis (`89` titik).
- [ ] Tambahkan panel **Catatan Kritis (*Distribution Shift*)** yang menjelaskan secara akurat kondisi data uji November (`Baik` & `Sedang`) serta recall kelas `Sedang` berdasarkan angka di `training_log.json`.
- [ ] Verifikasi `python tests/test_pipeline.py` tetap `11/11` lulus, perbarui checkbox Fase 4, lalu commit & push ke branch `feat/fase-4-evaluasi`.

### Fase 5: Halaman Simulasi Prediksi, Audit UI, Uji Final, & Push
- [ ] Perbarui halaman **Simulasi Prediksi** agar menampilkan *horizontal bar chart* (Plotly) probabilitas seluruh kelas dari `out["probability"]`.
- [ ] Lakukan audit visual & UX copy sesuai prinsip `impeccable` (pastikan bebas teks pengisi/AI slop dan sumber data tertulis jelas: IQAir + disclaimer BMKG/KLHK).
- [ ] Jalankan `streamlit run src/streamlit/aqi_padang_app.py` (cek tanpa error) dan `python tests/test_pipeline.py` (`11/11` lulus).
- [ ] Commit & push ke branch `feat/fase-5-prediksi-audit` sesuai panduan di [GIT_WORKFLOW.md](./GIT_WORKFLOW.md).
