# Panduan Commit & Push ke GitHub — AQI Padang Classification

Dokumen ini menjadi acuan standar bagi **AI agent** maupun **developer** saat memeriksa perubahan, membuat commit, dan melakukan push ke repositori GitHub proyek **aqi-padang-classification**.

---

## 1. Informasi Repositori

- **Root Repo Git:** `aqi-padang-classification/`
  > [!IMPORTANT]
  > Selalu jalankan seluruh perintah `git` dari dalam direktori `aqi-padang-classification/`, **bukan** dari direktori induk (`Proyek_AQI`).
- **Remote Utama (`origin`):** `https://github.com/gadizafauzi/aqi-padang-classification.git`
- **Branch Utama:** `main`
- **Autentikasi:** HTTPS dengan Git Credential Helper (`manager`). Jangan pernah menyimpan token, password, atau kredensial apa pun di dalam file repositori maupun perintah CLI.

---

## 2. Aturan Keamanan & Batasan untuk Agent

1. **Jangan commit file rahasia atau artefak lokal yang diabaikan.**
   Pastikan file berikut tidak pernah di-stage atau di-commit (sebagian sudah tercantum di `.gitignore`):
   - `.streamlit/secrets.toml`, file `.env`, atau kredensial/API key apa pun
   - `.venv/`, `venv/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`
   - `materi/` atau file besar/pribadi yang tidak terkait dengan kode sumber proyek
2. **Jangan gunakan perintah destruktif tanpa izin eksplisit user:**
   - Dilarang menjalankan `git push --force`, `git push -f`, `git reset --hard`, atau `git clean -fd` pada branch `main` tanpa konfirmasi langsung dari user.
3. **Verifikasi perubahan artefak model & log:**
   - Jika `models/model.joblib`, `models/model_weather_only.joblib`, atau `log/training_log.json` ikut berubah, pastikan perubahan tersebut memang berasal dari proses `python -m src.train` yang disengaja dan valid, bukan eksperimen sementara.
4. **Wajib lolos pengujian sebelum commit/push:**
   - Setiap perubahan pada `src/`, `config/`, atau `tests/` harus diverifikasi terlebih dahulu dengan `python tests/test_pipeline.py` (atau `pytest`).

---

## 3. Alur Kerja Standar (Step-by-Step)

### Langkah 1: Masuk ke Root Repo & Cek Status
```bash
cd aqi-padang-classification
git status -sb
```
Periksa branch aktif (`main`) dan daftar file yang dimodifikasi (`M`) atau belum terlacak (`??`).

### Langkah 2: Sinkronisasi dengan Remote
Sebelum membuat commit baru atau push, pastikan posisi lokal tidak tertinggal dari `origin/main`:
```bash
git fetch origin
git status -sb
```
Jika branch lokal tertinggal (`behind`), lakukan pull dengan rebase:
```bash
git pull --rebase origin main
```

### Langkah 3: Tinjau Perubahan & Jalankan Pengujian
```bash
git diff --stat
# Jika ada perubahan kode/konfigurasi, jalankan test:
python tests/test_pipeline.py
```

### Langkah 4: Staging Selektif
Pilih file yang relevan secara eksplisit (hindari `git add .` secara langsung jika masih ada file eksperimen atau untracked yang belum diperiksa):
```bash
git add <path/ke/file1> <path/ke/file2>
```
Periksa ulang daftar yang akan di-commit:
```bash
git diff --cached --stat
```

### Langkah 5: Buat Commit
Gunakan pesan commit yang jelas, ringkas, dan deskriptif:
```bash
git commit -m "<pesan commit>"
```

### Langkah 6: Push ke GitHub
Untuk pekerjaan bertahap per fase sesuai [IMPLEMENTATION_PLAN.md](./IMPLEMENTATION_PLAN.md), **selalu buat branch baru di awal fase** (mis. `feat/fase-1-setup`) dan push ke branch tersebut:
```bash
git checkout -b <nama-branch>
git push -u origin <nama-branch>
```
Jika memang diminta langsung ke branch utama:
```bash
git push origin main
```

---

## 4. Konvensi Pesan Commit

Gunakan kalimat imperatif singkat (maksimal ~72 karakter pada baris judul) dalam Bahasa Indonesia atau format *Conventional Commits* yang konsisten:

- **Format bebas terstruktur (sesuai riwayat repo):**
  - `Tambahkan panduan workflow Git dan commit di docs`
  - `Perbaiki validasi input pada src/predict.py`
  - `Update model SVM dan hasil training_log.json`
- **Atau format Conventional Commits:**
  - `docs: tambah panduan commit dan push ke GitHub`
  - `feat: tambah fitur deteksi anomali pada pipeline`
  - `fix: perbaiki penanganan NaN pada validate_input`
  - `test: tambah unit test untuk prediksi tanpa lag`
  - `chore: perbarui requirements.txt`

Jika perubahan kompleks, tambahkan baris kosong setelah judul lalu jelaskan ringkas *mengapa* perubahan dilakukan pada body commit.

---

## 5. Penanganan Masalah Umum

| Masalah | Penyebab Umum | Solusi |
|---|---|---|
| `git status` menampilkan folder di luar proyek | Perintah dijalankan di folder induk (`Proyek_AQI`) atau direktori user | Masuk ke `aqi-padang-classification/` terlebih dahulu sebelum menjalankan `git`. |
| Push ditolak (`non-fast-forward` / `fetch first`) | Ada commit baru di `origin/main` | Jalankan `git pull --rebase origin main`, selesaikan konflik bila ada, jalankan ulang test, lalu `git push origin main`. |
| Autentikasi GitHub gagal / ditolak | Sesi Git Credential Manager kedaluwarsa atau belum login | Jangan simpan token di repo; minta user melakukan autentikasi ulang melalui Git Credential Manager / browser. |
| File `.venv` atau cache muncul di `git status` | Terlewat dari `.gitignore` atau pernah ter-track sebelumnya | Pastikan polanya ada di `.gitignore` dan jangan di-stage (`git restore --staged <file>` jika terlanjur). |
