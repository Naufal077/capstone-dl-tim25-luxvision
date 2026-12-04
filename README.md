# LUXVISION — Estimasi Pencahayaan Permukaan Meja Kerja Berbasis Kamera (Tim 25)

Repositori proyek **Capstone Deep Learning** (Program Studi Sains Data, ITERA — Data Science Workbench).  
**LUXVISION** adalah sistem *computer vision* berbasis *deep learning* untuk mengestimasi tingkat iluminansi (*lux*) permukaan meja kerja secara waktu nyata (*real-time*) menggunakan kamera (*webcam*), sebagai masukan kendali otomatis lampu meja 5 Volt pada **Ruang Cerdas Meja 5 Volt**.

## Ringkasan Kasus & Protokol Data Primer
- **Matriks Akuisisi:** 72 kondisi (`rencana/t25-lux-kamera.yaml`) yang mencakup 3 blok pencahayaan ruangan (lampu utama nyala, lampu utama mati, jendela/tirai terbuka) × 2 kondisi lampu meja (`0` dan `255`) × 12 pengulangan.
- **Label Acuan:** Sensor digital intensitas cahaya **BH1750** terkalibrasi dan telemetri mikrokontroler **ESP32**.
- **Aturan Anti-Kebocoran (*Anti-Leakage*):** Pemotongan (*cropping*) area permukaan meja menjadi ukuran standar **224×224 piksel**, pembuangan 1 detik awal masa transisi kondisi, serta pemisahan data berbasis **blok pencahayaan ruangan** menggunakan split beku `src.common.split` (`seed 2026`).
- **Metrik Utama:** Tugas **regresi** dievaluasi dengan **RMSE (lux)**, **MAE (lux)**, dan **$R^2$**, dilengkapi catatan ukuran berkas ONNX (KB) dan latensi inferensi (ms/citra).

## Anggota Tim & Jalur Model
Sesuai persetujuan penyesuaian komposisi 3 anggota Tim 25 (jalur `rnn` dan `trf` tidak dijalankan):

| Anggota | NIM | Jalur Model | Peran Utama |
| :--- | :--- | :--- | :--- |
| **Afifah Fauziah** | `123450002` | `ae` (Autoencoder → Regresi) | Koordinator Tim & QA / Reviewer PR |
| **Tarisya Hidayatul Rahmi** | `123450052` | `cnn` (CNN 2D, Modul 05) | Penjaga Data & Evaluasi (`data.py`, `MANIFEST.json`, `PROTOKOL.md`) |
| **Muhammad Naufal Ramadhan** | `123450113` | `tl` (Transfer Learning, Modul 06) | Integrator Sistem (`run_all.py`) & Purwarupa Meja 5 Volt |

## Struktur Repositori
```text
src/common/                 modul evaluasi, split beku (seed 2026), manifest (data_hash), dan baseline
src/protokol/               pemuat data primer (data.py) dan protokol beku tim (PROTOKOL.md)
data/                       dataset primer kasus tim & berkas MANIFEST.json
models/<nim>/               kode arsitektur model dan skrip pelatihan run.py tiap anggota
results/<nim>/              keluaran prediksi (pred_val.npy, pred_test.npy) dan metrik (metrics.json)
reports/individu/<nim>.md   laporan perorangan masing-masing anggota (≤ 1200 kata)
reports/tim.md              laporan gabungan Tim 25 (6 bagian wajib)
AI_LOG.md                   catatan penggunaan AI secara transparan
run_all.py                  skrip reproduksi seluruh model dan penyusunan tabel komparasi tim
