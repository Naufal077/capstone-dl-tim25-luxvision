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

## Purwarupa B-min (Inferensi Satu Bingkai → Estimasi Lux)

### Pemilihan Jalur & Alasan Teknis
- **Jalur Terpilih B-min:** Model ringan (`baseline` Ridge atau `cnn` ringan bila mengungguli *baseline* pada evaluasi 3 *seed*), dibandingkan dengan jalur eksperimen Autoencoder (`results/123450002/ae_luxvision.onnx`, ukuran **`1.642,65 KB`**, latensi CPU **`2,496 ms/bingkai`**).
- **Alasan Pemilihan:** Pada rentang data latih permukaan meja yang sempit (**134–169 lux**), selisih galat antar-model relatif kecil sehingga model ringan dengan latensi rendah dan jejak memori kecil lebih efisien serta jujur secara operasional untuk perangkat *edge* dibandingkan arsitektur berat (AE/TL).
- **Batas Rentang Data:** Purwarupa hanya dikalibrasi sebagai estimator interpolasi pada rentang **134–169 lux** (terpengaruh *auto-exposure* kamera yang menyamakan kecerahan global) dan tidak diklaim sebagai pengganti lux meter terkalibrasi di luar rentang tersebut.

### Contoh Hasil Inferensi Data Validasi (`inferensi.py`)
Pengujian inferensi satu bingkai pada CPU menggunakan perintah:
```bash
python inferensi.py --onnx results/123450002/ae_luxvision.onnx --n-samples 5