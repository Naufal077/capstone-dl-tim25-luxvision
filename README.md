# LUXVISION — Estimasi Iluminansi Permukaan Meja Kerja dari Citra Kamera (Tim 25)

Repositori proyek **Capstone Deep Learning** (Program Studi Sains Data, ITERA — Data Science Workbench).  
**LUXVISION** mengevaluasi sejauh mana citra kamera (*webcam*) pada **Ruang Cerdas Meja 5 Volt** dapat menaksir nilai iluminansi permukaan meja (**lux**, dengan sensor digital **BH1750** sebagai acuan) sebagai masukan kendali otomatis *relay* lampu meja 5 Volt.

- **Laporan Lengkap Tim (6 Bagian):** [`reports/tim.md`](reports/tim.md)
- **Protokol Evaluasi Beku:** [`src/protokol/PROTOKOL.md`](src/protokol/PROTOKOL.md)
- **Catatan Transparansi Pemakaian AI:** [`AI_LOG.md`](AI_LOG.md)

---

## 1. Pertanyaan yang Dijawab
> *Dapatkah satu bingkai citra permukaan meja dari kamera webcam menaksir tingkat iluminansi (lux BH1750) pada kondisi pencahayaan ruang yang belum pernah dilihat saat pelatihan, dan apakah model deep learning memberikan keuntungan nyata dibanding regresi linear (Ridge) atas piksel pada meja kerja statis?*

**Temuan singkat:** Citra permukaan meja terbukti membawa sinyal iluminansi yang kuat (menurunkan galat penebak rata-rata konstan `~5,69 lux` menjadi **`0,99–1,67 lux`** pada validasi). Namun, karena kamera statis dan *auto-exposure* menekan rentang variasi kecerahan ke pita sempit yang hampir linear (`133,93–169,20 lux`), **Ridge Regression piksel penuh (`MAE 0,9879 lux`, `R² = 0,9438`)** dan **`SpatialLuxCNN` ringan (`MAE 1,1209 ± 0,0854 lux`, `R² = 0,9155 ± 0,0088`, `221,71 KB`)** menjadi pilihan paling efisien dibandingkan arsitektur berat.

---

## 2. Data Meja & Protokol Evaluasi Beku
- **Sesi Data Primer:** `sesi-20261116-112518` (direkam 16 November 2026 di Meja Uji Ruang Cerdas 5 Volt; rencana `rencana/t25-lux-kamera.yaml`).
- **Matriks Kondisi:** **72 kondisi** = 3 blok cahaya ruang (*Blok 1: lampu ruang mati*, *Blok 2: jendela/tirai terbuka*, *Blok 3: lampu ruang menyala*) × 2 keadaan *relay* lampu meja (`0` dan `255`, dikoreksi ke keadaan fisik `lampu_fisik` berdasarkan arah median lux BH1750) × 12 ulangan.
- **Prapemrosesan & Label:** Detik pertama tiap kondisi dibuang (transisi alat/kamera), menyisakan **8 bingkai/kondisi = 576 bingkai valid** (dari 1.728 bingkai mentah `1280×720`). Area permukaan meja dipotong pada `CROP_BOX = (0, 500, 1280, 720)` lalu diubah ke **`224×224` RGB**. Target `y` adalah nilai **lux BH1750** (`lingkungan.csv`, 1 Hz) yang diinterpolasi linear ke stempel waktu setiap bingkai.
- **Pemisahan Anti-Kebocoran (`SEED_SPLIT = 2026`):**
  - **Uji (`192` bingkai):** Seluruh **Blok 2** (*jendela/tirai terbuka*) — tidak disentuh selama pelatihan maupun *ablation* Sprint 2.
  - **Validasi (`96` bingkai):** Ulangan `[2, 7, 10]` pada Blok 1 & 3 (irisan kondisi dengan data latih = `0`).
  - **Latih (`288` bingkai):** 9 ulangan lainnya pada Blok 1 & 3. Normalisasi per kanal dihitung **hanya dari data latih**.
- **Sidik Data (`data_hash`):** `82d4170d749cca628272977e45417aca` (konsisten di seluruh anggota tim pada `data/MANIFEST.json`).

---

## 3. Komparasi Jalur Model (3 Seed — Protokol Beku Blok Uji 2, `n_val = 96`)

Seluruh model dilatih pada `288` bingkai latih dan dievaluasi pada `96` bingkai validasi yang sama (`seed 1, 2, 3`, tanpa menyentuh data uji `--final`):

| Jalur | Keluarga Model | PIC (NIM) | Val MAE (lux) [3 Seed] | Val RMSE (lux) [3 Seed] | Val $R^2$ [3 Seed] | Val MAPE (%) | Ukuran Model (KB) | Latensi CPU (ms/citra) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | Ridge Regression Piksel Penuh (`K1`) | Tim (`src.common.baseline_luxvision`) | **`0,9879 ± 0,0000`** | **`1,5684 ± 0,0000`** | **`0,9438 ± 0,0000`** | `0,6340` | `588,00` *(FP32)* | `~0,47` |
| `baseline-k0` | Ridge Kecerahan Rata-rata (1 Fitur) | Ablation Tim (`K0`) | `3,1937` *(1 seed)* | `4,5104` | `0,5350` | `2,0157` | `< 1,00` | `< 0,05` |
| **`cnn`** | **`SpatialLuxCNN` 2D (Grid Spasial 4×4)** | **Tarisya H. R. (`123450052`)** | **`1,1209 ± 0,0854`** | `1,9214 ± 0,1017` | `0,9155 ± 0,0088` | `0,7196 ± 0,0547` | **`221,71`** *(FP32)* | `~3,46` |
| `tl` | ResNet18 Pretrained ImageNet (2-Tahap) | M. Naufal R. (`123450113`) | `1,1670 ± 0,0617` | `1,7825 ± 0,0641` | `0,9273 ± 0,0052` | `0,7392 ± 0,0374` | `~44.700` *(FP32)* | `~18,5` |
| `ae` | Autoencoder Konvolusional → Regresi | Afifah Fauziah (`123450002`) | `1,67 ± 0,15` *(Final)* | `2,35 ± 0,21` | `0,8735` | `1,0645` | `1.642,65` *(ONNX)* | `2,496` *(ORT)* |

*(Catatan: Jalur `rnn` dan `trf` tidak dijalankan sesuai persetujuan komposisi 3 anggota Tim 25).*

---

## 4. Purwarupa B-min (Inferensi Satu Bingkai → Estimasi Lux)

### Pemilihan Jalur & Alasan Teknis
- **Rekomendasi Produksi B-min:** Berdasarkan keseimbangan akurasi (`MAE` & `R²`), ukuran bobot, dan latensi CPU pada meja statis, **Ridge Piksel Penuh (`0,9879 lux`, `588,00 KB`, `~0,47 ms`)** serta **`SpatialLuxCNN` (`1,1209 lux`, `221,71 KB`, `~3,46 ms`)** menjadi kandidat paling hemat sumber daya.
- **Verifikasi Ekspor & Runtime ONNX (`inferensi.py`):** Tim juga menyediakan berkas ekspor ONNX teruji di `results/123450002/ae_luxvision.onnx` (ukuran **`1.642,65 KB`**, latensi CPU ONNX Runtime **`2,496 ms/bingkai`**) untuk mendemonstrasikan alur inferensi lintas-platform dari satu citra meja ke estimasi lux secara waktu nyata.

### Contoh Inferensi Validasi (`inferensi.py`)
```bash
python inferensi.py --onnx results/123450002/ae_luxvision.onnx --n-samples 5
```

| No | Berkas Citra (Validasi) | Label BH1750 (lux) | Prediksi ONNX (lux) | Selisih Absolut (lux) | Latensi CPU (ms) |
|---:|---|---:|---:|---:|---:|
| 1 | `f000605.jpg` | 156,70 | 173,11 | 16,41 | 2,167 |
| 2 | `f000756.jpg` | 161,70 | 172,98 | 11,28 | 2,169 |
| 3 | `f000907.jpg` | 166,70 | 173,41 | 6,71 | 2,700 |
| 4 | `f001058.jpg` | 169,20 | 170,59 | 1,39 | 2,942 |
| 5 | `f001209.jpg` | 161,70 | 174,53 | 12,83 | 2,503 |

---

## 5. Batas Berlaku Data
1. **Rentang Iluminansi Sempit (`133,93 – 169,20 lux`):** Ketiga blok cahaya ruang direkam pada siang hari dengan selisih lux antar-blok yang berdekatan, ditambah fitur *auto-exposure* kamera yang menyamakan kecerahan rata-rata gambar.
2. **Evaluasi Mengukur Interpolasi, Bukan Ekstrapolasi:** Rentang lux Blok Uji 2 (`158,30 – 168,30 lux`) berada sepenuhnya di dalam rentang data latih Blok 1 & 3 (`133,93 – 169,20 lux`). Model hanya dikalibrasi sebagai estimator interpolasi di meja kerja yang sama, bukan pengganti *lux meter* umum di ruang gelap atau cahaya ekstrem.
3. **Koreksi Perintah *Relay* Aktif-Rendah:** Perintah `lampu = 255` pada sesi ini memadamkan bohlam fisik sementara `0` menyalakannya (`+5,79` s.d. `+10,08 lux`). Target regresi tetap murni memakai pembacaan sensor BH1750.

---

## 6. Anggota Tim 25 (LUXVISION)

| Anggota | NIM | Jalur Model | Peran Tim & Laporan |
| :--- | :--- | :--- | :--- |
| **Afifah Fauziah** | `123450002` | `ae` (Autoencoder → Regresi) | Koordinator Tim, QA/Reviewer PR, Ekspor ONNX (`inferensi.py`), Ringkasan & Analisis |
| **Tarisya Hidayatul Rahmi** | `123450052` | `cnn` (`SpatialLuxCNN` 2D) | Penjaga Data & Evaluasi (`data.py`, `PROTOKOL.md`, `pytest`), Protokol & Rekomendasi |
| **Muhammad Naufal Ramadhan** | `123450113` | `tl` (Transfer Learning ResNet18) | Integrator Sistem (`run_all.py`), Baseline Non-DL, Hasil & Pembagian Kerja |

---

## Cara menjalankan ulang

Salin dan jalankan perintah berikut dari klon bersih repositori:

```bash
cd capstone-dl-tim25-luxvision
python -m venv .venv && source .venv/bin/activate
# Pada Windows PowerShell gunakan:
# python -m venv .venv; .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt

# Data (satu kali): ekstrak arsip sesi-20261116-112518 dari kartu Data meja
# ke data/primer/sesi-20261116-112518/ sesuai data/MANIFEST.json
mkdir -p data/primer/sesi-20261116-112518

# Pemeriksaan mutu data & pengujian unit pemotong/pemisah
python -m src.protokol.mutu          # menulis reports/mutu-data.md
python -m pytest -q

# Reproduksi DoD A (3 seed pada protokol beku Blok Uji 2, tanpa menyentuh test set)
python run_all.py --seeds 1 2 3

# Analisis galat per keadaan cahaya & uji inferensi purwarupa ONNX
python -m src.protokol.analisis      # menulis reports/kesalahan.md
python inferensi.py --onnx results/123450002/ae_luxvision.onnx --n-samples 5
```
