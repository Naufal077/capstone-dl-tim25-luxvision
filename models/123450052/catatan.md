# Catatan Model CNN — Tarisya Hidayatul Rahmi (123450052)

## 1. Tujuan dan Protokol Data
Memprediksi nilai iluminansi permukaan meja (`lux`, acuan sensor BH1750) dari citra RGB `224 × 224` menggunakan CNN 2D (`SpatialLuxCNN`).
- **Sumber data:** Data primer Sprint 1 apa adanya (`data/primer/sesi-20261116-112518/`, 72 kondisi, 576 bingkai valid setelah 1 detik awal dibuang).
- **Split beku (`src.protokol.data.muat()`):** Blok 2 sebagai data uji (`192` citra, tidak disentuh tanpa `--final`); pada Blok 1 & 3 diperoleh **`288` latih** dan **`96` validasi** (ulangan validasi `[2, 7, 10]`, irisan kondisi = `0`, irisan blok uji = `0`).
- **Sidik data (`data_hash`):** `82d4170d749cca628272977e45417aca`.

*(Catatan: Bukti uji pipeline awal pada data simulasi `data/dummy/` tetap tersimpan di `results/123450052/bukti-dummy/` dari Sprint 1 dan tidak dicampur dengan evaluasi data primer).*

## 2. Penyempurnaan Komponen dari Temuan Sprint 1
Pada Sprint 1, `LuxCNN` menghasilkan `Val MAE = 4,0641` lux dan `Val R² = 0,5147` (10 epoch, `MSELoss`, `lr = 1e-3` konstan, `AdaptiveAvgPool2d(1, 1)`), belum melampaui baseline. Evaluasi kegagalan Sprint 1 menunjukkan dua penyebab utama:
1. **`AdaptiveAvgPool2d((1, 1))` menghapus informasi posisi spasial:** Merata-ratakan seluruh peta fitur menjadi satu angka per kanal membuat CNN kehilangan informasi letak pantulan cahaya lampu meja vs cahaya jendela pada permukaan meja.
2. **Konvergensi dan sensitivitas loss:** 10 epoch dengan `MSELoss` dan `lr` tetap belum konvergen optimal serta sensitif terhadap fluktuasi bacaan sensor 1 Hz. Selain itu, ditemukan urutan impor `src.protokol.data` sebelum penyetelan `LUXVISION_FOLD` pada argumen `--fold` yang kini telah diperbaiki.

**Perubahan arsitektur & pelatihan pada Sprint 2 (`SpatialLuxCNN`):**
- **Backbone konvolusi efisien:** 3 blok konvolusi `3 × 3` (`16 → 32 → 64` kanal) dengan `stride = 2` pada blok pertama (`224 → 112 → 56 → 28`), `BatchNorm2d`, dan `ReLU`.
- **Preservasi grid spasial:** Mengganti pooling `1 × 1` menjadi **`AdaptiveAvgPool2d((4, 4))`**, diikuti `Dropout(0,2)` dan kepala regresi dua lapis (`1024 → 32 → 1`). Total parameter hanya **`56.529`** (`221,71 KB` bobot/buffer FP32; `228,84 KB` berkas `state_dict`).
- **Optimisasi & regularisasi:** `AdamW` (`lr = 2e-3`, `weight_decay = 1e-3`), penjadwal `CosineAnnealingLR`, fungsi loss `SmoothL1Loss(beta = 0,5)`, `batch_size = 16`, selama `35` epoch (~81–85 detik di CPU, lebih cepat dari 136,48 detik pada Sprint 1).

## 3. Pencarian Hyperparameter & Studi Ablation (Seed 1, Blok Uji 2, `n_val = 96`)

Seluruh eksperimen ablation dijalankan pada protokol split beku yang sama (`seed = 1`) tanpa menyentuh data uji (`--final` tidak dijalankan). Setiap tabel melaporkan **MAE dan R² bersama** sesuai ketentuan pembimbing.

### Ablation A (Utama): Kecerahan Rata-rata & Statistik RGB vs Piksel Penuh
Menguji apakah informasi iluminansi permukaan meja cukup diwakili kecerahan rata-rata global atau membutuhkan pola spasial piksel penuh (mencakup Pilihan Pembimbing #1 dan #4).

| Kode | Varian Masukan & Model | Jumlah Fitur | Val MAE (lux) | Val RMSE (lux) | Val R² | Val MAPE (%) |
|---|---|---:|---:|---:|---:|---:|
| `K0a` | Ridge atas kecerahan rata-rata global | 1 | 3,1937 | 4,5104 | 0,5350 | 2,0157 |
| `K0b` | Ridge atas rata-rata kanal RGB | 3 | 2,8916 | 4,0529 | 0,6245 | 1,8274 |
| `K0c` | Ridge atas 6 statistik RGB (`mean` + `std` RGB) | 6 | 2,2391 | 3,5745 | 0,7079 | 1,4325 |
| `K1-Ridge` | Ridge starter atas piksel penuh (`224×224×3`) | 150.528 | 0,9879 | 1,5684 | 0,9438 | 0,6340 |
| `K1-CNN` | `SpatialLuxCNN` atas piksel penuh (`224×224×3`) | Citra 2D | 1,1770 | 1,9877 | 0,9097 | 0,7563 |

**Kesimpulan satu kalimat:** Karena model piksel penuh (`K1-Ridge` MAE `0,9879` lux, `R² = 0,9438`; `K1-CNN` MAE `1,1770` lux, `R² = 0,9097`) jauh mengungguli kecerahan rata-rata 1 angka (`MAE 3,1937` lux, `R² = 0,5350`) maupun 6 statistik RGB (`MAE 2,2391` lux, `R² = 0,7079`), informasi utama penentu lux di meja bukan sekadar kecerahan rata-rata global melainkan distribusi spasial cahaya di permukaan meja.

### Ablation B (Utama): Ridge Starter vs CNN Akhir (Akurasi MAE & R², Ukuran KB, dan Latensi)
Membandingkan batas bawah non-DL (`M0`) dengan konfigurasi akhir CNN 3 seed (`M1`) dari sisi akurasi dan efisiensi purwarupa meja (Pilihan Pembimbing #2 dan #3).

| Kode | Model | Val MAE (lux) | Val R² | Ukuran Bobot FP32 (KB) | Latensi CPU (ms/citra) |
|---|---|---:|---:|---:|---:|
| `M0` | Ridge starter piksel penuh (`src.common.baseline_luxvision`) | 0,9879 | 0,9438 | 588,00 | ~0,47 |
| `M1` | `SpatialLuxCNN` konfigurasi akhir (rerata ± SD 3 seed) | 1,1209 ± 0,0854 | 0,9155 ± 0,0088 | 221,71 (`state_dict` 228,84) | ~3,46 |

**Kesimpulan satu kalimat:** Untuk kamera statis pada satu sesi meja, `M0` (Ridge piksel penuh) menjadi pilihan `B-min` yang paling efisien karena unggul tipis `0,133` lux pada MAE dengan `R²` lebih tinggi (`0,9438` vs `0,9155`) dan latensi sub-milidetik, sedangkan `M1` (`SpatialLuxCNN`) berukuran `2,6×` lebih kecil (`221,71 KB` vs `588,00 KB`) dengan latensi tetap waktu nyata (`~3,46 ms/citra`).

### Ablation C: Komponen Internal Arsitektur & Regularisasi `SpatialLuxCNN` (Seed 1)
Menguji kontribusi perubahan utama Sprint 2 (grid spasial `4 × 4` serta regularisasi `Dropout` dan `BatchNorm`).

| Varian CNN (35 Epoch, Seed 1) | Parameter | Val MAE (lux) | Val RMSE (lux) | Val R² | Val MAPE (%) | Durasi (detik) |
|---|---:|---:|---:|---:|---:|---:|
| **`SpatialLuxCNN` Penuh (`4×4` + BN + Dropout 0,2)** | **56.529** | **1,1770** | **1,9877** | **0,9097** | **0,7563** | **84,2** |
| Tanpa grid spasial (`GlobalAvgPool 1×1`) | 25.809 | 1,4265 | 2,3727 | 0,8713 | 0,9175 | 86,1 |
| Tanpa Dropout (`p = 0,0`) | 56.529 | 1,1991 | 1,9364 | 0,9143 | 0,7691 | 85,6 |
| Tanpa `BatchNorm2d` | 56.305 | 1,3175 | 2,2650 | 0,8827 | 0,8451 | 70,3 |

**Kesimpulan satu kalimat:** Pemakaian `AdaptiveAvgPool2d(4, 4)` bersama `BatchNorm2d` dan `Dropout(0,2)` menurunkan Val MAE dari `1,4265` lux (`1×1` pool) dan `1,3175` lux (tanpa BN) menjadi `1,1770` lux karena mempertahankan tata letak spasial pencahayaan meja sekaligus menjaga stabilitas gradien.

## 4. Hasil Konfigurasi Akhir pada 3 Seed (`BLOK_UJI = 2`, `n_val = 96`, `n_test = 0`)

Perintah resmi yang dijalankan:
`python models/123450052/run.py --seed 1`, `--seed 2`, dan `--seed 3` (tanpa `--final`).

| Seed | Val MAE (lux) | Val MAPE (%) | Val RMSE (lux) | Val R² | Durasi (detik) | `data_hash` |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 1,1770 | 0,7563 | 1,9877 | 0,9097 | ~84,2 | `82d4170d749cca628272977e45417aca` |
| 2 | 1,0227 | 0,6567 | 1,8044 | 0,9256 | ~84,6 | `82d4170d749cca628272977e45417aca` |
| 3 | 1,1631 | 0,7459 | 1,9722 | 0,9111 | ~81,2 | `82d4170d749cca628272977e45417aca` |
| **Rerata ± SD** | **1,1209 ± 0,0854** | **0,7196 ± 0,0547** | **1,9214 ± 0,1017** | **0,9155 ± 0,0088** | **~83,3 ± 1,9** | Sama dengan `MANIFEST.json` |

## 5. Batas Data Primer (Dilaporkan Jujur Sesuai DoD Sprint 2)
1. **Cakupan taraf lampu & rentang lux sempit:** Data sesi `sesi-20261116-112518` hanya memiliki 2 taraf *relay* lampu meja (`0` dan `255`, 72 kondisi total) dengan rentang lux sempit (`133,93–169,20` lux di data latih; `146,89–168,30` lux di validasi), sehingga transformasi log-lux tidak memberi perbedaan bermakna pada rentang sesempit ini.
2. **Anomali arah rata-rata lux terhadap taraf PWM di `CATATAN-SESI.md`:** Rata-rata bacaan BH1750 pada taraf `255` tercatat sedikit lebih rendah daripada `0` di ketiga blok (`150,77` vs `160,85` di Blok 1; `159,39` vs `167,03` di Blok 2; `162,58` vs `168,38` di Blok 3). Label sensor tidak dibalik atau dihapus sesuai aturan integritas data, tetapi hal ini membatasi klaim kausalitas kendali lampu dan generalisasi di luar konfigurasi rekaman sesi tersebut.
3. **Koordinat `CROP_BOX = (0, 500, 1280, 720)`:** Dipakai konsisten mengikuti protokol beku tim; selama posisi kamera dan meja tidak bergeser, model piksel penuh (Ridge maupun CNN) sangat akurat, namun berisiko sensitif terhadap pergeseran kamera atau benda baru di atas meja.