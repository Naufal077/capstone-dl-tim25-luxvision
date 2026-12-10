# Catatan Model 123450113 — Transfer Learning

## 1. Arsitektur Model

- Arsitektur: ResNet18 pretrained ImageNet.
- Jenis tugas: Regresi nilai lux berdasarkan citra.
- Ukuran input: 224 × 224 piksel.
- Output: 1 nilai prediksi lux.
- Normalisasi citra: ImageNet normalization.
- Pretrained weights: ImageNet.

## 2. Alasan Optimizer

Menggunakan optimizer Adam karena memiliki mekanisme adaptive learning rate yang menyesuaikan pembaruan parameter berdasarkan estimasi momen gradien. Optimizer ini digunakan pada dua tahap pelatihan dengan pengaturan learning rate yang berbeda. Weight decay sebesar 1e-4 diterapkan untuk membantu mengendalikan kompleksitas model.

## 3. Regularisasi

- Menggunakan pretrained weights ImageNet sebagai titik awal pembelajaran.
- Target lux distandardisasi berdasarkan data training.
- Menggunakan SmoothL1Loss.
- Backbone dibekukan pada tahap awal pelatihan.
- Pada tahap fine-tuning, hanya layer4 dan regression head yang dilatih.
- Menggunakan weight decay sebesar 1e-4.

## 4. Konfigurasi Pelatihan

| Parameter | Nilai |
|---|---|
| Optimizer | Adam |
| Batch size | 16 |
| Loss function | SmoothL1Loss |
| Epoch tahap 1 | 3 |
| Epoch tahap 2 | 7 |
| Learning rate tahap 1 | 1e-3 |
| Learning rate layer4 | 1e-4 |
| Learning rate FC tahap 2 | 1e-4 |
| Weight decay | 1e-4 |
| Seed eksperimen | 1 |
| Evaluasi | Fold 1 |

Catatan: Konfigurasi pada tabel ini merupakan konfigurasi awal Sprint 1. Pada Sprint 2, konfigurasi K2 dievaluasi pada blok uji 2 menggunakan seed 1, 2, dan 3.

## 5. Pencarian Hyperparameter

Pencarian hyperparameter secara menyeluruh belum dilakukan. Pada Sprint 2, penyempurnaan difokuskan pada evaluasi variasi representasi fitur dan perbandingan keluarga model melalui eksperimen ablation. Konfigurasi Transfer Learning ResNet18 yang digunakan tetap mempertahankan pengaturan pelatihan sebelumnya dan dievaluasi menggunakan tiga seed independen.

## 6. Ablation (>= 2)

Eksperimen Sprint 2 telah dimulai. Perbandingan representasi fitur dilakukan antara Ridge dengan satu fitur mean brightness (K0) dan Ridge dengan fitur seluruh piksel (K1). Perbandingan keluarga model juga dilakukan antara Ridge full pixels (K1) dan Transfer Learning ResNet18 (K2). Hasil lengkap disajikan pada Bagian 10.

## 7. Hasil Awal — Fold 1, Seed 1

| Metrik | Hasil |
|---|---:|
| MAE | 7.041013 lux |
| MAPE | 4.733936% |
| RMSE | 9.414479 |
| R² | -0.292789 |
| Durasi | 25.84 detik |

- Data training: 384 citra.
- Data validasi: 192 citra.
- Data hash: `82d4170d749cca628272977e45417aca`.

## 8. Perbandingan dengan Baseline

| Metrik | Baseline | Transfer Learning |
|---|---:|---:|
| MAE | 3.218964 lux | 7.041013 lux |
| MAPE | 2.131700% | 4.733936% |

Pada Fold 1, baseline brightness dengan Linear Regression menghasilkan MAE dan MAPE yang lebih rendah dibandingkan model Transfer Learning. Dengan demikian, baseline masih memberikan hasil lebih baik pada eksperimen awal ini.

## 9. Hasil 3 Seed Konfigurasi Transfer Learning

Eksperimen Transfer Learning ResNet18 telah dijalankan menggunakan seed 1, 2, dan 3 pada blok uji 2 setelah perbaikan proses normalisasi citra. Seluruh eksperimen menggunakan pembagian data yang sama, yaitu 288 citra latih dan 96 citra validasi. Evaluasi hanya menggunakan data validasi; data test tidak dievaluasi.

| Metrik | Seed 1 | Seed 2 | Seed 3 | Rata-rata | Standar Deviasi |
|---|---:|---:|---:|---:|---:|
| MAE (lux) | 1.095983 | 1.197049 | 1.207916 | 1.166983 | 0.061727 |
| RMSE | 1.716421 | 1.844361 | 1.786714 | 1.782499 | 0.064074 |
| R² | 0.932659 | 0.922246 | 0.927031 | 0.927312 | 0.005212 |
| MAPE (%) | 0.696046 | 0.759806 | 0.761746 | 0.739199 | 0.037384 |
| Durasi (detik) | 21.23 | 21.35 | 23.40 | 21.99 | 1.22 |

Standar deviasi yang digunakan merupakan standar deviasi sampel. Hasil menunjukkan bahwa performa Transfer Learning relatif konsisten pada ketiga seed, dengan rata-rata MAE sebesar 1.166983 lux dan R² sebesar 0.927312.

Data hash seluruh eksperimen: `82d4170d749cca628272977e45417aca`.

## 10. Hasil Eksperimen Sprint 2 — Blok Uji 2

### 10.1 Perbandingan Representasi Fitur dan Keluarga Model

Seluruh eksperimen menggunakan data primer dan pembagian data resmi tim dengan blok uji 2. Jumlah data latih sebanyak 288 citra dan data validasi sebanyak 96 citra. Evaluasi hanya dilakukan pada data validasi; data test tidak digunakan (n_test = 0).

| Eksperimen | Konfigurasi | MAE (lux) | RMSE | R² |
|---|---|---:|---:|---:|
| K0 | Ridge — mean brightness | 3.195643 | 4.511275 | 0.534812 |
| K1 | Ridge — full pixels | 0.987899 | 1.568438 | 0.943770 |
| K2 | Transfer Learning — ResNet18 | 1.095983 | 1.716421 | 0.932659 |

Catatan: K0 dan K1 merupakan eksperimen ablation dengan satu seed. Nilai K2 pada tabel merupakan hasil seed 1, sedangkan perbandingan konfigurasi akhir K2 menggunakan rata-rata tiga seed sebagaimana disajikan pada Bagian 9.

### 10.2 Interpretasi

Perbandingan K0 dan K1 menunjukkan bahwa penggunaan seluruh piksel citra menghasilkan performa validasi yang lebih baik daripada penggunaan satu fitur rata-rata kecerahan. Nilai MAE turun dari 3.195643 menjadi 0.987899, sedangkan R² meningkat dari 0.534812 menjadi 0.943770.

Pada perbandingan K1 dan K2, Ridge full pixels menghasilkan MAE sebesar 0.987899, sedangkan Transfer Learning ResNet18 menghasilkan rata-rata MAE sebesar 1.166983 berdasarkan tiga seed. Nilai RMSE rata-rata TL sebesar 1.782499 dan R² rata-rata sebesar 0.927312. Dengan demikian, Ridge full pixels masih menunjukkan performa validasi yang lebih baik berdasarkan MAE, RMSE, dan R² pada eksperimen ini. Penetapan model terbaik tim tetap perlu mempertimbangkan hasil eksperimen anggota lain serta efisiensi model.

### 10.3 Detail Eksperimen

| Eksperimen | Seed | Blok uji | Perangkat | File metrik |
|---|---:|---:|---|---|
| K0 | 1 | 2 | CPU laptop | `results/123450113/ablation_k0_metrics.json` |
| K1 | 1 | 2 | CPU laptop | `results/123450113/ablation_k1_metrics.json` |
| K2 | 1 | 2 | NVIDIA GeForce RTX 2050 | `results/123450113/ablation_tl_seed1_metrics.json` |
| K2 | 2 | 2 | NVIDIA GeForce RTX 2050 | `results/123450113/ablation_tl_seed2_metrics.json` |
| K2 | 3 | 2 | NVIDIA GeForce RTX 2050 | `results/123450113/ablation_tl_seed3_metrics.json` |

Data hash yang tercatat pada ketiga eksperimen TL: `82d4170d749cca628272977e45417aca`.

### 10.4 Status Konfigurasi Akhir

Konfigurasi K2 Transfer Learning ResNet18 ditetapkan sebagai kandidat konfigurasi akhir untuk jalur Transfer Learning setelah melalui pengujian menggunakan tiga seed independen (seed 1, 2, dan 3). Penetapan model terbaik secara keseluruhan tetap menunggu perbandingan dengan hasil eksperimen anggota tim lainnya. Evaluasi data test tidak dilakukan pada Sprint 2.

### 10.5 Penetapan Konfigurasi Akhir — K2 Transfer Learning ResNet18

Konfigurasi K2 menggunakan arsitektur Transfer Learning ResNet18 dan ditetapkan sebagai kandidat konfigurasi akhir untuk jalur Transfer Learning. Konfigurasi ini telah dievaluasi menggunakan tiga seed independen, yaitu seed 1, 2, dan 3, dengan pembagian data dan protokol evaluasi yang sama.

Berdasarkan hasil pengujian, K2 memperoleh rata-rata MAE sebesar 1.166983 lux, RMSE sebesar 1.782499, dan R² sebesar 0.927312. Hasil tersebut menunjukkan bahwa performa model relatif konsisten pada ketiga seed.

Hasil K1 (Ridge Full Pixels) tetap dipertahankan sebagai pembanding dan menghasilkan metrik validasi yang lebih baik pada eksperimen ini. Dengan demikian, penetapan K2 sebagai konfigurasi akhir berlaku untuk jalur Transfer Learning, bukan sebagai klaim bahwa K2 merupakan model terbaik secara keseluruhan di tingkat tim.

File hasil evaluasi:
- `results/123450113/ablation_tl_seed1_metrics.json`
- `results/123450113/ablation_tl_seed2_metrics.json`
- `results/123450113/ablation_tl_seed3_metrics.json`

Data hash: `82d4170d749cca628272977e45417aca`.

Evaluasi hanya menggunakan data validasi dan tidak melibatkan data test (`n_test = 0`).
## 11. Pembanding Non-Deep Learning — Task #22

### 11.1 Tujuan Pembanding

Model non-Deep Learning digunakan sebagai pembanding untuk mengukur performa jalur model Deep Learning pada data validasi yang sama. Pada eksperimen ini, Ridge Regression digunakan sebagai model pembanding karena dapat mengolah representasi fitur citra tanpa menggunakan arsitektur Deep Learning.

Pembanding non-DL juga digunakan sebagai acuan batas bawah (*baseline*) dalam tabel komparasi performa model tim.

### 11.2 Ablation Representasi Fitur Non-DL

Ablation dilakukan dengan membandingkan dua representasi fitur menggunakan Ridge Regression:

| Eksperimen | Representasi Fitur | MAE (lux) | RMSE | R² |
|---|---|---:|---:|---:|
| K0 | Mean brightness (satu fitur) | 3.195643 | 4.511275 | 0.534812 |
| K1 | Full pixels (seluruh piksel citra) | 0.987899 | 1.568438 | 0.943770 |

Hasil menunjukkan bahwa representasi seluruh piksel citra (K1) memberikan performa validasi lebih baik dibandingkan satu fitur mean brightness (K0). MAE turun dari 3.195643 menjadi 0.987899 lux dan nilai R² meningkat dari 0.534812 menjadi 0.943770.

Dengan demikian, representasi full pixels dipilih sebagai konfigurasi pembanding non-DL utama.

### 11.3 Hasil Evaluasi Baseline Non-DL

Konfigurasi Ridge Regression full pixels dievaluasi menggunakan tiga label seed pada pembagian data validasi yang sama.

| Metrik | Seed 1 | Seed 2 | Seed 3 |
|---|---:|---:|---:|
| MAE (lux) | 0.987899 | 0.987899 | 0.987899 |
| RMSE | 1.568438 | 1.568438 | 1.568438 |
| R² | 0.943770 | 0.943770 | 0.943770 |

Proses fitting Ridge Regression dijalankan secara terpisah sebanyak tiga kali untuk seed 1, 2, dan 3. Setiap eksekusi menghasilkan prediksi validasi yang identik dengan hasil K1 sebelumnya. Nilai metrik yang sama merupakan karakteristik Ridge Regression yang deterministik pada data, fitur, dan parameter yang sama; bukan akibat penggunaan ulang satu file prediksi.

Seluruh evaluasi menggunakan 288 sampel latih dan 96 sampel validasi, dengan blok uji 2. Data test tidak dievaluasi (n_test = 0).

Data hash seluruh evaluasi: `82d4170d749cca628272977e45417aca`.

File metrik:
- `results/baseline/metrics_seed1.json`
- `results/baseline/metrics_seed2.json`
- `results/baseline/metrics_seed3.json`

### 11.4 Kesimpulan

Ridge Regression full pixels menghasilkan MAE sebesar 0.987899 lux, RMSE sebesar 1.568438, dan R² sebesar 0.943770. Hasil ini menjadi pembanding non-Deep Learning untuk mengevaluasi performa jalur model Deep Learning pada data validasi yang sama.

Hasil ablation menunjukkan bahwa penggunaan seluruh piksel citra memberikan performa lebih baik dibandingkan fitur mean brightness. Oleh karena itu, K1 digunakan sebagai baseline utama dalam komparasi model. Penentuan model terbaik tetap mempertimbangkan hasil seluruh jalur model anggota tim.
