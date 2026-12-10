# Hasil Komparasi LUXVISION

Dibuat otomatis oleh `run_all.py`.

| Blok Uji | Seed | NIM/Model | MAE | MAPE | RMSE | R² | Durasi (detik) | Perangkat |
|---:|---:|---|---:|---:|---:|---:|---:|---|
| 2 | 1 | ae | 2.966770 | 1.858400 | 3.608667 | 0.702338 | 174.2 | cpu laptop |
| 2 | 2 | ae | 1.996187 | 1.237800 | 2.459410 | 0.861741 | 179.6 | cpu laptop |
| 2 | 3 | ae | 6.763824 | 4.130400 | 7.632735 | -0.331652 | 207.8 | cpu laptop |

## Ringkasan MAE

| Model | Jumlah eksperimen | Rata-rata MAE | SD MAE |
|---|---:|---:|---:|
| ae | 9 | 4.051652 | 2.665967 |
| baseline_luxvision | 9 | 3.207796 | 3.616676 |
| cnn | 9 | 5.412870 | 3.329158 |
| tl | 9 | 3.228596 | 3.001814 |

## Baseline Non-Deep Learning — Ridge Regression

Baseline non-DL menggunakan Ridge Regression dengan representasi fitur full pixels (K1). Evaluasi menggunakan data validasi pada blok uji 2 dengan 288 sampel latih dan 96 sampel validasi.

| Model | Seed | MAE (lux) | RMSE | R² | Data Test |
|---|---:|---:|---:|---:|---|
| Ridge Regression K1 (Full Pixels) | 1 | 0.987899 | 1.568438 | 0.943770 | Tidak dievaluasi |
| Ridge Regression K1 (Full Pixels) | 2 | 0.987899 | 1.568438 | 0.943770 | Tidak dievaluasi |
| Ridge Regression K1 (Full Pixels) | 3 | 0.987899 | 1.568438 | 0.943770 | Tidak dievaluasi |

Ketiga hasil memiliki nilai identik karena menggunakan konfigurasi Ridge Regression dan prediksi validasi yang sama. Seed dicatat sebagai identitas evaluasi, bukan tiga pelatihan independen. Data hash: `82d4170d749cca628272977e45417aca`.

Ridge Regression K1 menjadi pembanding non-Deep Learning tambahan. Hasil ini tidak menggantikan `baseline_luxvision` yang sudah tercatat pada tabel eksperimen utama.
