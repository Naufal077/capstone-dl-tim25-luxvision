# Hasil Komparasi LUXVISION

Dibuat otomatis oleh `run_all.py`.

| Fold | Seed | NIM/Model | MAE | MAPE | RMSE | R² | Durasi (detik) | Perangkat |
|---:|---:|---|---:|---:|---:|---:|---:|---|
| 1 | 1 | baseline_luxvision | 8.016081 | — | 10.686975 | -0.665884 | 6.6 | cpu laptop |
| 1 | 1 | ae | 7.664881 | — | 9.708932 | -0.374922 | 338.6 | cpu laptop |
| 1 | 1 | cnn | 8.693491 | 5.861176 | 11.869608 | -1.054981 | 17.5 | NVIDIA GeForce RTX 2050 |
| 1 | 1 | tl | 7.041013 | 4.733936 | 9.414479 | -0.292789 | 26.12 | NVIDIA GeForce RTX 2050 |
| 1 | 2 | baseline_luxvision | 8.016081 | — | 10.686975 | -0.665884 | 6.4 | cpu laptop |
| 1 | 2 | ae | 7.069194 | — | 9.357224 | -0.277112 | 130.9 | cpu laptop |
| 1 | 2 | cnn | 9.055414 | 6.088031 | 12.057439 | -1.120534 | 17.55 | NVIDIA GeForce RTX 2050 |
| 1 | 2 | tl | 7.427264 | 4.981758 | 9.638614 | -0.355078 | 26.16 | NVIDIA GeForce RTX 2050 |
| 1 | 3 | baseline_luxvision | 8.016081 | — | 10.686975 | -0.665884 | 6.5 | cpu laptop |
| 1 | 3 | ae | 7.300165 | — | 9.497412 | -0.315666 | 132.0 | cpu laptop |
| 1 | 3 | cnn | 10.781737 | 7.199099 | 13.440014 | -1.634720 | 16.42 | NVIDIA GeForce RTX 2050 |
| 1 | 3 | tl | 7.159577 | 4.819346 | 9.581394 | -0.339036 | 26.09 | NVIDIA GeForce RTX 2050 |
| 2 | 1 | baseline_luxvision | 1.121077 | — | 1.321082 | 0.885784 | 6.5 | cpu laptop |
| 2 | 1 | ae | 1.091090 | — | 1.273355 | 0.893887 | 131.9 | cpu laptop |
| 2 | 1 | cnn | 3.230442 | 1.993497 | 3.731527 | 0.088740 | 16.25 | NVIDIA GeForce RTX 2050 |
| 2 | 1 | tl | 0.853576 | 0.524609 | 1.138825 | 0.915124 | 26.03 | NVIDIA GeForce RTX 2050 |
| 2 | 2 | baseline_luxvision | 1.121077 | — | 1.321082 | 0.885784 | 6.3 | cpu laptop |
| 2 | 2 | ae | 2.275783 | — | 2.607481 | 0.555050 | 131.5 | cpu laptop |
| 2 | 2 | cnn | 2.147936 | 1.305464 | 2.653722 | 0.539128 | 16.35 | NVIDIA GeForce RTX 2050 |
| 2 | 2 | tl | 0.897350 | 0.551182 | 1.204266 | 0.905090 | 26.04 | NVIDIA GeForce RTX 2050 |
| 2 | 3 | baseline_luxvision | 1.121077 | — | 1.321082 | 0.885784 | 6.5 | cpu laptop |
| 2 | 3 | ae | 1.786008 | — | 2.135697 | 0.701497 | 132.1 | cpu laptop |
| 2 | 3 | cnn | 2.651826 | 1.610090 | 3.214135 | 0.323921 | 16.28 | NVIDIA GeForce RTX 2050 |
| 2 | 3 | tl | 1.589770 | 0.968319 | 1.815899 | 0.784199 | 25.52 | NVIDIA GeForce RTX 2050 |
| 3 | 1 | baseline_luxvision | 0.486229 | — | 0.984759 | 0.902782 | 6.3 | cpu laptop |
| 3 | 1 | ae | 2.668983 | — | 3.320531 | -0.105357 | 132.1 | cpu laptop |
| 3 | 1 | cnn | 6.192569 | 3.731477 | 6.460949 | -3.184850 | 16.31 | NVIDIA GeForce RTX 2050 |
| 3 | 1 | tl | 1.591358 | 0.970007 | 2.048542 | 0.579296 | 25.72 | NVIDIA GeForce RTX 2050 |
| 3 | 2 | baseline_luxvision | 0.486229 | — | 0.984759 | 0.902782 | 6.5 | cpu laptop |
| 3 | 2 | ae | 4.730014 | — | 5.096194 | -1.603629 | 132.2 | cpu laptop |
| 3 | 2 | cnn | 2.574409 | 1.567504 | 3.046135 | 0.069780 | 16.21 | NVIDIA GeForce RTX 2050 |
| 3 | 2 | tl | 1.556687 | 0.953883 | 2.201751 | 0.514014 | 25.85 | NVIDIA GeForce RTX 2050 |
| 3 | 3 | baseline_luxvision | 0.486229 | — | 0.984759 | 0.902782 | 6.3 | cpu laptop |
| 3 | 3 | ae | 1.878748 | — | 2.640337 | 0.301115 | 132.2 | cpu laptop |
| 3 | 3 | cnn | 3.388003 | 2.075942 | 4.366511 | -0.911421 | 16.42 | NVIDIA GeForce RTX 2050 |
| 3 | 3 | tl | 0.940766 | 0.572364 | 1.468625 | 0.783774 | 25.72 | NVIDIA GeForce RTX 2050 |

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
