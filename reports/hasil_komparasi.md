# Hasil Komparasi LUXVISION

Dibuat otomatis oleh `run_all.py`.

| Blok Uji | Seed | NIM/Model | MAE | MAPE | RMSE | R² | Durasi (detik) | Perangkat |
|---:|---:|---|---:|---:|---:|---:|---:|---|
| 1 | 1 | baseline_luxvision | 0.300839 | — | 0.580716 | 0.974174 | 7.4 | cpu laptop |
| 1 | 1 | ae | 4.196437 | 2.570300 | 4.345257 | -0.445962 | 102.9 | cpu laptop |
| 1 | 1 | cnn | 0.459032 | 0.278252 | 0.918368 | 0.935411 | 16.56 | NVIDIA GeForce RTX 2050 |
| 1 | 1 | tl | 0.523260 | 0.316282 | 0.741423 | 0.957902 | 32.87 | NVIDIA GeForce RTX 2050 |
| 1 | 2 | baseline_luxvision | 0.300839 | — | 0.580716 | 0.974174 | 9.4 | cpu laptop |
| 1 | 2 | ae | 1.911923 | 1.182900 | 2.415547 | 0.553155 | 69.5 | cpu laptop |
| 1 | 2 | cnn | 0.676951 | 0.413664 | 1.045258 | 0.916329 | 14.25 | NVIDIA GeForce RTX 2050 |
| 1 | 2 | tl | 0.546523 | 0.330294 | 0.831679 | 0.947029 | 21.54 | NVIDIA GeForce RTX 2050 |
| 1 | 3 | baseline_luxvision | 0.300839 | — | 0.580716 | 0.974174 | 8.0 | cpu laptop |
| 1 | 3 | ae | 0.946981 | 0.582800 | 1.313670 | 0.867840 | 156.3 | cpu laptop |
| 1 | 3 | cnn | 0.471982 | 0.286981 | 0.874999 | 0.941367 | 22.25 | NVIDIA GeForce RTX 2050 |
| 1 | 3 | tl | 0.493573 | 0.301880 | 0.662989 | 0.966338 | 38.51 | NVIDIA GeForce RTX 2050 |
| 2 | 1 | baseline_luxvision | 0.987899 | — | 1.568438 | 0.943770 | 5.9 | cpu laptop |
| 2 | 1 | ae | 3.224709 | 2.032500 | 3.868665 | 0.657900 | 101.2 | cpu laptop |
| 2 | 1 | cnn | 1.158674 | 0.743250 | 1.963118 | 0.911911 | 27.04 | NVIDIA GeForce RTX 2050 |
| 2 | 1 | tl | 1.387282 | 0.886337 | 2.151678 | 0.894176 | 25.69 | NVIDIA GeForce RTX 2050 |
| 2 | 2 | baseline_luxvision | 0.987899 | — | 1.568438 | 0.943770 | 6.5 | cpu laptop |
| 2 | 2 | ae | 4.199892 | 2.681300 | 5.545048 | 0.297185 | 69.2 | cpu laptop |
| 2 | 2 | cnn | 1.121813 | 0.719119 | 1.921591 | 0.915598 | 23.33 | NVIDIA GeForce RTX 2050 |
| 2 | 2 | tl | 2.603863 | 1.619867 | 3.136446 | 0.775143 | 25.23 | NVIDIA GeForce RTX 2050 |
| 2 | 3 | baseline_luxvision | 0.987899 | — | 1.568438 | 0.943770 | 7.0 | cpu laptop |
| 2 | 3 | ae | 5.572890 | 3.471100 | 5.932145 | 0.195634 | 103.9 | cpu laptop |
| 2 | 3 | cnn | 1.157259 | 0.739323 | 1.968707 | 0.911408 | 15.35 | NVIDIA GeForce RTX 2050 |
| 2 | 3 | tl | 1.658952 | 1.029492 | 2.096882 | 0.899497 | 22.91 | NVIDIA GeForce RTX 2050 |
| 3 | 1 | baseline_luxvision | 0.971148 | — | 1.598127 | 0.931497 | 6.0 | cpu laptop |
| 3 | 1 | ae | 6.173031 | 3.868500 | 6.448932 | -0.115483 | 170.5 | cpu laptop |
| 3 | 1 | cnn | 1.196449 | 0.769338 | 1.962546 | 0.896694 | 35.21 | NVIDIA GeForce RTX 2050 |
| 3 | 1 | tl | 1.788368 | 1.136918 | 2.290677 | 0.859261 | 52.5 | NVIDIA GeForce RTX 2050 |
| 3 | 2 | baseline_luxvision | 0.971148 | — | 1.598127 | 0.931497 | 15.9 | cpu laptop |
| 3 | 2 | ae | 2.456324 | 1.535600 | 2.708977 | 0.803167 | 149.6 | cpu laptop |
| 3 | 2 | cnn | 1.157812 | 0.744857 | 1.878758 | 0.905326 | 33.42 | NVIDIA GeForce RTX 2050 |
| 3 | 2 | tl | 1.212903 | 0.771928 | 1.830430 | 0.910134 | 44.67 | NVIDIA GeForce RTX 2050 |
| 3 | 3 | baseline_luxvision | 0.971148 | — | 1.598127 | 0.931497 | 12.9 | cpu laptop |
| 3 | 3 | ae | 7.680197 | 4.815800 | 8.279606 | -0.838682 | 180.8 | cpu laptop |
| 3 | 3 | cnn | 1.127769 | 0.724563 | 1.815464 | 0.911598 | 40.43 | NVIDIA GeForce RTX 2050 |
| 3 | 3 | tl | 1.165421 | 0.737031 | 1.781997 | 0.914827 | 41.01 | NVIDIA GeForce RTX 2050 |

## Ringkasan MAE

| Model | Jumlah eksperimen | Rata-rata MAE | SD MAE |
|---|---:|---:|---:|
| ae | 9 | 4.040265 | 2.164164 |
| baseline_luxvision | 9 | 0.753295 | 0.339420 |
| cnn | 9 | 0.947527 | 0.315356 |
| tl | 9 | 1.264461 | 0.699172 |
