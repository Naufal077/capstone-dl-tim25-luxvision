# Catatan model CNN — 123450052

## Tujuan

Memprediksi iluminansi permukaan meja dalam lux dari satu citra RGB menggunakan CNN 2D. Model mengambil data dan label melalui `src.protokol.data.muat()`; skrip model tidak membuat split sendiri.

## Arsitektur dan konfigurasi

- **Masukan loader:** citra RGB berbentuk `(N, 224, 224, 3)`.
- **Masukan CNN PyTorch:** citra diubah menjadi `(N, 3, 224, 224)`.
- **Arsitektur:** tiga lapisan konvolusi 3 × 3 dengan 16, 32, dan 64 kanal; BatchNorm dan ReLU; max-pooling pada dua blok awal; adaptive average pooling; dropout 0,2; dan satu neuron keluaran regresi.
- **Keluaran:** satu prediksi lux per citra, berbentuk `(N,)`.
- **Loss:** MSE atas target lux yang distandardisasi menggunakan statistik data latih.
- **Optimizer:** AdamW, learning rate `1e-3`, weight decay `1e-4`.
- **Batch size:** 16.
- **Epoch:** 10.
- **Seed:** diatur dari argumen `--seed` untuk NumPy dan PyTorch.

Normalisasi citra dihitung hanya dari data latih dan diterapkan ke validasi. Loader utama juga melakukan normalisasi dengan statistik latih; `run.py` lalu menghitung statistik latih sekali lagi. Karena keluaran loader sudah memiliki rata-rata mendekati 0 dan simpangan baku mendekati 1, normalisasi kedua hampir tidak mengubah nilai. Ini merupakan langkah berulang yang perlu dirapikan sebelum konfigurasi final.

## Uji pipeline pada data dummy — kartu #11

Uji ini memastikan CNN dapat menerima data dummy, dilatih, dan menghasilkan prediksi validasi. Hasilnya **bukan** evaluasi CNN pada data primer.

Perintah yang dijalankan:

```powershell
$env:LUXVISION_DATASET = "dummy"
python models/123450052/run.py --seed 1
```

Loader dummy menghasilkan 90 sampel latih dan 10 sampel validasi. Citra berukuran RGB `(N, 224, 224, 3)`, masukan CNN PyTorch `(N, 3, 224, 224)`, dan prediksi validasi berbentuk `(10,)`. Pemeriksaan filename menghasilkan irisan latih-validasi sebesar 0.

| Metrik validasi dummy | Nilai |
|---|---:|
| MAE | 85.800174 lux |
| MAPE | 21.937430% |
| RMSE | 99.323464 |
| R² | 0.915092 |

Artefak dummy: `results/123450052/bukti-dummy/metrics.json` dan `results/123450052/bukti-dummy/pred_val.npy`.

`labels.csv` dummy hanya memuat `filename` dan `lux`. Tidak ada metadata blok/kondisi, dan loader dummy tidak menyediakan data uji terpisah. Karena itu, pemeriksaan dummy hanya menunjukkan pemisahan filename, bukan pemisahan kelompok blok/kondisi. `data_hash` pada artefak dummy tidak menjadi sidik khusus dummy karena hash penilai dihitung dari MANIFEST tim.

## Hasil pada data primer — seed 1

Run primer memakai fold 1 dan 10 epoch. Loader menghasilkan 288 sampel latih, 96 validasi, dan 192 uji. Pemeriksaan loader melaporkan irisan kondisi latih-validasi `0` dan irisan blok uji dengan latih/validasi `0`. Data uji tidak digunakan pada run ini.

| Jalur | Seed | Validasi | MAE (lux) | MAPE (%) | RMSE | R² | Durasi |
|---|---:|---:|---:|---:|---:|---:|---:|
| CNN | 1 | 96 citra | 4.064131 | 2.550184 | 4.607640 | 0.514726 | 136.48 detik |
| Non-DL: brightness linear regression | 2026 | 96 citra | 3.196978 | 2.017816 | — | — | 9.40 detik |

Kedua artefak memakai `data_hash` `82d4170d749cca628272977e45417aca`, dan jumlah validasinya sama. Pada validasi ini, pembanding non-DL memiliki MAE dan MAPE lebih rendah daripada CNN. Hasil ini berasal dari satu run per konfigurasi; belum merupakan ringkasan multi-seed.

Artefak CNN primer: `results/123450052/metrics.json` dan `results/123450052/pred_val.npy`. Data uji tersedia melalui loader, tetapi tidak dievaluasi atau dipakai untuk memilih model pada eksperimen ini.

## Pencarian hyperparameter dan ablation

Pencarian hyperparameter dan ablation belum dilakukan pada Sprint 1. Keduanya direncanakan untuk Sprint 2, sesuai Definition of Done Sprint 1 yang meminta minimal satu seed pada data primer.

Rencana ablation yang dapat diuji pada fold dan seed yang sama:

1. CNN penuh dibanding CNN tanpa dropout.
2. CNN penuh dibanding CNN tanpa BatchNorm.

Untuk tiap konfigurasi, catat seed, fold, MAE, MAPE, RMSE, R², dan durasi. Jangan memakai data uji untuk memilih konfigurasi.

## Status revisi dan PR

- Run CNN seed 1 pada data dummy berhasil sebagai uji pipeline.
- Run CNN seed 1 pada data primer berhasil; `data_hash` artefak primer cocok dengan hash yang dihitung dari MANIFEST tim.
- Bukti bentuk masukan dan keluaran serta hasil validasi dicatat di atas.
- PR revisi CNN belum diajukan; tautan PR ditambahkan setelah branch siap dikirim untuk ditinjau.