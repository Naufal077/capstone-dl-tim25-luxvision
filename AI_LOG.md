# AI_LOG — Tim 25 (LUXVISION)

Satu baris per pemakaian AI yang bermakna (ChatGPT, Claude, Copilot, Bravais, dan sejenisnya).  
Ringkas dan jujur. Transkrip penuh tidak diminta. Isi kolom terakhir dengan apa yang diubah atau diperiksa dari keluarannya.

| Tanggal | Siapa (NIM) | Alat | Untuk apa | Apa yang diubah dari keluarannya |
|---|---|---|---|---|
| 2026-11-22 | 123450002 | Gemini | Kerangka model Autoencoder pada data simulasi (`models/123450002/run.py`) | Menyelaraskan lapisan latent dan output regresi lux agar sesuai dengan fungsi pemuat data `src.common` tim serta menghasilkan `metrics.json` dan `pred_val.npy`. |
| 2026-11-27 | 123450002 | Gemini | Penyesuaian dimensi input citra primer dan pelatihan Autoencoder seed 1 | Menambahkan interpolasi bilinear 224 × 224 pada citra input, menaikkan `batch_size=32` agar sesuai kapasitas CPU lokal, serta memverifikasi metrik aktual dari hasil training, yaitu Val RMSE 9.511 dan Val MAE 7.478. |
| 2026-11-30 | 123450002 | Gemini | Penyusunan catatan eksperimen `catatan.md`, log Sprint 1 (`sprint/sprint-1/123450002.md`), dan pembaruan `reports/tim.md` | Mengisi angka evaluasi riil dari `metrics.json`, mencocokkan `data_hash` dengan `MANIFEST.json` tim, dan melengkapi referensi nomor kartu T-1, T-2, T-3, T-17, dan T-18. |
| 2026-11-30 | 123450052 | Codex | Membantu menyesuaikan loader data dummy dan primer, protokol, serta uji pipeline CNN seed 1 | Saya menyesuaikan saran dengan struktur repo dan menjalankan loader serta CNN sendiri. Saya memeriksa jumlah data, bentuk input-output, split, dan metrik. Untuk dummy, saya hanya mencatat pemeriksaan filename karena metadata kelompok tidak tersedia. |
| 2026-12-04 | 123450052 | Codex | Membantu menyusun draf catatan model, laporan perorangan, Log Sprint, dan memahami bukti kartu serta PR | Saya mencocokkan draf dengan keluaran aktual, memakai metrik regresi, dan membedakan hasil dummy dari primer. Saya menandai crop, ablation, tiga seed, dan review PR sebagai belum dilakukan jika memang belum saya kerjakan. |
# AI_LOG — Tim 25 (LUXVISION)

Satu baris per pemakaian AI yang bermakna (ChatGPT, Claude, Copilot, Bravais, dan sejenisnya).  
Ringkas dan jujur. Transkrip penuh tidak diminta. Isi kolom terakhir dengan apa yang diubah atau diperiksa dari keluarannya.

| Tanggal | Siapa (NIM) | Alat | Untuk apa | Apa yang diubah dari keluarannya |
|---|---|---|---|---|
| 2026-11-22 | 123450002 | Gemini | Kerangka model Autoencoder pada data simulasi (`models/123450002/run.py`) | Menyelaraskan lapisan latent dan output regresi lux agar sesuai dengan fungsi pemuat data `src.common` tim serta menghasilkan `metrics.json` dan `pred_val.npy`. |
| 2026-11-27 | 123450002 | Gemini | Penyesuaian dimensi input citra primer dan pelatihan Autoencoder seed 1 | Menambahkan interpolasi bilinear 224 × 224 pada citra input, menaikkan `batch_size=32` agar sesuai kapasitas CPU lokal, serta memverifikasi metrik aktual dari hasil training, yaitu Val RMSE 9.511 dan Val MAE 7.478. |
| 2026-11-30 | 123450002 | Gemini | Penyusunan catatan eksperimen `catatan.md`, log Sprint 1 (`sprint/sprint-1/123450002.md`), dan pembaruan `reports/tim.md` | Mengisi angka evaluasi riil dari `metrics.json`, mencocokkan `data_hash` dengan `MANIFEST.json` tim, dan melengkapi referensi nomor kartu T-1, T-2, T-3, T-17, dan T-18. |
| 2026-11-30 | 123450052 | Codex | Membantu menyesuaikan loader data dummy dan primer, protokol, serta uji pipeline CNN seed 1 | Saya menyesuaikan saran dengan struktur repo dan menjalankan loader serta CNN sendiri. Saya memeriksa jumlah data, bentuk input-output, split, dan metrik. Untuk dummy, saya hanya mencatat pemeriksaan filename karena metadata kelompok tidak tersedia. |
| 2026-12-04 | 123450052 | Codex | Membantu menyusun draf catatan model, laporan perorangan, Log Sprint, dan memahami bukti kartu serta PR | Saya mencocokkan draf dengan keluaran aktual, memakai metrik regresi, dan membedakan hasil dummy dari primer. Saya menandai crop, ablation, tiga seed, dan review PR sebagai belum dilakukan jika memang belum saya kerjakan. |
| 2026-12-04 | 123450002 | Gemini | Penyusunan draf deskripsi Profil Galeri DSWorkbench dan penyelarasan tabel jalur model (AE, CNN, TL) | Memeriksa dan mencocokkan kembali deskripsi protokol 72 kondisi meja 5 Volt, menghapus jalur RNN/Transformer yang tidak dipakai tim, serta memverifikasi angka MAE/RMSE hasil seed 1 agar sesuai dengan `metrics.json`. |
