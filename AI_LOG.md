# AI_LOG — Tim 25 (LUXVISION)

Satu baris per pemakaian AI yang bermakna (ChatGPT, Claude, Copilot, Bravais, dan sejenisnya).
Ringkas dan jujur; transkrip penuh tidak diminta. Yang dinilai bukan "pakai AI atau tidak",
melainkan "mengerti atau tidak" — isi kolom terakhir dengan apa yang Anda ubah dari keluarannya.

| Tanggal | Siapa (NIM) | Alat | Untuk apa | Apa yang diubah dari keluarannya |
|---|---|---|---|---|
| 2026-11-22 | 123450002 | Gemini | Kerangka model Autoencoder pada data simulasi (`models/123450002/run.py`) | Menyelaraskan lapisan latent dan output regresi lux agar sesuai dengan fungsi pemuat data `src.common` tim serta menghasilkan `metrics.json` dan `pred_val.npy`. |
| 2026-11-27 | 123450002 | Gemini | Penyesuaian dimensi input citra primer & pelatihan Autoencoder (`seed 1`) | Menambahkan interpolasi bilinear `224x224` pada citra input, menaikkan `batch_size=32` agar sesuai kapasitas CPU lokal, serta memverifikasi metrik aktual dari hasil training (`Val RMSE: 9.511`, `Val MAE: 7.478`). |
| 2026-11-30 | 123450002 | Gemini | Penyusunan catatan eksperimen `catatan.md`, log Sprint 1 (`sprint/sprint-1/123450002.md`), dan pembaruan `reports/tim.md` | Mengisi angka evaluasi riil dari `metrics.json`, mencocokkan `data_hash` dengan `MANIFEST.json` tim, dan melengkapi referensi nomor kartu (`T-1`, `T-2`, `T-3`, `T-17`, `T-18`). |