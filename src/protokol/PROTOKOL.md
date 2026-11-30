# Protokol Evaluasi Tim 25 — LUXVISION

| Butir | Isi |
|---|---|
| Kasus | Menaksir iluminansi permukaan meja dari citra kamera dengan sensor BH1750 sebagai acuan |
| Jenis tugas (`TUGAS`) | Regresi |
| Sumber data | Data primer Tim 25, sesi `sesi-20261116-112518`, direkam pada 16 November 2026 |
| Lokasi data | `data/primer/sesi-20261116-112518/` |
| Keadaan cahaya ruang | 3 keadaan: lampu ruang mati, jendela/tirai terbuka, dan lampu ruang menyala |
| Tingkat lampu meja aktual | 2 tingkat: 0 dan 255 |
| Jumlah kondisi aktual | 72 kondisi: 3 keadaan cahaya × 2 tingkat lampu × 12 ulangan |
| Perekaman kamera | Resolusi 1280 × 720 piksel, interval 0,5 detik, durasi kondisi 5 detik |
| Jumlah citra mentah | 1.728 citra |
| Jumlah citra yang digunakan | 576 citra: 8 citra per kondisi setelah detik pertama dibuang |
| Masukan model | Citra RGB 224 × 224 piksel |
| Target | Lux BH1750 dari `lingkungan.csv`, diinterpolasi ke timestamp bingkai di `kamera_index.csv` |
| Pembagian data | Blok 2 sebagai uji; ulangan 2, 7, dan 10 pada blok selain blok uji sebagai validasi; ulangan lain sebagai latih |
| Jumlah data latih/validasi/uji | 288 / 96 / 192 bingkai |
| Metrik utama | MAE (lux) dan MAPE (%) |
| Normalisasi | Statistik kanal dihitung hanya dari data latih, lalu statistik yang sama diterapkan ke validasi dan uji |
| Evaluasi data uji | Satu kali pada tahap akhir setelah konfigurasi model ditetapkan |
| `data_hash` saat ini | `82d4170d749cca628272977e45417aca` |

## Data aktual dan perbedaan dari rencana awal

Rencana awal menetapkan 3 keadaan cahaya ruang, 9 tingkat lampu meja, dan 6 ulangan sehingga direncanakan 162 kondisi. Data primer yang digunakan pada protokol ini berisi 3 keadaan cahaya ruang, 2 tingkat lampu meja (0 dan 255), dan 12 ulangan, sehingga totalnya 72 kondisi. Seluruh pembagian dan evaluasi di dokumen ini merujuk pada data aktual 72 kondisi tersebut.

## Prapemrosesan citra dan label

1. Nama berkas dan waktu bingkai dibaca dari `kamera_index.csv`.
2. Satu detik pertama dari setiap kondisi dibuang. Dengan interval perekaman 0,5 detik, 8 bingkai per kondisi digunakan.
3. Citra dikonversi menjadi RGB dan diubah ke ukuran 224 × 224 piksel.
4. Kode saat ini memakai `CROP_BOX = (0, 500, 1280, 720)` sebelum resize. Koordinat ini masih kandidat dan belum dikonfirmasi sebagai area permukaan meja.
5. Nilai lux BH1750 dari `lingkungan.csv` diinterpolasi ke waktu pengambilan setiap bingkai.
6. Statistik normalisasi dihitung hanya dari citra latih, lalu diterapkan dengan nilai yang sama pada latih, validasi, dan uji. Akumulasi statistik menggunakan presisi `float64`; citra keluaran tetap `float32`.

## Pembagian data dan pemeriksaan kebocoran

Blok 2 digunakan sebagai data uji. Pada blok selain blok uji, kondisi dengan ulangan 2, 7, dan 10 digunakan sebagai validasi; kondisi dengan ulangan lainnya digunakan sebagai data latih.

Fungsi `bagian()` pada `src/protokol/data.py` memeriksa bahwa:

- tidak ada ID kondisi yang sama pada data latih dan validasi;
- tidak ada blok uji yang muncul pada data latih atau validasi.

Loader melempar `AssertionError` jika salah satu pemeriksaan tersebut gagal. Pada pemuatan data aktual, hasilnya adalah 288 latih, 96 validasi, dan 192 uji. Kedua irisan yang diperiksa bernilai 0.

Bukti keluaran dan pemeriksaan tersedia di [`reports/individu/pemeriksaan-protokol.md`](../../reports/individu/pemeriksaan-protokol.md).

## Evaluasi dan batas hasil

Data latih digunakan untuk melatih model, sedangkan data validasi digunakan untuk memilih model dan konfigurasi. Data uji tidak digunakan selama pelatihan atau pemilihan konfigurasi dan hanya dievaluasi satu kali pada tahap akhir.

Hasil dilaporkan menggunakan MAE dalam satuan lux dan MAPE dalam persen. Data berasal dari satu sesi dengan tiga blok cahaya, sehingga hasil belum membuktikan generalisasi ke sesi atau kondisi pencahayaan lain.

## Status persetujuan dan pull request

- Persetujuan pembimbing untuk revisi protokol data aktual: menunggu.
- PR #2, “Prepare LUXVISION Sprint 0 data and evaluation protocol”: merged pada 1 November 2026. PR itu mendahului sesi data primer ini.
- PR revisi protokol data aktual: belum diajukan.
- Keluaran loader yang dilampirkan berasal dari data aktual, bukan data simulasi.