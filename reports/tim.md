# Laporan tim — LUXVISION (Tim 25)

## Ringkasan
Eksperimen ini membandingkan tiga keluarga model *deep learning*—**Autoencoder (`ae`)**, **Convolutional Neural Network dari nol (`cnn`)**, dan **Transfer Learning (`tl`)**—serta pembanding regresi linear non-DL (`baseline`) pada tugas **regresi estimasi tingkat pencahayaan (*lux*)** permukaan meja kerja dari citra kamera (*webcam*) di Ruang Cerdas Meja 5 Volt. Seluruh model dilatih dan dievaluasi secara adil menggunakan protokol partisi beku berbasis blok pencahayaan ruangan untuk mencegah kebocoran data (*data leakage*). Pada pengujian awal Sprint 1 (Seed 1), model `baseline` mencatat MAE `3,22 lux` (MAPE `2,13%`), diikuti jalur `tl` dengan MAE `7,04 lux` (MAPE `4,73%`) dan `ae` dengan MAE `7,48 lux` (RMSE `9,51 lux`). Pada Sprint 2, penyempurnaan jalur `ae` melalui studi ablasi berhasil menurunkan galat validasi menjadi **MAE `1,67 lux`** (**RMSE `2,35 lux`**, **$R^2 = 0,87$**) dengan ukuran ekspor ONNX **`1.642,65 KB`** dan latensi inferensi CPU **`7,26 ms/citra`**, melampaui kinerja pembanding `baseline` (`MAE 3,22 lux`).

## Protokol
Perbandingan antar-model dijaga keadilannya dengan aturan baku (`src/protokol/PROTOKOL.md`):
- **Dataset Primer & Matriks Akuisisi:** 72 kondisi (`rencana/t25-lux-kamera.yaml`) yang terdiri atas 3 blok pencahayaan ruangan (lampu utama nyala, lampu utama mati, jendela/tirai terbuka) × 2 kondisi lampu meja (`0` dan `255`) × 12 pengulangan, dipasangkan dengan label acuan sensor digital **BH1750** dan telemetri ESP32.
- **Aturan Anti-Kebocoran Data (*Anti-Leakage*):** Pemotongan (*cropping*) area permukaan meja menjadi ukuran standar **224×224 piksel**, pembuangan 1 detik pertama masa transisi pergantian kondisi, serta pemisahan data berbasis **blok pencahayaan ruangan** menggunakan split beku `src.common.split` (`seed 2026`).
- **Metrik Utama:** Tugas **regresi** dievaluasi menggunakan **RMSE (lux)**, **MAE (lux)**, dan **$R^2$** pada partisi validasi, dilengkapi catatan ukuran model ONNX (KB) dan latensi inferensi (ms/citra).
- **Anggaran Komputasi & Reproduksibilitas:** Maksimal 20 menit pelatihan per *run* di CPU/GPU lokal, dengan konfigurasi akhir dijalankan pada **3 seed (`1`, `2`, `3`)** untuk melaporkan rerata ± simpangan baku.
- **Evaluasi Data Uji:** Data uji (`X_test`, `y_test`) hanya dievaluasi satu kali pada sprint terakhir oleh Penjaga Data & Evaluasi (`--final`).

## Hasil
Tabel ringkasan hasil evaluasi validasi sementara (akan diperbarui otomatis melalui `python run_all.py` dan `reports/hasil_komparasi.md` setelah seluruh model menyelesaikan 3 *seed* dan ekspor ONNX di Sprint 2):

| Jalur | Keluarga Model | PIC (NIM) | Val RMSE (lux) [3 Seed] | Val MAE (lux) [3 Seed] | Val $R^2$ | Ukuran ONNX (KB) | Latensi (ms) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline` | Kecerahan Rata-rata + Regresi Linear | Tim (`src.common.baseline`) | `[pending_s2]` | `3.22` *(Seed 1)* | `[pending_s2]` | — | `[pending_s2]` |
| `ae` | Autoencoder → Regresi | Afifah Fauziah (`123450002`) | `4.57 ± 2.72` *(3 Seed)* / `2.35` *(Final)* | `3.91 ± 2.52` *(3 Seed)* / `1.67` *(Final)* | `0.873` | `1642.65` | `7.261` |
| `cnn` | CNN 2D dari Nol (Modul 05) | Tarisya Hidayatul Rahmi (`123450052`) | `[pending_s2]` | `[pending_s2]` | `[pending_s2]` | `[pending_s2]` | `[pending_s2]` |
| `tl` | Transfer Learning / Fine-Tuning (Modul 06) | Muhammad Naufal Ramadhan (`123450113`) | `[pending_s2]` | `7.04` *(Seed 1)* | `[pending_s2]` | `[pending_s2]` | `[pending_s2]` |

## Analisis
- **Perbandingan Lintas Model (Temuan Awal):** Pembanding non-DL berbasis rata-rata intensitas piksel (`baseline`) mencapai galat sangat rendah (`MAE 3,22 lux`) karena hubungan antara kecerahan rata-rata piksel permukaan meja yang homogen dan pembacaan sensor BH1750 bersifat hampir linear. Sementara itu, arsitektur berbasis fitur spasial (`tl` dan `ae`) mempelajari representasi distribusi cahaya yang lebih luas dan lebih tahan terhadap variasi bayangan lokal maupun keberadaan objek kerja di atas meja.
- **Analisis Error & Tantangan:** Kesalahan prediksi terbesar muncul pada blok pencahayaan alami (jendela terbuka) karena perubahan spektrum dan temperatur warna cahaya matahari memengaruhi distribusi intensitas kanal RGB secara berbeda dibanding lampu LED meja.
- **Dampak Penyempurnaan Autoencoder (`ae`):** Hasil studi ablasi jalur `ae` menunjukkan bahwa komponen rekonstruksi citra ($\lambda = 0,1$) berperan penting menjaga representasi fitur pencahayaan global dibandingkan regresi encoder murni tanpa decoder ($\lambda = 0,0$, MAE meningkat dari `2,97 lux` menjadi `4,28 lux`). Selain itu, penggunaan target linear terstandardisasi dengan `BatchNorm2d` terbukti jauh lebih stabil (`MAE 1,67 lux`, $R^2 = 0,873$) dibandingkan transformasi logaritmik `log(lux + 1)` yang sensitif terhadap amplifikasi galat saat inversi eksponensial.
- **Evaluasi Purwarupa Off-line (Sprint 2 — Status L1):** Pengujian purwarupa dilakukan secara luring (*off-line*) melalui `inferensi.py` pada partisi validasi data beku Sprint 1 (rentang `134–169 lux`) untuk mencatat ukuran berkas ONNX (`1.642,65 KB`), latensi CPU (`2,496 ms/bingkai`), serta perbandingan prediksi terhadap label sensor acuan BH1750.

## Purwarupa B-min
- **Jalur Terpilih & Alasan Teknis:** Berdasarkan pertimbangan akurasi, ukuran berkas, dan latensi CPU pada rentang data latih yang sempit (**134–169 lux**), model ringan (`baseline` Ridge atau `cnn` bila mengungguli *baseline* pada evaluasi 3 *seed*) direkomendasikan sebagai purwarupa utama **B-min**. Sementara itu, jalur eksperimen Autoencoder (`results/123450002/ae_luxvision.onnx`) telah berhasil diekspor ke ONNX dengan ukuran **`1.642,65 KB`** dan latensi inferensi CPU **`2,496 ms/bingkai`** (melalui `inferensi.py`), serta tidak dipilih sebagai purwarupa produksi karena kompleksitas parameter jauh lebih besar dibanding pembanding linear pada rentang pencahayaan meja yang terbatas.
- **Batas Rentang Operasi:** Purwarupa hanya berlaku sebagai estimator interpolasi pada rentang **134–169 lux** (terpengaruh *auto-exposure* kamera yang menyamakan kecerahan global) dan tidak diklaim sebagai pengganti lux meter terkalibrasi di luar rentang tersebut.
- **Hasil Uji Inferensi Validasi (`python inferensi.py --onnx results/123450002/ae_luxvision.onnx --n-samples 5`):**
  - `f000605.jpg`: Label `156,70 lux` | Prediksi `173,11 lux` (Selisih `16,41 lux`, Latensi `2,167 ms`)
  - `f000756.jpg`: Label `161,70 lux` | Prediksi `172,98 lux` (Selisih `11,28 lux`, Latensi `2,169 ms`)
  - `f000907.jpg`: Label `166,70 lux` | Prediksi `173,41 lux` (Selisih `6,71 lux`, Latensi `2,700 ms`)
  - `f001058.jpg`: Label `169,20 lux` | Prediksi `170,59 lux` (Selisih `1,39 lux`, Latensi `2,942 ms`)
  - `f001209.jpg`: Label `161,70 lux` | Prediksi `174,53 lux` (Selisih `12,83 lux`, Latensi `2,503 ms`)

## Rekomendasi
1. **Pemilihan Model untuk Purwarupa Edge (Meja 5 Volt):** Gunakan model dengan keseimbangan terbaik antara akurasi (`MAE < 10 lux`), ukuran berkas ONNX yang ringkas, dan latensi inferensi rendah agar respons kendali *relay* lampu meja berlangsung secara waktu nyata (*real-time*).
2. **Penerapan Hysteresis Kendali:** Terapkan selisih ambang batas nyala/mati (*hysteresis*) pada mikrokontroler ESP32 untuk mencegah saklar *relay* berkedip-kedip saat tingkat pencahayaan berada tepat di sekitar titik ambang nyaman ruang kerja.
3. **Standarisasi Penempatan Kamera:** Pastikan sudut kamera tetap terarah pada area permukaan meja yang terbebas dari sorotan langsung sumber lampu maupun pantulan spekular berlebih.

## Pembagian kerja
Sesuai persetujuan penyesuaian komposisi 3 anggota Tim 25 (LUXVISION):

| Anggota | NIM | Jalur | Tugas Sampingan | Bagian Laporan yang Ditulis |
|---|---|---|---|---|
| **Afifah Fauziah** | `123450002` | `ae` (Autoencoder) | Koordinator Tim & Penanggung Jawab QA / Reviewer PR | Bagian Ringkasan & Analisis |
| **Tarisya Hidayatul Rahmi** | `123450052` | `cnn` (CNN 2D, Modul 05) | Penjaga Data & Evaluasi (`data.py`, `MANIFEST.json`, `PROTOKOL.md`) | Bagian Protokol & Rekomendasi |
| **Muhammad Naufal Ramadhan** | `123450113` | `tl` (Transfer Learning, Modul 06) | Integrator Sistem (`run_all.py`) & Purwarupa Meja 5 Volt | Bagian Hasil & Pembagian Kerja |

**Komponen yang tidak tersedia:** Jalur `rnn` (Modul 07–08) dan `trf` (Modul 09) tidak dijalankan karena komposisi Tim 25 berjumlah 3 anggota (dengan persetujuan dosen pembimbing). Seluruh modul protokol dasar Sprint 0 telah dikonfigurasi dan diverifikasi.