# Bukti pemeriksaan loader dan split LUXVISION

## Data yang diperiksa

- Sumber: data primer aktual `data/primer/sesi-20261116-112518/`.
- Perintah: `python -m src.protokol.data`.
- Hasil di bawah ini berasal dari data aktual, bukan simulasi.

## Pemeriksaan kode kebocoran

Di `src/protokol/data.py`, fungsi `bagian()` membandingkan kondisi latih dengan kondisi validasi dan blok uji dengan blok latih/validasi. Loader melempar `AssertionError` jika salah satu irisan tidak kosong.

## Keluaran loader

```text
Jumlah bingkai terpakai: 576
Bentuk citra sebelum normalisasi: (576, 224, 224, 3)
Blok ditemukan: [1, 2, 3]
Bingkai per kondisi (min/median/maks): 8 8 8
Blok uji: [2]
Ulangan validasi: [2, 7, 10]
Jumlah sampel latih/validasi/uji: 288 96 192
Irisan kondisi latih-validasi: 0
Irisan blok latih+validasi dengan uji: 0
Bentuk akhir X latih/validasi/uji:
(288, 224, 224, 3) (96, 224, 224, 3) (192, 224, 224, 3)
Bentuk akhir y latih/validasi/uji:
(288,) (96,) (192,)
Rata-rata kanal latih setelah normalisasi:
[-5.99998067e-08 -3.98197228e-08  3.01756545e-08]
Simpangan baku kanal latih setelah normalisasi:
[1.         1.00000004 0.99999999]
```

## Arti hasil

Data aktual menghasilkan 288 sampel latih, 96 sampel validasi, dan 192 sampel uji. Tidak ada kondisi yang sama pada latih dan validasi, dan blok uji tidak muncul pada latih atau validasi. Rata-rata kanal latih mendekati 0 dan simpangan bakunya mendekati 1 setelah normalisasi.

## Batas bukti

Bukti ini berasal dari data primer aktual. Bukti ini tidak menyatakan bahwa pemuatan data simulasi telah dijalankan.