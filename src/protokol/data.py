from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.common import manifest, split


TUGAS = "regresi"

# Lokasi data primer kelompok.
FOLDER_SESI = Path("data") / "primer" / "sesi-20261116-112518"

# Jika memiliki folder sesi lain dengan format yang sama, lokasinya dapat
# dipilih melalui variabel lingkungan LUXVISION_SESI_DIR.
ENV_FOLDER_SESI = "LUXVISION_SESI_DIR"

UKURAN_CITRA = (224, 224)

# KANDIDAT SAJA. Koordinat: kiri, atas, kanan, bawah dalam piksel.
# Pastikan area ini benar-benar mewakili permukaan meja sebelum dianggap final.
CROP_BOX = (0, 500, 1280, 720)

# Pembagian untuk data aktual kelompok.
# Blok uji dipilih oleh integrator melalui LUXVISION_FOLD.
# Nilai default 2 digunakan jika dijalankan secara mandiri.
BLOK_UJI = int(os.environ.get("LUXVISION_FOLD", "2"))

if BLOK_UJI not in (1, 2, 3):
    raise ValueError(
        f"LUXVISION_FOLD harus 1, 2, atau 3; diterima: {BLOK_UJI}"
    )
PORSI_VALIDASI_ULANGAN = 0.25


def _folder_sesi() -> Path:
    """Pakai folder dari variabel lingkungan atau data primer kelompok."""
    lokasi = os.environ.get(ENV_FOLDER_SESI)

    if lokasi:
        p = Path(lokasi).expanduser()
        return p.resolve() if p.is_absolute() else (manifest.AKAR / p).resolve()

    return manifest.AKAR / FOLDER_SESI


def _muat_seluruh_data() -> dict[str, np.ndarray]:
    """Baca citra, label lux, dan metadata kelompok setiap bingkai."""
    manifest.baca()

    folder = _folder_sesi()
    file_label = folder / "label.csv"
    file_kamera = folder / "kamera_index.csv"
    file_lingkungan = folder / "lingkungan.csv"
    folder_gambar = folder / "kamera"

    for p in (file_label, file_kamera, file_lingkungan):
        if not p.is_file():
            raise FileNotFoundError(p)

    label = pd.read_csv(file_label)
    kamera = pd.read_csv(file_kamera)
    lingkungan = pd.read_csv(file_lingkungan)

    kolom_label = {
        "no",
        "blok",
        "ulangan",
        "t_mulai_host",
        "t_selesai_host",
    }
    if not kolom_label.issubset(label.columns):
        kurang = sorted(kolom_label - set(label.columns))
        raise ValueError(f"Kolom label.csv tidak lengkap: {kurang}")

    if not {"berkas", "t_host"}.issubset(kamera.columns):
        raise ValueError(
            "kamera_index.csv wajib memiliki kolom berkas dan t_host."
        )

    if not {"t_host", "lux"}.issubset(lingkungan.columns):
        raise ValueError(
            "lingkungan.csv wajib memiliki kolom t_host dan lux."
        )

    # Pastikan kolom waktu dan kelompok bernilai numerik.
    kolom_angka_label = [
        "no",
        "blok",
        "ulangan",
        "t_mulai_host",
        "t_selesai_host",
    ]
    for kolom in kolom_angka_label:
        label[kolom] = pd.to_numeric(label[kolom], errors="coerce")

    kamera["t_host"] = pd.to_numeric(kamera["t_host"], errors="coerce")
    lingkungan["t_host"] = pd.to_numeric(
        lingkungan["t_host"], errors="coerce"
    )
    lingkungan["lux"] = pd.to_numeric(
        lingkungan["lux"], errors="coerce"
    )

    label = label.dropna(subset=kolom_angka_label).copy()
    kamera = kamera.dropna(subset=["berkas", "t_host"]).copy()
    lingkungan = lingkungan.dropna(subset=["t_host", "lux"]).copy()

    # np.interp memerlukan waktu yang terurut dan unik.
    lingkungan = (
        lingkungan.groupby("t_host", as_index=False)["lux"]
        .mean()
        .sort_values("t_host")
    )
    waktu_lux = lingkungan["t_host"].to_numpy(dtype=np.float64)
    nilai_lux = lingkungan["lux"].to_numpy(dtype=np.float64)

    if len(waktu_lux) < 2:
        raise ValueError("Pembacaan lux valid kurang dari dua titik.")

    X = []
    y = []
    blok_sampel = []
    ulangan_sampel = []
    kondisi_sampel = []
    nama_gambar_terpakai = set()
    jumlah_per_kondisi: dict[int, int] = {}

    for _, kondisi in label.iterrows():
        no_kondisi = int(kondisi["no"])
        blok = int(kondisi["blok"])
        ulangan = int(kondisi["ulangan"])

        # Buang satu detik pertama setiap kondisi.
        awal = float(kondisi["t_mulai_host"]) + 1.0
        akhir = float(kondisi["t_selesai_host"])

        cocok = kamera.loc[
            (kamera["t_host"] >= awal)
            & (kamera["t_host"] <= akhir)
        ]
        jumlah_per_kondisi[no_kondisi] = len(cocok)

        for _, baris_kamera in cocok.iterrows():
            nama = str(baris_kamera["berkas"])
            waktu_bingkai = float(baris_kamera["t_host"])

            if nama in nama_gambar_terpakai:
                raise ValueError(
                    f"Gambar dipasangkan lebih dari sekali: {nama}"
                )

            if waktu_bingkai < waktu_lux[0] or waktu_bingkai > waktu_lux[-1]:
                raise ValueError(
                    f"Waktu bingkai {waktu_bingkai} "
                    "tidak tercakup oleh data lux."
                )

            path_gambar = folder_gambar / nama
            if not path_gambar.is_file():
                raise FileNotFoundError(path_gambar)

            with Image.open(path_gambar) as gambar:
                gambar = gambar.convert("RGB")
                lebar, tinggi = gambar.size
                kiri, atas, kanan, bawah = CROP_BOX

                if not (
                    0 <= kiri < kanan <= lebar
                    and 0 <= atas < bawah <= tinggi
                ):
                    raise ValueError(
                        f"CROP_BOX {CROP_BOX} di luar ukuran "
                        f"gambar {(lebar, tinggi)}."
                    )

                # Crop dilakukan sebelum citra diubah ukurannya.
                gambar = gambar.crop(CROP_BOX)
                gambar = gambar.resize(
                    UKURAN_CITRA,
                    resample=Image.Resampling.BILINEAR,
                )
                citra = np.asarray(gambar, dtype=np.float32) / 255.0

            # Interpolasi lux BH1750 ke waktu pengambilan bingkai.
            target_lux = float(
                np.interp(waktu_bingkai, waktu_lux, nilai_lux)
            )

            X.append(citra)
            y.append(target_lux)
            blok_sampel.append(blok)
            ulangan_sampel.append(ulangan)
            kondisi_sampel.append(no_kondisi)
            nama_gambar_terpakai.add(nama)

    if not X:
        raise ValueError(
            f"Tidak ada gambar yang berhasil dipasangkan dari {folder}."
        )

    hasil = {
        "X": np.stack(X).astype(np.float32),
        "y": np.asarray(y, dtype=np.float32),
        "blok": np.asarray(blok_sampel, dtype=np.int64),
        "ulangan": np.asarray(ulangan_sampel, dtype=np.int64),
        "kondisi": np.asarray(kondisi_sampel, dtype=np.int64),
    }

    print(f"Folder sesi: {folder}")
    print(f"Jumlah bingkai terpakai: {len(hasil['X'])}")
    print(f"Bentuk citra sebelum normalisasi: {hasil['X'].shape}")
    print(f"Blok ditemukan: {sorted(np.unique(hasil['blok']).tolist())}")
    print(
        "Bingkai per kondisi (min/median/maks):",
        min(jumlah_per_kondisi.values()),
        int(np.median(list(jumlah_per_kondisi.values()))),
        max(jumlah_per_kondisi.values()),
    )

    return hasil


def bagian() -> dict[str, np.ndarray | list[int]]:
    """Buat split serta periksa kebocoran kondisi dan blok."""
    c = _muat_seluruh_data()

    blok = c["blok"]
    ulangan = c["ulangan"]
    kondisi = c["kondisi"]

    blok_tersedia = sorted(np.unique(blok).tolist())
    if BLOK_UJI not in blok_tersedia:
        raise ValueError(
            f"Blok uji {BLOK_UJI} tidak ditemukan. "
            f"Blok tersedia: {blok_tersedia}"
        )

    mask_uji = blok == BLOK_UJI

    ulangan_latih = np.array(
        sorted(np.unique(ulangan[~mask_uji]).tolist()),
        dtype=np.int64,
    )
    if len(ulangan_latih) < 2:
        raise ValueError(
            "Sesi harus memiliki minimal dua ulangan di blok latih "
            "agar latih dan validasi sama-sama terisi."
        )

    # Pemilihan ulangan validasi deterministik dengan seed split bersama.
    _, indeks_val = split.indeks(
        len(ulangan_latih),
        porsi_val=PORSI_VALIDASI_ULANGAN,
        seed=split.SEED_SPLIT,
    )
    ulangan_val = sorted(ulangan_latih[indeks_val].tolist())

    mask_val = (~mask_uji) & np.isin(ulangan, ulangan_val)
    mask_latih = ~(mask_uji | mask_val)

    if not mask_latih.any() or not mask_val.any() or not mask_uji.any():
        raise ValueError("Subset latih, validasi, atau uji kosong.")

    # Latih dan validasi harus memiliki kondisi berbeda.
    kondisi_latih = set(kondisi[mask_latih].tolist())
    kondisi_val = set(kondisi[mask_val].tolist())

    # Blok uji harus terpisah dari latih dan validasi.
    blok_latih_val = set(blok[mask_latih | mask_val].tolist())
    blok_uji = set(blok[mask_uji].tolist())

    irisan_kondisi = kondisi_latih & kondisi_val
    irisan_blok_uji = blok_latih_val & blok_uji

    if irisan_kondisi:
        raise AssertionError(
            "Kondisi bocor antara latih dan validasi: "
            f"{sorted(irisan_kondisi)}"
        )

    if irisan_blok_uji:
        raise AssertionError(
            "Blok uji bocor ke latih/validasi: "
            f"{sorted(irisan_blok_uji)}"
        )

    print(f"Blok uji: {sorted(blok_uji)}")
    print(f"Ulangan validasi: {ulangan_val}")
    print(
        "Jumlah sampel latih/validasi/uji:",
        int(mask_latih.sum()),
        int(mask_val.sum()),
        int(mask_uji.sum()),
    )
    print(f"Irisan kondisi latih-validasi: {len(irisan_kondisi)}")
    print(
        "Irisan blok latih+validasi dengan uji:",
        len(irisan_blok_uji),
    )

    return {
        **c,
        "latih": mask_latih,
        "val": mask_val,
        "uji": mask_uji,
        "ulangan_val": ulangan_val,
    }


def muat():
    """
    Kembalikan X/y latih, validasi, dan uji.

    X berbentuk NHWC [N, 224, 224, 3]; y dalam satuan lux.
    Statistik normalisasi hanya dihitung dari citra latih.
    """
    if os.environ.get("LUXVISION_DATASET", "").lower() == "dummy":
        from src.protokol import data_dummy
        return data_dummy.muat()

    b = bagian()

    X = np.asarray(b["X"], dtype=np.float32)
    y = np.asarray(b["y"], dtype=np.float32)
    mask_latih = np.asarray(b["latih"], dtype=bool)
    mask_val = np.asarray(b["val"], dtype=bool)
    mask_uji = np.asarray(b["uji"], dtype=bool)

    # Akumulator float64 mengurangi galat saat menghitung statistik
    # dari jutaan nilai piksel. Tensor keluaran tetap float32.
    X_latih_raw = X[mask_latih]
    rata = X_latih_raw.mean(
        axis=(0, 1, 2),
        dtype=np.float64,
        keepdims=True,
    )
    simpangan = X_latih_raw.std(
        axis=(0, 1, 2),
        dtype=np.float64,
        keepdims=True,
    )
    del X_latih_raw

    simpangan = np.where(simpangan < 1e-6, 1.0, simpangan)

    # Gunakan statistik latih yang sama untuk semua subset.
    X = (
        (X - rata.astype(np.float32))
        / simpangan.astype(np.float32)
    ).astype(np.float32)

    X_latih, y_latih = X[mask_latih], y[mask_latih]
    X_val, y_val = X[mask_val], y[mask_val]
    X_uji, y_uji = X[mask_uji], y[mask_uji]

    print(
        "Bentuk akhir X latih/validasi/uji:",
        X_latih.shape,
        X_val.shape,
        X_uji.shape,
    )
    print(
        "Bentuk akhir y latih/validasi/uji:",
        y_latih.shape,
        y_val.shape,
        y_uji.shape,
    )

    return X_latih, y_latih, X_val, y_val, X_uji, y_uji


if __name__ == "__main__":
    X_latih, _, _, _, _, _ = muat()
    print(
        "Rata-rata kanal latih setelah normalisasi:",
        X_latih.mean(axis=(0, 1, 2), dtype=np.float64),
    )
    print(
        "Simpangan baku kanal latih setelah normalisasi:",
        X_latih.std(axis=(0, 1, 2), dtype=np.float64),
    )