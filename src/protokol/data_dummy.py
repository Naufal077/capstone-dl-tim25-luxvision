from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image

from src.common import manifest, split

TUGAS = "regresi"


def muat():
    """Memuat dummy LUXVISION dan membagi sampel secara deterministik."""

    manifest.baca()

    folder = manifest.AKAR / "data" / "dummy"
    folder_gambar = folder / "images"
    file_label = folder / "labels.csv"

    if not file_label.is_file():
        raise FileNotFoundError(file_label)
    if not folder_gambar.is_dir():
        raise FileNotFoundError(folder_gambar)

    df = pd.read_csv(file_label)

    if not {"filename", "lux"}.issubset(df.columns):
        raise ValueError("labels.csv harus memiliki kolom filename dan lux.")
    if df.empty:
        raise ValueError("labels.csv tidak berisi sampel.")
    if df["filename"].duplicated().any():
        raise ValueError("Ada filename duplikat pada labels.csv.")

    X, y = [], []

    for _, baris in df.iterrows():
        nama = str(baris["filename"])
        path_gambar = folder_gambar / nama

        if not path_gambar.is_file():
            raise FileNotFoundError(path_gambar)

        with Image.open(path_gambar) as gambar:
            gambar = gambar.convert("RGB").resize((224, 224))
            X.append(np.asarray(gambar, dtype=np.float32) / 255.0)

        y.append(float(baris["lux"]))

    X = np.stack(X).astype(np.float32)
    y = np.asarray(y, dtype=np.float32)

    # Pisahkan 10% untuk uji, lalu 10% dari sisanya untuk validasi.
    # Seed tetap membuat pembagian berulang kali sama.
    idx_sisa, idx_uji = split.indeks(
        len(X), porsi_val=0.1, seed=2026
    )
    idx_latih_lokal, idx_val_lokal = split.indeks(
        len(idx_sisa), porsi_val=0.1, seed=2027
    )

    idx_latih = idx_sisa[idx_latih_lokal]
    idx_val = idx_sisa[idx_val_lokal]

    nama = df["filename"].astype(str).to_numpy()
    nama_latih = set(nama[idx_latih])
    nama_val = set(nama[idx_val])
    nama_uji = set(nama[idx_uji])

    irisan_latih_val = nama_latih & nama_val
    irisan_latih_uji = nama_latih & nama_uji
    irisan_val_uji = nama_val & nama_uji

    if irisan_latih_val or irisan_latih_uji or irisan_val_uji:
        raise AssertionError("Ada filename yang bocor di antara split.")

    # Statistik normalisasi hanya dihitung dari data latih.
    rata = X[idx_latih].mean(axis=(0, 1, 2), keepdims=True)
    simpangan = X[idx_latih].std(axis=(0, 1, 2), keepdims=True)
    simpangan = np.where(simpangan < 1e-6, 1.0, simpangan)
    X = ((X - rata) / simpangan).astype(np.float32)

    X_train, y_train = X[idx_latih], y[idx_latih]
    X_val, y_val = X[idx_val], y[idx_val]
    X_test, y_test = X[idx_uji], y[idx_uji]

    print(f"Folder dummy: {folder}")
    print(f"Jumlah citra: {len(X)}")
    print(f"Bentuk citra: {X.shape}")
    print(
        "Jumlah sampel latih/validasi/uji:",
        len(idx_latih), len(idx_val), len(idx_uji),
    )
    print(
        "Irisan filename latih-validasi/uji dan validasi-uji:",
        len(irisan_latih_val),
        len(irisan_latih_uji),
        len(irisan_val_uji),
    )
    print(
        "Bentuk X latih/validasi/uji:",
        X_train.shape, X_val.shape, X_test.shape,
    )
    print(
        "Bentuk y latih/validasi/uji:",
        y_train.shape, y_val.shape, y_test.shape,
    )

    return X_train, y_train, X_val, y_val, X_test, y_test