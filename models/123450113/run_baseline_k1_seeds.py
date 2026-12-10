import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import os
import sys
import time
import subprocess
from pathlib import Path

import numpy as np

# Gunakan blok uji yang sudah ditetapkan tim.
os.environ["LUXVISION_FOLD"] = "2"

if os.environ.get("LUXVISION_DATASET", "").lower() == "dummy":
    raise RuntimeError("Jalankan eksperimen menggunakan data primer, bukan dummy.")

from src.protokol import data
from src.common import baseline_luxvision

nim = "123450113"
folder = Path("results/baseline")
folder.mkdir(parents=True, exist_ok=True)

print("Memuat data melalui protokol resmi tim...")
Xtr, ytr, Xva, yva, _, _ = data.muat()

# Representasi full pixels.
Xtr = baseline_luxvision._rata(Xtr)
Xva = baseline_luxvision._rata(Xva)

# Standardisasi hanya menggunakan statistik data latih.
Xtr, Xva = baseline_luxvision._standar(Xtr, Xva)

prediksi = []

for seed in (1, 2, 3):
    print(f"\nMenjalankan fit Ridge terpisah untuk seed {seed}...")
    mulai = time.time()

    # Ridge deterministik: setiap iterasi tetap melakukan fit baru.
    pred = baseline_luxvision.ridge(Xtr, ytr, Xva)

    durasi = time.time() - mulai
    pred = np.asarray(pred, dtype=np.float32)

    if pred.shape != yva.shape or not np.isfinite(pred).all():
        raise RuntimeError(f"Prediksi seed {seed} tidak valid.")

    file_pred = folder / f"pred_val_seed{seed}.npy"
    np.save(file_pred, pred)
    prediksi.append(pred)

    print(f"Prediksi disimpan: {file_pred}")
    print(f"Durasi fit: {durasi:.4f} detik")

# Pastikan reproduksi cocok dengan hasil K1 yang sudah ada.
file_lama = Path("results/123450113/ablation_k1_pred_val.npy")
if not file_lama.is_file():
    raise FileNotFoundError(file_lama)

pred_lama = np.load(file_lama)
selisih = [
    float(np.max(np.abs(pred - pred_lama)))
    for pred in prediksi
]

print("\nPerbandingan dengan prediksi K1 sebelumnya:")
for seed, nilai in enumerate(selisih, start=1):
    print(f"Seed {seed}: selisih maksimum = {nilai:.10f}")

if not all(np.allclose(p, pred_lama, rtol=1e-5, atol=1e-5)
           for p in prediksi):
    raise RuntimeError(
        "Prediksi baru tidak cocok dengan K1 sebelumnya. "
        "Metrik lama tidak diubah; periksa hasil perbandingan."
    )

# Evaluasi hanya pada validasi, tanpa prediksi atau evaluasi data test.
for seed in (1, 2, 3):
    print(f"\nMenghitung metrik validasi seed {seed}...")
    subprocess.run(
        [
            sys.executable, "-m", "src.common.evaluate",
            "--nim", nim,
            "--model", "baseline_ridge_full_pixels",
            "--seed", str(seed),
            "--pred-val", str(folder / f"pred_val_seed{seed}.npy"),
            "--perangkat", "cpu laptop",
            "--out", str(folder / f"metrics_seed{seed}.json"),
        ],
        check=True,
    )

print("\nSelesai. Tiga fit terpisah cocok dengan prediksi K1 sebelumnya.")
