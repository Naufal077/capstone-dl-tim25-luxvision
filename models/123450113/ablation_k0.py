from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from src.common import baseline_luxvision, manifest
from src.protokol import data

NIM = "123450113"
AKAR = manifest.AKAR


def main():
    mulai = time.time()

    # Ambil citra mentah dan split resmi tim.
    b = data.bagian()
    X = np.asarray(b["X"], dtype=np.float32)
    y = np.asarray(b["y"], dtype=np.float32)

    mask_latih = np.asarray(b["latih"], dtype=bool)
    mask_val = np.asarray(b["val"], dtype=bool)

    # Satu fitur: rata-rata seluruh piksel RGB per citra.
    fitur = X.mean(axis=(1, 2, 3), dtype=np.float64)
    Xtr = fitur[mask_latih].reshape(-1, 1).astype(np.float32)
    Xva = fitur[mask_val].reshape(-1, 1).astype(np.float32)

    # Standardisasi berdasarkan data latih saja.
    Xtr, Xva = baseline_luxvision._standar(Xtr, Xva)

    # Ridge dengan implementasi baseline bersama.
    pred = baseline_luxvision.ridge(Xtr, y[mask_latih], Xva)

    durasi = time.time() - mulai

    folder = AKAR / "results" / NIM
    folder.mkdir(parents=True, exist_ok=True)

    file_pred = folder / "ablation_k0_pred_val.npy"
    file_metrics = folder / "ablation_k0_metrics.json"
    np.save(file_pred, pred)

    subprocess.run(
        [
            sys.executable,
            "-m", "src.common.evaluate",
            "--nim", NIM,
            "--model", "ridge_mean_brightness",
            "--seed", "1",
            "--pred-val", str(file_pred),
            "--durasi", f"{durasi:.3f}",
            "--perangkat", "cpu laptop",
            "--out", str(file_metrics),
        ],
        check=True,
        cwd=AKAR,
    )


if __name__ == "__main__":
    main()
