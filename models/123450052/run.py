"""CNN regresi spasial (Sprint 2) untuk memperkirakan lux dari citra RGB 224 x 224.

Contoh pemakaian dari akar repositori:
    python models/123450052/run.py --ablation --seed 1
    python models/123450052/run.py --seed 1
    python models/123450052/run.py --seed 2
    python models/123450052/run.py --seed 3
"""
from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

NIM = Path(__file__).resolve().parent.name
MODEL = "cnn"
BATCH_SIZE = 16
EPOCHS_DEFAULT = 35
LR_DEFAULT = 2e-3
WEIGHT_DECAY_DEFAULT = 1e-3


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """MAPE persen; abaikan target nol agar pembagian terdefinisi."""
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    mask = np.abs(y_true) > 1e-8
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def siapkan_citra(
    X_train: np.ndarray,
    X_val: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Validasi NHWC RGB 224x224, ubah ke NCHW, normalisasi dari data latih."""
    def ubah(X: np.ndarray, nama: str) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 4 or X.shape[1:3] != (224, 224) or X.shape[3] != 3:
            raise ValueError(
                f"{nama} harus berbentuk (N, 224, 224, 3), ditemukan {X.shape}."
            )
        if not np.isfinite(X).all():
            raise ValueError(f"{nama} mengandung NaN atau nilai tak hingga.")
        return np.transpose(X, (0, 3, 1, 2))

    Xtr = ubah(X_train, "X_train")
    Xva = ubah(X_val, "X_val")
    mean = Xtr.mean(axis=(0, 2, 3), keepdims=True)
    std = Xtr.std(axis=(0, 2, 3), keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return ((Xtr - mean) / std).astype(np.float32), ((Xva - mean) / std).astype(np.float32)


def buat_model(
    jumlah_kanal: int = 3,
    pool_grid: int = 4,
    dropout: float = 0.2,
    use_bn: bool = True,
):
    import torch
    from torch import nn

    class SpatialLuxCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()

            def blok_konv(c_in: int, c_out: int, stride: int = 1, pool: bool = True):
                layers: list[nn.Module] = [
                    nn.Conv2d(
                        c_in,
                        c_out,
                        kernel_size=3,
                        stride=stride,
                        padding=1,
                        bias=not use_bn,
                    )
                ]
                if use_bn:
                    layers.append(nn.BatchNorm2d(c_out))
                layers.append(nn.ReLU(inplace=True))
                if pool:
                    layers.append(nn.MaxPool2d(2))
                return nn.Sequential(*layers)

            self.backbone = nn.Sequential(
                blok_konv(jumlah_kanal, 16, stride=2, pool=True),  # 224 -> 56
                blok_konv(16, 32, stride=1, pool=True),            # 56 -> 28
                blok_konv(32, 64, stride=1, pool=False),           # 28 -> 28
                nn.AdaptiveAvgPool2d((pool_grid, pool_grid)),
                nn.Flatten(),
                nn.Dropout(p=dropout),
                nn.Linear(64 * pool_grid * pool_grid, 32),
                nn.ReLU(inplace=True),
                nn.Linear(32, 1),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.backbone(x).squeeze(1)

    return SpatialLuxCNN()


def ukur_model_dan_latensi(model, x_contoh_nchw: np.ndarray, device_name: str) -> tuple[float, float, float]:
    """Kembalikan (raw_fp32_kb, state_dict_kb, latensi_ms_per_citra)."""
    import torch

    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    state_kb = len(buf.getvalue()) / 1024.0
    raw_kb = (
        sum(t.numel() * t.element_size() for t in (*model.parameters(), *model.buffers()))
        / 1024.0
    )

    device = torch.device(device_name)
    model.eval()
    x1 = torch.from_numpy(x_contoh_nchw[:1]).to(device)
    with torch.no_grad():
        for _ in range(10):
            _ = model(x1)
        t0 = time.perf_counter()
        ulang = 100
        for _ in range(ulang):
            _ = model(x1)
        lat_ms = (time.perf_counter() - t0) * 1000.0 / ulang
    return raw_kb, state_kb, lat_ms


def latih_satu(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xva: np.ndarray,
    seed: int,
    epochs: int,
    device_name: str,
    pool_grid: int = 4,
    dropout: float = 0.2,
    use_bn: bool = True,
    lr: float = LR_DEFAULT,
    cetak_epoch: bool = True,
):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    mean_target = float(ytr.mean())
    std_target = float(ytr.std())
    if not np.isfinite(std_target) or std_target < 1e-8:
        raise ValueError("Simpangan baku target latih tidak valid.")
    ytr_norm = ((ytr - mean_target) / std_target).astype(np.float32)

    device = torch.device(device_name)
    train_ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr_norm))
    loader = DataLoader(
        train_ds,
        batch_size=min(BATCH_SIZE, len(train_ds)),
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=0,
    )

    model = buat_model(
        jumlah_kanal=Xtr.shape[1],
        pool_grid=pool_grid,
        dropout=dropout,
        use_bn=use_bn,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY_DEFAULT
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = torch.nn.SmoothL1Loss(beta=0.5)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_count = 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(yb)
            total_count += len(yb)
        scheduler.step()
        if cetak_epoch and ((epoch + 1) % 5 == 0 or epoch == 0 or epoch + 1 == epochs):
            print(f"Epoch {epoch + 1:02d}/{epochs} | SmoothL1={total_loss / total_count:.4f}")

    model.eval()
    with torch.no_grad():
        x_val_tensor = torch.from_numpy(Xva).to(device)
        pred_val_norm = model(x_val_tensor).cpu().numpy().astype(np.float32).reshape(-1)
    pred_val = (pred_val_norm * std_target + mean_target).astype(np.float32)
    return pred_val, model


def muat_dan_validasi_data():
    from src.protokol import data

    Xtr_raw, ytr, Xva_raw, yva, Xte, yte = data.muat()
    if (Xte is None) != (yte is None):
        raise ValueError("Loader harus menyediakan X_test dan y_test bersamaan, atau keduanya None.")
    if Xte is not None:
        print("Info: loader menyediakan data uji; tidak digunakan di Sprint 2 (tanpa --final).")
    if len(Xtr_raw) == 0 or len(Xva_raw) == 0:
        raise ValueError("Subset latih dan validasi harus berisi citra.")
    if ytr is None or yva is None:
        raise ValueError("Label latih dan validasi harus tersedia.")

    ytr = np.asarray(ytr, dtype=np.float32).reshape(-1)
    yva = np.asarray(yva, dtype=np.float32).reshape(-1)
    if len(ytr) != len(Xtr_raw) or len(yva) != len(Xva_raw):
        raise ValueError("Jumlah citra dan label tidak sama.")
    if not np.isfinite(ytr).all() or not np.isfinite(yva).all():
        raise ValueError("Label mengandung NaN atau nilai tak hingga.")

    Xtr_nchw, Xva_nchw = siapkan_citra(Xtr_raw, Xva_raw)
    return Xtr_raw, Xva_raw, Xtr_nchw, ytr, Xva_nchw, yva


def jalankan_ablation(seed: int, epochs: int, device_name: str) -> None:
    """Jalankan studi ablation Sprint 2 tanpa menimpa results/<nim>/metrics.json."""
    from src.common import baseline_luxvision, evaluate

    Xtr_raw, Xva_raw, Xtr_nchw, ytr, Xva_nchw, yva = muat_dan_validasi_data()

    def baris(nama: str, pred: np.ndarray, ekstra: str = "") -> None:
        m = evaluate.metrik_regresi(yva, pred)
        mp = mape(yva, pred)
        print(
            f"| {nama} | {m['mae']:.4f} | {m['rmse']:.4f} | {m['r2']:.4f} | {mp:.4f}% | {ekstra} |"
        )

    print("\n=== ABLATION SPRINT 2 (1 SEED, TANPA MENYENTUH TEST SET) ===")
    print("| Varian | Val MAE (lux) | Val RMSE | Val R² | Val MAPE | Ukuran / Latensi / Catatan |")
    print("|---|---:|---:|---:|---:|---|")

    # K0a: 1 angka kecerahan rata-rata
    f1_tr, f1_va = baseline_luxvision._standar(
        Xtr_raw.mean(axis=(1, 2, 3)).reshape(-1, 1),
        Xva_raw.mean(axis=(1, 2, 3)).reshape(-1, 1),
    )
    baris("K0a: Ridge Kecerahan Rata-rata (1 fitur)", baseline_luxvision.ridge(f1_tr, ytr, f1_va), "1 skalar global")

    # K0b: 3 angka mean RGB
    f3_tr, f3_va = baseline_luxvision._standar(
        Xtr_raw.mean(axis=(1, 2)),
        Xva_raw.mean(axis=(1, 2)),
    )
    baris("K0b: Ridge Mean RGB (3 fitur)", baseline_luxvision.ridge(f3_tr, ytr, f3_va), "3 rata-rata kanal")

    # Non-DL 6 angka: mean + std RGB
    f6_tr, f6_va = baseline_luxvision._standar(
        np.hstack([Xtr_raw.mean(axis=(1, 2)), Xtr_raw.std(axis=(1, 2))]),
        np.hstack([Xva_raw.mean(axis=(1, 2)), Xva_raw.std(axis=(1, 2))]),
    )
    baris("K0c: Ridge 6 Statistik RGB (mean+std)", baseline_luxvision.ridge(f6_tr, ytr, f6_va), "6 fitur non-spasial")

    # M0 / K1-Ridge: piksel penuh starter
    fp_tr, fp_va = baseline_luxvision._standar(
        baseline_luxvision._rata(Xtr_raw),
        baseline_luxvision._rata(Xva_raw),
    )
    pred_m0 = baseline_luxvision.ridge(fp_tr, ytr, fp_va)
    ridge_kb = (fp_tr.shape[1] + 1) * 4 / 1024.0
    w_dummy = np.zeros(fp_tr.shape[1], dtype=np.float32)
    mu_f = baseline_luxvision._rata(Xtr_raw).mean(0)
    sd_f = baseline_luxvision._rata(Xtr_raw).std(0) + 1e-6
    t0 = time.perf_counter()
    for _ in range(50):
        _ = ((Xva_raw[0].reshape(-1) - mu_f) / sd_f) @ w_dummy
    ridge_ms = (time.perf_counter() - t0) * 1000.0 / 50.0
    baris("M0 / K1-Ridge: Ridge Piksel Penuh", pred_m0, f"{ridge_kb:.2f} KB, {ridge_ms:.2f} ms/citra")

    # Variasi internal CNN
    varian_cnn = [
        ("M1 / K1-CNN: SpatialLuxCNN 4x4 ( Penuh )", dict(pool_grid=4, dropout=0.2, use_bn=True)),
        ("CNN Ablation: GlobalAvgPool 1x1", dict(pool_grid=1, dropout=0.2, use_bn=True)),
        ("CNN Ablation: Tanpa Dropout (p=0.0)", dict(pool_grid=4, dropout=0.0, use_bn=True)),
        ("CNN Ablation: Tanpa BatchNorm", dict(pool_grid=4, dropout=0.2, use_bn=False)),
    ]
    for nama, kw in varian_cnn:
        t_start = time.perf_counter()
        pred_c, mdl_c = latih_satu(
            Xtr_nchw, ytr, Xva_nchw, seed=seed, epochs=epochs, device_name=device_name, cetak_epoch=False, **kw
        )
        dur = time.perf_counter() - t_start
        raw_kb, _, lat_ms = ukur_model_dan_latensi(mdl_c, Xva_nchw, device_name)
        baris(nama, pred_c, f"{raw_kb:.2f} KB, {lat_ms:.2f} ms/citra (latih {dur:.1f}s)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=EPOCHS_DEFAULT)
    parser.add_argument("--fold", type=int, choices=(1, 2, 3), default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--perangkat", default=None, help="Nama perangkat untuk metrics.json")
    parser.add_argument("--ablation", action="store_true", help="Jalankan tabel ablation (1 seed)")
    parser.add_argument("--final", action="store_true", help="Ditolak di Sprint 2: jangan sentuh test set.")
    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs harus minimal 1.")
    if args.final:
        parser.error("Jangan menjalankan --final (data uji) di Sprint 2 sesuai instruksi protokol.")
    # PENTING: setel LUXVISION_FOLD sebelum mengimpor src.protokol.data
    if args.fold is not None:
        os.environ["LUXVISION_FOLD"] = str(args.fold)

    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda diminta, tetapi CUDA tidak tersedia.")
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    nama_perangkat = args.perangkat or (
        torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    )

    blok_uji = os.environ.get("LUXVISION_FOLD", "2")
    print(f"Model: {MODEL} | seed: {args.seed} | blok_uji (fold): {blok_uji}")
    print(f"Device: {device} ({nama_perangkat})")

    if args.ablation:
        jalankan_ablation(args.seed, args.epochs, device)
        return

    t0 = time.time()
    _, _, Xtr_nchw, ytr, Xva_nchw, y_val = muat_dan_validasi_data()
    pred_val, model = latih_satu(Xtr_nchw, ytr, Xva_nchw, args.seed, args.epochs, device)
    durasi = time.time() - t0

    raw_kb, state_kb, lat_ms = ukur_model_dan_latensi(model, Xva_nchw, device)
    val_mape = mape(y_val, pred_val)

    if len(pred_val) != len(y_val):
        raise ValueError("Panjang prediksi validasi tidak sama dengan label validasi.")

    output = ROOT / "results" / NIM
    output.mkdir(parents=True, exist_ok=True)
    pred_path = output / "pred_val.npy"
    np.save(pred_path, pred_val)

    cmd = [
        sys.executable, "-m", "src.common.evaluate",
        "--nim", NIM,
        "--model", MODEL,
        "--seed", str(args.seed),
        "--pred-val", str(pred_path),
        "--durasi", f"{durasi:.2f}",
        "--perangkat", nama_perangkat,
        "--out", str(output / "metrics.json"),
    ]
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    subprocess.run(cmd, check=True, cwd=ROOT, env=env)

    metrics_path = output / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["metrik"]["val_mape"] = round(float(val_mape), 6)
    metrics_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"val_mape: {val_mape:.6f}% | ukuran_fp32: {raw_kb:.2f} KB "
        f"(state_dict {state_kb:.2f} KB) | latensi: {lat_ms:.3f} ms/citra"
    )
    print(f"Prediksi tersimpan di {pred_path}")


if __name__ == "__main__":
    main()