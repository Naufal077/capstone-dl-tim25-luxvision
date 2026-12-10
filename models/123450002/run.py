from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

from src.protokol import data

NIM = Path(__file__).resolve().parent.name
JALUR = "ae"


def ke_tensor(X):
    import torch

    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 4 and X.shape[-1] == 3:
        X = X.transpose(0, 3, 1, 2)
    if X.ndim != 4 or X.shape[1] != 3:
        raise ValueError(f"Bentuk citra tidak sesuai: {X.shape}")
    t = torch.tensor(X, dtype=torch.float32)
    if t.shape[2:] != (224, 224):
        t = torch.nn.functional.interpolate(
            t, size=(224, 224), mode="bilinear", align_corners=False
        )
    return t


def hitung_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    denom = np.maximum(np.abs(y_true), 1.0)
    return float(np.mean(np.abs(y_true - y_pred) / denom) * 100.0)


def buat_model(latent_dim: int, dropout_rate: float):
    import torch.nn as nn

    class AutoencoderLux(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Conv2d(3, 32, 4, stride=2, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.Conv2d(32, 64, 4, stride=2, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.Conv2d(64, 128, 4, stride=2, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Dropout(dropout_rate),
                nn.Linear(128, latent_dim),
                nn.ReLU(),
            )
            self.regression = nn.Linear(latent_dim, 1)
            self.decoder_input = nn.Linear(latent_dim, 64 * 7 * 7)
            self.decoder = nn.Sequential(
                nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),  # 14x14
                nn.ReLU(),
                nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),  # 28x28
                nn.ReLU(),
                nn.ConvTranspose2d(16, 3, 4, stride=2, padding=1),   # 56x56
                nn.Sigmoid(),
            )

        def forward(self, x):
            fitur = self.encoder(x)
            prediksi = self.regression(fitur)
            hasil_decoder = self.decoder_input(fitur).reshape(-1, 64, 7, 7)
            rekonstruksi = self.decoder(hasil_decoder)
            return prediksi, rekonstruksi

    return AutoencoderLux()


def ekspor_dan_ukur_onnx(model, out_dir: Path):
    import torch

    model.eval()
    onnx_path = out_dir / "ae_luxvision.onnx"
    dummy_input = torch.randn(1, 3, 224, 224, dtype=torch.float32)

    try:
        torch.onnx.export(
            model,
            dummy_input,
            str(onnx_path),
            export_params=True,
            opset_version=14,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["lux_pred", "rekonstruksi"],
            dynamic_axes={"input": {0: "batch"}, "lux_pred": {0: "batch"}},
        )
        ukuran_kb = round(onnx_path.stat().st_size / 1024.0, 2)
    except Exception as err:
        print(f"Peringatan ekspor ONNX: {err}", flush=True)
        ukuran_kb = None

    with torch.no_grad():
        for _ in range(5):
            _ = model(dummy_input)
        n_uji = 30
        t_mulai = time.perf_counter()
        for _ in range(n_uji):
            _ = model(dummy_input)
        latensi_ms = round(((time.perf_counter() - t_mulai) / n_uji) * 1000.0, 3)

    return ukuran_kb, latensi_ms


def latih_dan_prediksi(
    seed: int,
    final: bool,
    use_log: bool = True,
    latent_dim: int = 64,
    dropout_rate: float = 0.2,
    recon_weight: float = 0.1,
):
    import torch
    import torch.nn.functional as F

    np.random.seed(seed)
    torch.manual_seed(seed)

    Xtr, ytr, Xva, yva, Xte, yte = data.muat()
    X_train = ke_tensor(Xtr)
    X_val = ke_tensor(Xva)
    X_train_target = F.interpolate(X_train, size=(56, 56), mode="bilinear", align_corners=False)

    y_train_raw = np.asarray(ytr, dtype=np.float32).reshape(-1, 1)
    y_val_raw = np.asarray(yva, dtype=np.float32).reshape(-1)

    if use_log:
        y_train_t = torch.tensor(np.log1p(np.maximum(y_train_raw, 0.0)))
    else:
        y_train_t = torch.tensor(y_train_raw)

    mean_y = y_train_t.mean()
    std_y = y_train_t.std().clamp(min=1e-6)
    y_train_norm = (y_train_t - mean_y) / std_y

    model = buat_model(latent_dim=latent_dim, dropout_rate=dropout_rate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    epochs = 25
    batch_size = min(32, len(X_train))
    if batch_size < 1:
        raise ValueError("Data training kosong.")

    model.train()
    for epoch in range(epochs):
        urutan = torch.randperm(len(X_train))
        for i in range(0, len(X_train), batch_size):
            idx = urutan[i : i + batch_size]
            xb = X_train[idx]
            xt = X_train_target[idx]
            yb = y_train_norm[idx]

            optimizer.zero_grad()
            pred, rekonstruksi = model(xb)
            loss_regresi = F.smooth_l1_loss(pred, yb)
            loss_rekonstruksi = F.mse_loss(rekonstruksi, xt)
            loss = loss_regresi + recon_weight * loss_rekonstruksi
            loss.backward()
            optimizer.step()

        if (epoch + 1) % 5 == 0:
            print(f"  [Seed {seed}] Epoch {epoch+1}/{epochs} - loss: {loss.item():.4f}", flush=True)

    model.eval()
    with torch.no_grad():
        pred_val_norm, _ = model(X_val)
        pred_val_scale = (pred_val_norm * std_y + mean_y).numpy().reshape(-1)
        if use_log:
            pred_val = np.maximum(np.expm1(pred_val_scale), 0.0)
        else:
            pred_val = np.maximum(pred_val_scale, 0.0)

        pred_test = None
        if final and Xte is not None:
            X_test = ke_tensor(Xte)
            pred_test_norm, _ = model(X_test)
            pred_test_scale = (pred_test_norm * std_y + mean_y).numpy().reshape(-1)
            if use_log:
                pred_test = np.maximum(np.expm1(pred_test_scale), 0.0)
            else:
                pred_test = np.maximum(pred_test_scale, 0.0)

    return model, pred_val, pred_test, y_val_raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--latent-dim", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--recon-weight", type=float, default=0.1)
    ap.add_argument("--ablation", action="store_true")
    a = ap.parse_args()

    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)

    if a.ablation:
        variasi = [
            {"nama": "A0_baseline_linear_lat64", "use_log": False, "latent_dim": 64, "dropout": 0.0, "recon_weight": 0.1},
            {"nama": "A1_log_target_lat64_drop02", "use_log": True, "latent_dim": 64, "dropout": 0.2, "recon_weight": 0.1},
            {"nama": "A2_log_target_lat32_drop02", "use_log": True, "latent_dim": 32, "dropout": 0.2, "recon_weight": 0.1},
            {"nama": "A3_log_target_lat64_norecon", "use_log": True, "latent_dim": 64, "dropout": 0.2, "recon_weight": 0.0},
        ]
        ringkasan = []
        for v in variasi:
            t_v = time.time()
            _, p_val, _, y_val_raw = latih_dan_prediksi(
                seed=a.seed,
                final=False,
                use_log=v["use_log"],
                latent_dim=v["latent_dim"],
                dropout_rate=v["dropout"],
                recon_weight=v["recon_weight"],
            )
            mae = float(np.mean(np.abs(y_val_raw - p_val)))
            mape = hitung_mape(y_val_raw, p_val)
            rmse = float(np.sqrt(np.mean((y_val_raw - p_val) ** 2)))
            ringkasan.append({
                "variasi": v["nama"],
                "use_log": v["use_log"],
                "latent_dim": v["latent_dim"],
                "dropout": v["dropout"],
                "recon_weight": v["recon_weight"],
                "val_mae": round(mae, 4),
                "val_mape": round(mape, 4),
                "val_rmse": round(rmse, 4),
                "durasi_detik": round(time.time() - t_v, 2),
            })
            print(f"[Ablation {v['nama']}] MAE={mae:.4f} | MAPE={mape:.2f}% | RMSE={rmse:.4f}", flush=True)

        (out / "ablation_results.json").write_text(
            json.dumps(ringkasan, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return

    t0 = time.time()
    model, pred_val, pred_test, y_val_raw = latih_dan_prediksi(
        seed=a.seed,
        final=a.final,
        use_log=not a.no_log,
        latent_dim=a.latent_dim,
        dropout_rate=a.dropout,
        recon_weight=a.recon_weight,
    )
    durasi = time.time() - t0

    file_val = out / "pred_val.npy"
    np.save(file_val, np.asarray(pred_val, dtype=np.float32))

    perintah = [
        sys.executable,
        "-m",
        "src.common.evaluate",
        "--nim", NIM,
        "--model", JALUR,
        "--seed", str(a.seed),
        "--pred-val", str(file_val),
        "--durasi", f"{durasi:.1f}",
        "--perangkat", a.perangkat,
    ]
    if pred_test is not None:
        file_test = out / "pred_test.npy"
        np.save(file_test, pred_test.astype(np.float32))
        perintah += ["--pred-test", str(file_test)]

    subprocess.run(perintah, check=True, cwd=AKAR)

    ukuran_kb, latensi_ms = ekspor_dan_ukur_onnx(model, out)
    file_metrics = out / "metrics.json"
    if file_metrics.exists():
        data_m = json.loads(file_metrics.read_text(encoding="utf-8"))
        data_m["metrik"]["val_mape"] = round(hitung_mape(y_val_raw, pred_val), 4)
        data_m["ukuran_onnx_kb"] = ukuran_kb
        data_m["latensi_ms"] = latensi_ms
        data_m["konfigurasi"] = {
            "target": "log(lux+1)" if not a.no_log else "linear",
            "latent_dim": a.latent_dim,
            "dropout": a.dropout,
            "recon_weight": a.recon_weight,
        }
        file_metrics.write_text(
            json.dumps(data_m, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()