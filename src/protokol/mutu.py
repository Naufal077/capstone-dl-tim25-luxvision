"""Pemeriksaan mutu data primer meja Tim 25 (lux BH1750 & kecerahan citra per keadaan)."""
from __future__ import annotations

import numpy as np

from src.common import manifest
from src.protokol import data


def main() -> None:
    b = data.bagian()
    X = np.asarray(b["X"], dtype=np.float32)
    y = np.asarray(b["y"], dtype=np.float32)
    blok = np.asarray(b["blok"], dtype=np.int64)
    lf = np.asarray(b.get("lampu_fisik", np.full(len(y), -1)), dtype=np.int64)

    nama_blok = {
        1: "Blok 1 (lampu ruang mati)",
        2: "Blok 2 (jendela/tirai terbuka - UJI)",
        3: "Blok 3 (lampu ruang menyala)",
    }

    baris = [
        "# Pemeriksaan Mutu Data Primer — Tim 25 (LUXVISION)",
        "",
        f"- Jumlah bingkai valid: **{len(X)}** (`{X.shape}`)",
        f"- Rentang lux keseluruhan: **{y.min():.2f} – {y.max():.2f} lux** (rerata `{y.mean():.2f}` lux)",
        f"- Koreksi perintah relay lampu terbalik: **{b.get('lampu_terbalik', False)}**",
        "",
        "| Blok Cahaya Ruang | Lampu Meja Fisik | Jumlah Bingkai | Rerata Lux (BH1750) | SD Lux | Rerata Kecerahan Piksel (0–255) |",
        "|---|---|---:|---:|---:|---:|",
    ]

    kecerahan_255 = X.mean(axis=(1, 2, 3)) * 255.0
    for id_blok in sorted(np.unique(blok).tolist()):
        for status_lf, label_lf in ((0, "Mati (0)"), (255, "Menyala (255)")):
            m = (blok == id_blok) & (lf == status_lf)
            if not np.any(m):
                continue
            baris.append(
                f"| {nama_blok.get(id_blok, str(id_blok))} | {label_lf} | {int(m.sum())} "
                f"| {float(y[m].mean()):.2f} | {float(y[m].std()):.2f} "
                f"| {float(kecerahan_255[m].mean()):.2f} |"
            )

    teks = "\n".join(baris) + "\n"
    out = manifest.AKAR / "reports" / "mutu-data.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(teks, encoding="utf-8")
    print(teks)
    print(f"Laporan mutu tersimpan di: {out.relative_to(manifest.AKAR)}")


if __name__ == "__main__":
    main()
