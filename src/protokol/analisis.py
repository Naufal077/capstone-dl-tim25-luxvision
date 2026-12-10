"""Analisis galat validasi (MAE lux) per blok cahaya ruang dan keadaan lampu meja fisik."""
from __future__ import annotations

import numpy as np

from src.common import manifest
from src.protokol import data


def main() -> None:
    b = data.bagian()
    mask_val = np.asarray(b["val"], dtype=bool)
    y_val = np.asarray(b["y"], dtype=np.float64)[mask_val]
    blok_val = np.asarray(b["blok"], dtype=np.int64)[mask_val]
    lf_val = np.asarray(b.get("lampu_fisik", np.full(len(b["y"]), -1)), dtype=np.int64)[mask_val]

    kandidat = [
        ("Baseline Ridge", manifest.AKAR / "results" / "baseline_luxvision" / "pred_val.npy"),
        ("AE (123450002)", manifest.AKAR / "results" / "123450002" / "pred_val.npy"),
        ("CNN (123450052)", manifest.AKAR / "results" / "123450052" / "pred_val.npy"),
        ("TL (123450113)", manifest.AKAR / "results" / "123450113" / "pred_val.npy"),
    ]
    pred_map: dict[str, np.ndarray] = {}
    for nama, jalur in kandidat:
        if jalur.is_file():
            arr = np.load(jalur).astype(np.float64).ravel()
            if len(arr) == len(y_val):
                pred_map[nama] = arr

    nama_blok = {1: "Blok 1 (lampu ruang mati)", 3: "Blok 3 (lampu ruang menyala)"}
    kolom_model = list(pred_map.keys())
    header = "| Keadaan Validasi | n | " + " | ".join(kolom_model) + " |"
    pemisah = "|---|---:|" + "|".join(["---:"] * len(kolom_model)) + "|"

    baris = [
        "# Analisis Galat Validasi per Keadaan Cahaya — Tim 25 (LUXVISION)",
        "",
        "Satuan tabel adalah **Val MAE (lux)** pada 96 bingkai validasi (Blok Uji 2 tidak disentuh).",
        "",
        header,
        pemisah,
    ]

    for id_blok in sorted(np.unique(blok_val).tolist()):
        for status_lf, label_lf in ((0, "Lampu meja mati"), (255, "Lampu meja menyala")):
            m = (blok_val == id_blok) & (lf_val == status_lf)
            if not np.any(m):
                continue
            sel = [f"{float(np.abs(pred_map[k][m] - y_val[m]).mean()):.4f}" for k in kolom_model]
            baris.append(
                f"| {nama_blok.get(id_blok, f'Blok {id_blok}')} · {label_lf} | {int(m.sum())} | "
                + " | ".join(sel)
                + " |"
            )

    sel_all = [f"**{float(np.abs(pred_map[k] - y_val).mean()):.4f}**" for k in kolom_model]
    baris.append(f"| **Semua Validasi** | **{len(y_val)}** | " + " | ".join(sel_all) + " |")

    teks = "\n".join(baris) + "\n"
    out = manifest.AKAR / "reports" / "kesalahan.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(teks, encoding="utf-8")
    print(teks)
    print(f"Analisis galat tersimpan di: {out.relative_to(manifest.AKAR)}")


if __name__ == "__main__":
    main()
