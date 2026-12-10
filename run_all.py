
"""Integrator eksperimen LUXVISION.

Contoh:
    python run_all.py
    python run_all.py --blocks 1 --seeds 1
    python run_all.py --blocks 1 2 --seeds 1
    python run_all.py --hanya 123450113 --blocks 1 --seeds 1
    python run_all.py --tanpa-baseline --blocks 1 --seeds 1

Argumen --folds tetap tersedia sebagai alias kompatibilitas.

Hasil setiap kombinasi blok uji dan seed disimpan di:
    results/komparasi/blok_<n>/seed_<n>/<nim>/

File metrics.json dan pred_val.npy pada folder utama model
dipulihkan setelah seluruh proses selesai.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


AKAR = Path(__file__).resolve().parent
FOLDER_HASIL = AKAR / "results"
FOLDER_ARSIP = FOLDER_HASIL / "komparasi"

MODEL_DIKECUALIKAN = {"TEMPLATE"}


def jalankan(
    perintah: list[str],
    env: dict[str, str],
) -> None:
    print("\n$", " ".join(perintah), flush=True)

    subprocess.run(
        perintah,
        check=True,
        cwd=AKAR,
        env=env,
    )


def baca_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"File hasil tidak ditemukan: {path}"
        )

    hasil = json.loads(
        path.read_text(encoding="utf-8")
    )

    if not isinstance(hasil, dict) or not isinstance(
        hasil.get("metrik"), dict
    ):
        raise ValueError(
            f"Format metrics.json tidak valid: {path}"
        )

    if "val_mae" not in hasil["metrik"]:
        raise ValueError(
            f"Metrik val_mae tidak ditemukan pada {path}"
        )

    return hasil


def temukan_model(
    hanya: list[str] | None,
) -> list[Path]:
    folder_models = AKAR / "models"

    model = sorted(
        p
        for p in folder_models.iterdir()
        if p.is_dir()
        and (p / "run.py").exists()
        and p.name not in MODEL_DIKECUALIKAN
    )

    if hanya is not None:
        model = [
            p for p in model
            if p.name in hanya
        ]

        tidak_ditemukan = (
            set(hanya) - {p.name for p in model}
        )

        if tidak_ditemukan:
            raise ValueError(
                "NIM tidak ditemukan: "
                + ", ".join(sorted(tidak_ditemukan))
            )

    return model


def buat_perintah_model(
    folder_model: Path,
    seed: int,
    blok: int,
) -> list[str]:
    perintah = [
        sys.executable,
        str(folder_model / "run.py"),
        "--seed",
        str(seed),
    ]

    # Transfer Learning wajib menggunakan data primer.
    if folder_model.name == "123450113":
        perintah.append("--primer")

    # CNN masih menerima argumen --fold.
    # Nilainya merepresentasikan nomor blok uji.
    if folder_model.name == "123450052":
        perintah.extend(["--fold", str(blok)])

    return perintah


def arsipkan_hasil(
    nama: str,
    blok: int,
    seed: int,
    folder_sumber: Path,
) -> dict:
    folder_tujuan = (
        FOLDER_ARSIP
        / f"blok_{blok}"
        / f"seed_{seed}"
        / nama
    )

    folder_tujuan.mkdir(
        parents=True,
        exist_ok=True,
    )

    file_metrics = folder_sumber / "metrics.json"
    file_pred = folder_sumber / "pred_val.npy"

    hasil = baca_json(file_metrics)

    # Tambahkan identitas eksperimen.
    hasil["blok_uji"] = blok
    hasil["seed"] = seed
    hasil["model"] = hasil.get("model", nama)

    # Simpan metrics.json dengan metadata blok uji.
    (folder_tujuan / "metrics.json").write_text(
        json.dumps(
            hasil,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    if file_pred.exists():
        shutil.copy2(
            file_pred,
            folder_tujuan / "pred_val.npy",
        )

    return hasil


def simpan_laporan(
    hasil_semua: list[dict],
) -> None:
    FOLDER_ARSIP.mkdir(
        parents=True,
        exist_ok=True,
    )

    baris = [
        "# Hasil Komparasi LUXVISION",
        "",
        "Dibuat otomatis oleh `run_all.py`.",
        "",
        "| Blok Uji | Seed | NIM/Model | MAE | MAPE | RMSE | R² | Durasi (detik) | Perangkat |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---|",
    ]

    for hasil in hasil_semua:
        mt = hasil["metrik"]

        def angka(kunci: str) -> str:
            nilai = mt.get(kunci)

            return (
                "—"
                if nilai is None
                else f"{float(nilai):.6f}"
            )

        baris.append(
            f"| {hasil['blok_uji']} "
            f"| {hasil['seed']} "
            f"| {hasil.get('model', '')} "
            f"| {angka('val_mae')} "
            f"| {angka('val_mape')} "
            f"| {angka('val_rmse')} "
            f"| {angka('val_r2')} "
            f"| {hasil.get('durasi_detik', 0)} "
            f"| {hasil.get('perangkat', '')} |"
        )

    # Ringkasan MAE seluruh eksperimen yang berhasil.
    baris.extend([
        "",
        "## Ringkasan MAE",
        "",
    ])

    baris.append(
        "| Model | Jumlah eksperimen | Rata-rata MAE | SD MAE |"
    )
    baris.append("|---|---:|---:|---:|")

    nama_model = sorted({
        str(h.get("model", "tidak diketahui"))
        for h in hasil_semua
    })

    for nama in nama_model:
        nilai_mae = [
            float(h["metrik"]["val_mae"])
            for h in hasil_semua
            if str(
                h.get("model", "tidak diketahui")
            ) == nama
        ]

        rata = sum(nilai_mae) / len(nilai_mae)

        if len(nilai_mae) > 1:
            varians = sum(
                (x - rata) ** 2
                for x in nilai_mae
            ) / (len(nilai_mae) - 1)

            sd = varians ** 0.5
        else:
            sd = 0.0

        baris.append(
            f"| {nama} | {len(nilai_mae)} "
            f"| {rata:.6f} | {sd:.6f} |"
        )

    out = AKAR / "reports" / "hasil_komparasi.md"

    out.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    out.write_text(
        "\n".join(baris) + "\n",
        encoding="utf-8",
    )

    print(
        "\nLaporan komparasi:",
        out.relative_to(AKAR),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Integrator eksperimen LUXVISION."
    )

    # --folds dipertahankan sebagai alias lama.
    parser.add_argument(
        "--blocks",
        "--folds",
        dest="blocks",
        type=int,
        nargs="+",
        default=[2],
        choices=[1, 2, 3],
        help="Blok uji yang dijalankan. Default: 2 (protokol beku).",
    )

    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[1, 2, 3],
        help="Seed yang dijalankan. Default: 1 2 3.",
    )

    parser.add_argument(
        "--hanya",
        nargs="+",
        default=None,
        help="NIM model yang dijalankan.",
    )

    parser.add_argument(
        "--tanpa-baseline",
        action="store_true",
        help="Lewati baseline LUXVISION.",
    )

    args = parser.parse_args()

    if any(seed < 1 for seed in args.seeds):
        parser.error(
            "Seed harus bilangan bulat positif."
        )

    blocks = list(dict.fromkeys(args.blocks))
    seeds = list(dict.fromkeys(args.seeds))

    anggota = temukan_model(args.hanya)

    if not anggota:
        parser.error(
            "Tidak ada model yang akan dijalankan."
        )

    print("=" * 60)
    print("INTEGRATOR LUXVISION")
    print("Blok uji:", blocks)
    print("Seed:", seeds)
    print("Model:", [p.name for p in anggota])
    print("Baseline:", not args.tanpa_baseline)
    print("=" * 60)

    # Semua file hasil utama yang berpotensi ditimpa.
    folder_yang_dilindungi = [
        FOLDER_HASIL / p.name
        for p in anggota
    ]

    if not args.tanpa_baseline:
        folder_yang_dilindungi.append(
            FOLDER_HASIL / "baseline_luxvision"
        )

    nama_file = (
        "metrics.json",
        "pred_val.npy",
    )

    # Cadangkan file utama sebelum eksperimen.
    with tempfile.TemporaryDirectory(
        prefix="luxvision_backup_"
    ) as temp:
        folder_backup = Path(temp)

        kondisi_awal = {}

        for i, folder in enumerate(
            folder_yang_dilindungi
        ):
            kondisi_awal[folder] = {}

            for nama in nama_file:
                sumber = folder / nama

                if sumber.exists():
                    tujuan = (
                        folder_backup
                        / str(i)
                        / nama
                    )

                    tujuan.parent.mkdir(
                        parents=True,
                        exist_ok=True,
                    )

                    shutil.copy2(
                        sumber,
                        tujuan,
                    )

                    kondisi_awal[folder][nama] = tujuan
                else:
                    kondisi_awal[folder][nama] = None

        hasil_semua = []

        try:
            for blok in blocks:
                for seed in seeds:
                    print(
                        f"\n\n{'#' * 60}\n"
                        f"EKSPERIMEN BLOK UJI {blok} "
                        f"| SEED {seed}\n"
                        f"{'#' * 60}"
                    )

                    env = os.environ.copy()

                    # Nama variabel tetap dipertahankan
                    # karena data.py masih membacanya.
                    env["LUXVISION_FOLD"] = str(blok)

                    # Jalankan baseline.
                    if not args.tanpa_baseline:
                        jalankan(
                            [
                                sys.executable,
                                "-m",
                                "src.common.baseline_luxvision",
                                "--seed",
                                str(seed),
                            ],
                            env,
                        )

                        hasil_semua.append(
                            arsipkan_hasil(
                                "baseline_luxvision",
                                blok,
                                seed,
                                FOLDER_HASIL / "baseline_luxvision",
                            )
                        )

                    # Jalankan seluruh model anggota.
                    for folder_model in anggota:
                        perintah = buat_perintah_model(
                            folder_model,
                            seed,
                            blok,
                        )

                        jalankan(
                            perintah,
                            env,
                        )

                        hasil_semua.append(
                            arsipkan_hasil(
                                folder_model.name,
                                blok,
                                seed,
                                FOLDER_HASIL / folder_model.name,
                            )
                        )

            simpan_laporan(hasil_semua)

        finally:
            # Pulihkan file hasil utama ke kondisi awal.
            for folder, berkas in kondisi_awal.items():
                folder.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                for nama, cadangan in berkas.items():
                    tujuan = folder / nama

                    if cadangan is None:
                        if tujuan.exists():
                            tujuan.unlink()
                    else:
                        shutil.copy2(
                            cadangan,
                            tujuan,
                        )

            print(
                "\nFile hasil utama telah dipulihkan "
                "ke kondisi sebelum integrasi."
            )

    print("\nSemua eksperimen selesai.")


if __name__ == "__main__":
    main()
