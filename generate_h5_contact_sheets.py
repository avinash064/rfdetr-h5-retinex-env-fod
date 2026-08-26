#!/usr/bin/env python3
"""Section 36: review images, reusing the already-rendered `annotation_ui/*.png` montages
(reference/current/candidate/filmstrip) -- no new rendering needed, just categorized index
selection based on model correctness/scores."""
from __future__ import annotations

import csv
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "annotation_ui"
OUT = HERE / "contact_sheets"
OUT.mkdir(exist_ok=True)


def main() -> None:
    with (HERE / "predictions_global.csv").open() as fh:
        preds = {r["annotation_id"]: r for r in csv.DictReader(fh)}
    with (HERE / "h5_ret_cov_features.csv").open() as fh:
        retcov = {r["annotation_id"]: r for r in csv.DictReader(fh)}

    categories = {
        "ENV_correctly_separated": lambda a, r: r["y"] == "0" and float(r["M1"]) < 0.5,
        "FOD_correctly_separated": lambda a, r: r["y"] == "1" and float(r["M1"]) >= 0.5,
        "ENV_mistaken_for_FOD": lambda a, r: r["y"] == "0" and float(r["M1"]) >= 0.5,
        "FOD_mistaken_for_ENV": lambda a, r: r["y"] == "1" and float(r["M1"]) < 0.5,
        "M0_wrong_M1_correct": lambda a, r: (float(r["M0"]) >= 0.5) != (r["y"] == "1") and (float(r["M1"]) >= 0.5) == (r["y"] == "1"),
        "M0_correct_M1_wrong": lambda a, r: (float(r["M0"]) >= 0.5) == (r["y"] == "1") and (float(r["M1"]) >= 0.5) != (r["y"] == "1"),
        "high_effective_rank": lambda a, r: retcov.get(a, {}).get("r_eff", "0") != "" and float(retcov[a]["r_eff"]) > 3.0,
    }

    index_rows = []
    for cat_name, filt in categories.items():
        cat_dir = OUT / cat_name
        matched = [(aid, r) for aid, r in preds.items() if filt(aid, r)]
        n_copied = 0
        for aid, r in matched[:8]:
            src_path = SRC / f"{aid}.png"
            if not src_path.exists():
                continue
            cat_dir.mkdir(exist_ok=True)
            dst_path = cat_dir / f"{aid}.png"
            shutil.copy(src_path, dst_path)
            n_copied += 1
            index_rows.append({"category": cat_name, "annotation_id": aid, "y": r["y"], "M0": r["M0"], "M1": r["M1"], "M2": r["M2"], "image_path": str(dst_path)})
        print(f"  {cat_name}: {n_copied}/{len(matched)} copied", flush=True)

    with (HERE / "contact_sheets_index.csv").open("w", newline="") as fh:
        if index_rows:
            writer = csv.DictWriter(fh, fieldnames=list(index_rows[0].keys()))
            writer.writeheader()
            writer.writerows(index_rows)
    print(f"Wrote contact_sheets_index.csv: {len(index_rows)} rows.", flush=True)


if __name__ == "__main__":
    main()
