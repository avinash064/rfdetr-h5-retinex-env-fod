#!/usr/bin/env python3
"""Spec section 7: freezes a completed (human-annotated) copy of
`h5_annotation_manifest.csv` into `h5_human_gt_frozen.csv` + its own SHA256. Refuses to
freeze a manifest that is still all-`UNLABELED` (the shipped `h5_annotation_manifest.csv` is
exactly that -- annotation has not happened yet) -- this is not a bypass, it is the gate
itself: freezing an empty file would silently satisfy `run_h5_modeling.py`'s own existence
check without any real human judgment behind it.

Usage: `/home/avinash/venv/bin/python3 freeze_human_gt.py <path-to-completed-manifest.csv> --annotator <name>`
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALLOWED_LABELS = {"ENVIRONMENT", "FOREIGN_OBJECT", "MATERIAL_CHANGE", "STATIC_STRUCTURE", "SKIP", "UNKNOWN"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest_path", type=Path)
    parser.add_argument("--annotator", required=True)
    parser.add_argument("--min-labeled-fraction", type=float, default=0.5, help="refuse to freeze if fewer than this fraction of rows have a real label")
    args = parser.parse_args()

    if not args.manifest_path.exists():
        print(f"ABORT: {args.manifest_path} does not exist.", flush=True)
        raise SystemExit(1)

    with args.manifest_path.open() as fh:
        rows = list(csv.DictReader(fh))

    n_labeled = sum(1 for r in rows if r.get("label", "UNLABELED") not in ("UNLABELED", ""))
    labeled_fraction = n_labeled / len(rows) if rows else 0.0
    print(f"{n_labeled}/{len(rows)} rows labeled ({labeled_fraction:.1%}).", flush=True)
    if labeled_fraction < args.min_labeled_fraction:
        print(f"ABORT: labeled fraction {labeled_fraction:.1%} is below the minimum "
              f"{args.min_labeled_fraction:.1%} -- refusing to freeze an incomplete annotation pass.", flush=True)
        raise SystemExit(1)

    bad_labels = {r["label"] for r in rows if r.get("label", "UNLABELED") not in ("UNLABELED", "") and r["label"] not in ALLOWED_LABELS}
    if bad_labels:
        print(f"ABORT: unrecognized label value(s) found: {bad_labels}. Allowed: {ALLOWED_LABELS}", flush=True)
        raise SystemExit(1)

    out_rows = []
    for r in rows:
        if r.get("label", "UNLABELED") in ("UNLABELED", ""):
            continue
        out_rows.append({
            "annotation_id": r["annotation_id"], "candidate_id": r["candidate_id"], "event_id": r["event_id"],
            "label": r["label"], "subtype": r.get("subtype", "UNLABELED"), "confidence": r.get("confidence", "UNLABELED"),
            "annotator": args.annotator, "freeze_timestamp": datetime.now(timezone.utc).isoformat(),
        })

    out_path = HERE / "h5_human_gt_frozen.csv"
    with out_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    (HERE / "h5_human_gt_frozen.sha256").write_text(sha + "\n")
    print(f"Wrote h5_human_gt_frozen.csv ({len(out_rows)} labeled rows) and h5_human_gt_frozen.sha256.", flush=True)
    print(f"SHA256: {sha}", flush=True)
    print("Modeling stages (run_h5_modeling.py and beyond) may now proceed.", flush=True)


if __name__ == "__main__":
    main()
