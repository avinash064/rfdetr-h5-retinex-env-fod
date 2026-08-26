#!/usr/bin/env python3
"""Section 3 population construction, with an explicit, user-instructed label-merge rule:
**`MATERIAL_CHANGE` counts as `FOREIGN_OBJECT`** for H5's own primary ENV-vs-FOD test (a
physical surface change is still a genuine, non-environmental cause -- the user's own
domain call, given directly during this build). This does NOT touch `h5_human_gt_frozen.csv`
(immutable, SHA256'd, the actual human judgment as annotated) -- the merge is applied only
when constructing the derived primary population, disclosed in `original_label` alongside the
merged `y_binary`, mirroring the exact `PHYSICAL_STATES`/`ENVIRONMENT_STATES` frozenset
pattern already used throughout this project's own H4-proxy-label construction
(`railway_v1/lh_config.py`).

`STATIC_STRUCTURE`, `SKIP`, `UNKNOWN` are excluded from the primary population (never forced
into either side) -- exactly the same discipline as every prior real-GT experiment in this
lineage.

Writes `h5_primary_population.csv` (ENV vs FOD-merged, primary test population) and
`h5_full_population.csv` (all 140 labeled candidates, original 6-way label preserved, for
secondary/hard-subset/generalization analyses).
"""
from __future__ import annotations

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent

ENVIRONMENT_STATES = frozenset({"ENVIRONMENT"})
FOREIGN_OBJECT_STATES = frozenset({"FOREIGN_OBJECT", "MATERIAL_CHANGE"})  # user-instructed merge, disclosed here
EXCLUDED_STATES = frozenset({"STATIC_STRUCTURE", "SKIP", "UNKNOWN"})


def main() -> None:
    with (HERE / "h5_human_gt_frozen.csv").open() as fh:
        gt_rows = list(csv.DictReader(fh))
    with (HERE / "h5_annotation_manifest.csv").open() as fh:
        manifest_by_id = {r["annotation_id"]: r for r in csv.DictReader(fh)}

    full_rows, primary_rows = [], []
    for gt in gt_rows:
        m = manifest_by_id[gt["annotation_id"]]
        row = {
            "annotation_id": gt["annotation_id"], "candidate_id": gt["candidate_id"], "event_id": gt["event_id"],
            "video_id": m["video_id"], "frame_index": m["frame_index"], "timestamp": m["timestamp"],
            "sampling_bucket": m["sampling_bucket"], "candidate_bbox": m["candidate_bbox"], "candidate_area": m["candidate_area"],
            "original_label": gt["label"], "subtype": gt["subtype"], "confidence": gt["confidence"],
        }
        full_rows.append(row)
        if gt["label"] in ENVIRONMENT_STATES:
            primary_rows.append({**row, "y_binary": "ENVIRONMENT"})
        elif gt["label"] in FOREIGN_OBJECT_STATES:
            primary_rows.append({**row, "y_binary": "FOREIGN_OBJECT"})
        elif gt["label"] not in EXCLUDED_STATES:
            raise AssertionError(f"unrecognized label {gt['label']!r} on {gt['annotation_id']}")

    with (HERE / "h5_full_population.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(full_rows[0].keys()))
        writer.writeheader()
        writer.writerows(full_rows)
    print(f"Wrote h5_full_population.csv: {len(full_rows)} rows (all labeled candidates, original 6-way label).", flush=True)

    with (HERE / "h5_primary_population.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(primary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(primary_rows)
    n_env = sum(1 for r in primary_rows if r["y_binary"] == "ENVIRONMENT")
    n_fod = sum(1 for r in primary_rows if r["y_binary"] == "FOREIGN_OBJECT")
    n_fod_material = sum(1 for r in primary_rows if r["original_label"] == "MATERIAL_CHANGE")
    n_fod_object = sum(1 for r in primary_rows if r["original_label"] == "FOREIGN_OBJECT")
    print(f"Wrote h5_primary_population.csv: {len(primary_rows)} rows "
          f"({n_env} ENVIRONMENT, {n_fod} FOREIGN_OBJECT [={n_fod_object} FOREIGN_OBJECT + {n_fod_material} MATERIAL_CHANGE merged]).", flush=True)
    n_excluded = len(full_rows) - len(primary_rows)
    print(f"Excluded from primary population (STATIC_STRUCTURE/SKIP/UNKNOWN): {n_excluded}.", flush=True)


if __name__ == "__main__":
    main()
