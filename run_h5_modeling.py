#!/usr/bin/env python3
"""Entry point for ALL of spec sections 8-39 (Retinex feature engineering, energy
decomposition, model ladder, dual-evidence stage, etc.) -- deliberately NOT implemented in
this codebase yet. Spec section 7's own hard assertion: `if h5_human_gt_frozen.csv does not
exist: abort modeling stages`. Spec section 41: if human ENV/FOD labels are not yet frozen,
`STOP_AFTER_DATASET_BUILD` -- do not train on substitutes (H4's own proxy labels, source-video
identity, or any other stand-in).

This script exists so the gate is a real, executable check, not just a documented intention.
Running it today will always abort, because `h5_human_gt_frozen.csv` does not exist -- Stage A
(the annotation dataset) is built, but no human has annotated it yet.
"""
from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
GT_PATH = HERE / "h5_human_gt_frozen.csv"


def main() -> None:
    if not GT_PATH.exists():
        print("ABORT: h5_human_gt_frozen.csv does not exist.", flush=True)
        print("STOP_AFTER_DATASET_BUILD -- per spec section 41, no modeling stage (Retinex", flush=True)
        print("feature engineering, energy decomposition, model ladder, dual-evidence fusion)", flush=True)
        print("may run until a human has completed the annotation protocol", flush=True)
        print("(H5_ANNOTATION_PROTOCOL.md) and frozen the result via freeze_human_gt.py.", flush=True)
        print("No substitute label source (H4 proxy, source-video identity, or otherwise) may", flush=True)
        print("be used in its place.", flush=True)
        raise SystemExit(1)
    print(f"h5_human_gt_frozen.csv found -- modeling stages would proceed from here.", flush=True)
    print("(Sections 8-39's own feature engineering / model ladder / dual-evidence pipeline", flush=True)
    print("is not yet implemented -- this is the entry point for that future work.)", flush=True)


if __name__ == "__main__":
    main()
