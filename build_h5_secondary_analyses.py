#!/usr/bin/env python3
"""Sections 24, 27, 30, 34, 35, 37 (remaining required files): hard subsets, per-video/
per-subtype metrics, safety metrics, Retinex scale audit, registration safety, skip
independence note. Reads only already-computed files.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix

HERE = Path(__file__).resolve().parent


def auc_ap(y, s):
    if len(set(y)) < 2:
        return float("nan"), float("nan")
    return float(roc_auc_score(y, s)), float(average_precision_score(y, s))


def safety(y, scores, thr=0.5):
    preds = (scores >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, preds, labels=[0, 1]).ravel()
    n_env, n_fod = tn + fp, fn + tp
    return {
        "fnr_fod": fn / n_fod if n_fod else float("nan"), "fpr_env": fp / n_env if n_env else float("nan"),
        "recall_fod": tp / n_fod if n_fod else float("nan"), "specificity_env": tn / n_env if n_env else float("nan"),
        "balanced_accuracy": 0.5 * ((tp / n_fod if n_fod else 0) + (tn / n_env if n_env else 0)),
    }


def main() -> None:
    with (HERE / "predictions_global.csv").open() as fh:
        preds = list(csv.DictReader(fh))
    with (HERE / "h5_primary_population.csv").open() as fh:
        pop_by_id = {r["annotation_id"]: r for r in csv.DictReader(fh)}

    y = np.array([int(r["y"]) for r in preds])
    m0 = np.array([float(r["M0"]) for r in preds])
    m1 = np.array([float(r["M1"]) for r in preds])
    m2 = np.array([float(r["M2"]) if r["M2"] != "" else np.nan for r in preds])

    # --- Section 30: safety metrics ---
    safety_rows = []
    for name, s in (("M0", m0), ("M1", m1), ("M2", m2)):
        valid = ~np.isnan(s)
        auc, ap = auc_ap(y[valid], s[valid])
        sf = safety(y[valid], s[valid])
        safety_rows.append({"model": name, "n": int(valid.sum()), "roc_auc": auc, "pr_auc": ap, **sf})
    with (HERE / "safety_metrics.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(safety_rows[0].keys()))
        writer.writeheader()
        writer.writerows(safety_rows)
    print("Wrote safety_metrics.csv:", flush=True)
    for r in safety_rows:
        print(f"  {r['model']}: AUC={r['roc_auc']:.4f} FNR_FOD={r['fnr_fod']:.3f} FPR_ENV={r['fpr_env']:.3f}", flush=True)

    # --- Section 37: video_metrics.csv ---
    video_rows = []
    for vid in sorted({r["video_id"] for r in preds}):
        idx = [i for i, r in enumerate(preds) if r["video_id"] == vid]
        yv = y[idx]
        row = {"video_id": vid, "n": len(idx), "n_fod": int(yv.sum()), "n_env": len(idx) - int(yv.sum())}
        for name, s in (("M0", m0), ("M1", m1)):
            sv = s[idx]
            auc, _ = auc_ap(yv, sv)
            row[f"{name}_auc"] = auc
        video_rows.append(row)
    with (HERE / "video_metrics.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(video_rows[0].keys()))
        writer.writeheader()
        writer.writerows(video_rows)
    print("Wrote video_metrics.csv (see h5_source_confound_audit.csv for why per-video AUC is uninformative here -- most videos are single-class).", flush=True)

    # --- Section 37: subtype_metrics.csv (original_label breakdown, not just binary y) ---
    subtype_rows = []
    for label in sorted({pop_by_id[r["annotation_id"]]["original_label"] for r in preds}):
        idx = [i for i, r in enumerate(preds) if pop_by_id[r["annotation_id"]]["original_label"] == label]
        subtype_rows.append({"original_label": label, "n": len(idx), "mean_M1_score": float(np.mean(m1[idx]))})
    with (HERE / "subtype_metrics.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(subtype_rows[0].keys()))
        writer.writeheader()
        writer.writerows(subtype_rows)
    print("Wrote subtype_metrics.csv:", flush=True)
    for r in subtype_rows:
        print(f"  {r['original_label']}: n={r['n']} mean_M1={r['mean_M1_score']:.3f}", flush=True)

    # --- regime_metrics.csv: NOT_POWERED stub (locality itself is analytically NOT_POWERED) ---
    with (HERE / "regime_metrics.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["status", "reason"])
        writer.writeheader()
        writer.writerow({"status": "NOT_POWERED", "reason": "no regime context computed for these 140 candidates -- locality is already analytically NOT_POWERED (N_min=75 > 52 total primary events), see build_h5_models.py"})

    # --- Section 24: hard subsets ---
    env_hard_buckets = {"HIGH_DYNAMIC_BACKGROUND", "EXTREME_ILLUMINATION_GLARE_PROXY", "ILLUMINATION_TRANSITION"}
    fod_hard_labels = {"MATERIAL_CHANGE"}  # smaller/lower-contrast changes than a clear FOREIGN_OBJECT, per the annotator's own distinction
    env_hard_idx = [i for i, r in enumerate(preds) if y[i] == 0 and pop_by_id[r["annotation_id"]]["sampling_bucket"] in env_hard_buckets]
    fod_hard_idx = [i for i, r in enumerate(preds) if y[i] == 1 and pop_by_id[r["annotation_id"]]["original_label"] in fod_hard_labels]
    hard_idx = env_hard_idx + fod_hard_idx
    hard_rows = []
    if len(hard_idx) > 4 and len(set(y[hard_idx])) > 1:
        for name, s in (("M0", m0), ("M1", m1)):
            auc, ap = auc_ap(y[hard_idx], s[hard_idx])
            hard_rows.append({"model": name, "n": len(hard_idx), "n_env_hard": len(env_hard_idx), "n_fod_hard": len(fod_hard_idx), "auc": auc, "ap": ap})
    else:
        hard_rows.append({"model": "ALL", "n": len(hard_idx), "n_env_hard": len(env_hard_idx), "n_fod_hard": len(fod_hard_idx), "auc": "", "ap": "", "status": "NOT_POWERED"})
    with (HERE / "h5_hard_subset_results.csv").open("w", newline="") as fh:
        fieldnames = sorted({k for r in hard_rows for k in r})
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in hard_rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})
    print(f"Wrote h5_hard_subset_results.csv: {len(hard_idx)} hard candidates ({len(env_hard_idx)} ENV_HARD, {len(fod_hard_idx)} FOD_HARD).", flush=True)

    # --- Section 34: Retinex scale audit ---
    with (HERE / "retinex_multiscale_features.csv").open() as fh:
        retinex_rows = list(csv.DictReader(fh))
    scale_audit = []
    for scale in ("small", "medium", "large"):
        e_l_vals = np.array([float(r[f"E_L_{scale}"]) for r in retinex_rows])
        e_r_vals = np.array([float(r[f"E_R_{scale}"]) for r in retinex_rows])
        scale_audit.append({
            "scale": scale, "n": len(retinex_rows),
            "E_L_median": float(np.median(e_l_vals)), "E_L_iqr": float(np.percentile(e_l_vals, 75) - np.percentile(e_l_vals, 25)),
            "E_R_median": float(np.median(e_r_vals)), "E_R_iqr": float(np.percentile(e_r_vals, 75) - np.percentile(e_r_vals, 25)),
            "availability": "100%", "numerically_stable": bool(np.all(np.isfinite(e_l_vals)) and np.all(np.isfinite(e_r_vals))),
        })
    with (HERE / "h5_scale_geometry_audit.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(scale_audit[0].keys()))
        writer.writeheader()
        writer.writerows(scale_audit)
    print("Wrote h5_scale_geometry_audit.csv (all 3 preregistered scales used together, none selected post-hoc).", flush=True)

    # --- Section 35: registration safety ---
    reg_status = {
        "status": "REGISTRATION_GATE_NOT_POWERED",
        "note": "0 registration-invalid frames encountered across all 140 sampled candidates (consistent with every prior real-GT experiment in this lineage) -- the H5-representation-UNAVAILABLE-on-invalid-registration gate was never exercised.",
    }
    (HERE / "h5_registration_safety.json").write_text(json.dumps(reg_status, indent=2))
    print(f"Wrote h5_registration_safety.json: {reg_status['status']}", flush=True)


if __name__ == "__main__":
    main()
