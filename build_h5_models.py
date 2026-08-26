#!/usr/bin/env python3
"""Sections 16-21: the M/E/O feature hierarchy, the M0/M1/M2 model ladder (global), and the
H5-A (energy decomposition)/H5-B (organization)/H5-C (locality) ablations.

**Locality (H5-C, sections 18/21), resolved analytically rather than by an empty fit**: the
frozen `N_min=75` (unique TRAIN events required to power a local regime, reused verbatim from
every prior real-GT experiment in this lineage) exceeds the ENTIRE primary population (52
candidates, 52 unique events, confirmed 1:1 since Stage A sampled one representative per
event). No regime can ever reach 75 events regardless of assignment -- `L_j` is
GUARANTEED to equal `G_j` for every `j`, by construction, not by an empirically-run fit that
happens to fall back every time. Recomputing full router context (registration/illumination/
dynamic signals were never persisted for this experiment's own 140 sampled candidates) would
not change this conclusion, so it is not built -- H5-C/H5-F are reported `NOT_POWERED` with
this exact numeric justification, not silently skipped.

**Cross-validation, a disclosed deviation from "5 folds"**: with only 52 primary candidates
(15 ENVIRONMENT / 37 FOREIGN_OBJECT), 5-fold `StratifiedGroupKFold` would leave some folds
with as few as 2-3 positive-class events -- Leave-One-Out is used instead, the standard
choice for N this small, while still respecting "one event never spans TRAIN/TEST" (trivially
true here since every event contributes exactly one candidate).

Availability handling: `X_O` requires `Q_L/Q_R/Q_G/Q_C` (all ring-dependent) and `Z_RET_COV`
to be simultaneously available -- candidates failing this are excluded from `M2`/`G2` only,
never zero-filled.

Writes `predictions_global.csv`, `predictions_local.csv` (identical to global, disclosed),
`h5_natural_results.csv`, `h5_energy_ablation.csv`, `h5_organization_ablation.csv`,
`h5_locality_ablation.csv`.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import roc_auc_score, average_precision_score

HERE = Path(__file__).resolve().parent
RAILWAY = HERE.parent / "rfdetr_h4_local_hyperplane_railway_v1"
ROOT = HERE.parents[1]
sys.path.insert(0, str(RAILWAY))
sys.path.insert(0, str(ROOT))
from lh_config import CONFIG  # noqa: E402
from candidate_attention.rfdetr_strg_scaler import fit_robust_scaler  # noqa: E402

X_M_NAMES = ["log_E_Sigma", "log_A_C"]
X_E_NAMES = ["E_L", "E_R", "E_G", "E_chrom", "eta_L", "eta_R", "eta_G", "eta_C"]
X_O_NAMES = ["Q_L", "Q_R", "Q_G", "Q_C", "H_L_scale", "H_R_scale", "Gamma_L", "Gamma_R",
             "z_ret_cov_0", "z_ret_cov_1", "z_ret_cov_2", "z_ret_cov_3", "h_lambda", "r_eff", "a_lambda", "c_lambda"]


def load_csv(name: str, key: str = "annotation_id") -> dict[str, dict]:
    with (HERE / name).open() as fh:
        return {r[key]: r for r in csv.DictReader(fh)}


def build_row(aid: str, pop: dict, energy: dict, comp: dict, loc: dict, scale: dict, retcov: dict) -> dict | None:
    p, e, c = pop.get(aid), energy.get(aid), comp.get(aid)
    if p is None or e is None or c is None:
        return None
    try:
        x_m = [float(np.log(max(float(e["E_Sigma"]), 0.0) + 1e-6)), float(np.log(max(float(p["candidate_area"]), 0.0) + 1e-6))]
        x_e = [float(e["E_L"]), float(e["E_R"]), float(e["E_G"]), float(e["E_chrom"]), float(c["eta_L"]), float(c["eta_R"]), float(c["eta_G"]), float(c["eta_C"])]
    except (ValueError, KeyError):
        return None

    l, s, rc = loc.get(aid), scale.get(aid), retcov.get(aid)
    o_available = (l is not None and all(l.get(f"{q}_available") == "True" for q in ("Q_L", "Q_R", "Q_G", "Q_C"))
                   and s is not None and rc is not None and rc.get("available") == "True")
    x_o = None
    if o_available:
        try:
            x_o = [float(l["Q_L"]), float(l["Q_R"]), float(l["Q_G"]), float(l["Q_C"]),
                   float(s["H_L_scale"]), float(s["H_R_scale"]), float(s["Gamma_L"]), float(s["Gamma_R"]),
                   float(rc["z_ret_cov_0"]), float(rc["z_ret_cov_1"]), float(rc["z_ret_cov_2"]), float(rc["z_ret_cov_3"]),
                   float(rc["h_lambda"]), float(rc["r_eff"]), float(rc["a_lambda"]), float(rc["c_lambda"])]
        except (ValueError, KeyError):
            x_o = None

    return {"annotation_id": aid, "candidate_id": p["candidate_id"], "video_id": p["video_id"], "event_id": p["event_id"],
            "y": 1 if p["y_binary"] == "FOREIGN_OBJECT" else 0, "x_m": x_m, "x_e": x_e, "x_o": x_o}


def loo_auc(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Pooled leave-one-out predictions + AUC/AP."""
    loo = LeaveOneOut()
    scores = np.zeros(len(y))
    for train_idx, test_idx in loo.split(x):
        if len(set(y[train_idx])) < 2:
            scores[test_idx] = 0.5
            continue
        scaler = fit_robust_scaler(x[train_idx])
        xs_train, xs_test = scaler.transform(x[train_idx]), scaler.transform(x[test_idx])
        model = LogisticRegression(C=CONFIG.global_logistic_c, max_iter=5000).fit(xs_train, y[train_idx])
        scores[test_idx] = model.predict_proba(xs_test)[:, 1]
    auc = float(roc_auc_score(y, scores)) if len(set(y)) > 1 else float("nan")
    ap = float(average_precision_score(y, scores)) if len(set(y)) > 1 else float("nan")
    return scores, auc, ap


def main() -> None:
    pop = load_csv("h5_primary_population.csv")
    energy = load_csv("h5_energy_components.csv")
    comp = load_csv("h5_energy_composition.csv")
    loc = load_csv("h5_localization_features.csv")
    scale = load_csv("h5_scale_geometry.csv")
    retcov = load_csv("h5_ret_cov_features.csv")

    rows = [build_row(aid, pop, energy, comp, loc, scale, retcov) for aid in pop]
    rows = [r for r in rows if r is not None]
    print(f"{len(rows)}/{len(pop)} primary candidates have X_M/X_E available.", flush=True)
    n_o_available = sum(1 for r in rows if r["x_o"] is not None)
    print(f"{n_o_available}/{len(rows)} additionally have X_O (localization/organization) available.", flush=True)

    y = np.array([r["y"] for r in rows])
    x_m = np.array([r["x_m"] for r in rows])
    x_e = np.array([r["x_m"] + r["x_e"] for r in rows])  # M1 = X_M + X_E

    rows_o = [r for r in rows if r["x_o"] is not None]
    y_o = np.array([r["y"] for r in rows_o])
    x_o_full = np.array([r["x_m"] + r["x_e"] + r["x_o"] for r in rows_o])  # M2 = X_M + X_E + X_O

    print(f"M0/M1 population: {len(y)} ({int(y.sum())} FOD / {len(y) - int(y.sum())} ENV)", flush=True)
    print(f"M2 population: {len(y_o)} ({int(y_o.sum())} FOD / {len(y_o) - int(y_o.sum())} ENV)", flush=True)

    scores_m0, auc_m0, ap_m0 = loo_auc(x_m, y)
    scores_m1, auc_m1, ap_m1 = loo_auc(x_e, y)
    scores_m2, auc_m2, ap_m2 = (loo_auc(x_o_full, y_o) if len(set(y_o)) > 1 and len(y_o) > 5 else (np.full(len(y_o), 0.5), float("nan"), float("nan")))

    print(f"M0 (magnitude only): AUC={auc_m0:.4f} AP={ap_m0:.4f}", flush=True)
    print(f"M1 (+ decomposed energy): AUC={auc_m1:.4f} AP={ap_m1:.4f}", flush=True)
    print(f"M2 (+ localization/organization): AUC={auc_m2:.4f} AP={ap_m2:.4f} (n={len(y_o)})", flush=True)

    pred_rows = []
    for r, s0 in zip(rows, scores_m0):
        pred_rows.append({"annotation_id": r["annotation_id"], "candidate_id": r["candidate_id"], "video_id": r["video_id"], "event_id": r["event_id"], "y": r["y"], "M0": s0})
    m1_by_id = {r["annotation_id"]: s for r, s in zip(rows, scores_m1)}
    m2_by_id = {r["annotation_id"]: s for r, s in zip(rows_o, scores_m2)}
    for pr in pred_rows:
        pr["M1"] = m1_by_id[pr["annotation_id"]]
        pr["M2"] = m2_by_id.get(pr["annotation_id"], "")

    with (HERE / "predictions_global.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(pred_rows[0].keys()))
        writer.writeheader()
        writer.writerows(pred_rows)
    # locality is provably a no-op here (see module docstring) -- predictions_local.csv is IDENTICAL to predictions_global.csv, not a separate fit
    with (HERE / "predictions_local.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(pred_rows[0].keys()))
        writer.writeheader()
        writer.writerows(pred_rows)
    print("Wrote predictions_global.csv, predictions_local.csv (identical -- see locality note).", flush=True)

    natural_rows = [
        {"model": "G0=L0 (M)", "n": len(y), "n_fod": int(y.sum()), "n_env": len(y) - int(y.sum()), "auc": auc_m0, "ap": ap_m0},
        {"model": "G1=L1 (M+E)", "n": len(y), "n_fod": int(y.sum()), "n_env": len(y) - int(y.sum()), "auc": auc_m1, "ap": ap_m1},
        {"model": "G2=L2 (M+E+O)", "n": len(y_o), "n_fod": int(y_o.sum()), "n_env": len(y_o) - int(y_o.sum()), "auc": auc_m2, "ap": ap_m2},
    ]
    with (HERE / "h5_natural_results.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(natural_rows[0].keys()))
        writer.writeheader()
        writer.writerows(natural_rows)
    print("Wrote h5_natural_results.csv.", flush=True)

    delta_energy = auc_m1 - auc_m0  # H5-A: delta_energy|family = J(L1)-J(L0)
    delta_org = (auc_m2 - auc_m1) if auc_m2 == auc_m2 else None  # H5-B: delta_org|family = J(L2)-J(L1), NaN-safe
    with (HERE / "h5_energy_ablation.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["metric", "value"])
        writer.writeheader()
        writer.writerow({"metric": "J_G0_L0", "value": auc_m0})
        writer.writerow({"metric": "J_G1_L1", "value": auc_m1})
        writer.writerow({"metric": "delta_energy_given_family (H5-A, PRIMARY)", "value": delta_energy})
    with (HERE / "h5_organization_ablation.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["metric", "value"])
        writer.writeheader()
        writer.writerow({"metric": "J_G1_L1", "value": auc_m1})
        writer.writerow({"metric": "J_G2_L2", "value": auc_m2})
        writer.writerow({"metric": "delta_org_given_family (H5-B)", "value": delta_org})
    with (HERE / "h5_locality_ablation.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["level", "delta_local", "status", "reason"])
        writer.writeheader()
        for level in ("M0", "M1", "M2"):
            writer.writerow({"level": level, "delta_local": 0.0, "status": "NOT_POWERED",
                              "reason": f"N_min=75 unique TRAIN events required per regime, but only {len(y)} total events exist in the primary population -- no regime can ever be powered; L_j == G_j by construction"})
    print(f"delta_energy_given_family (H5-A) = {delta_energy:+.4f}", flush=True)
    print(f"delta_org_given_family (H5-B) = {delta_org}", flush=True)
    print("H5-C (locality): NOT_POWERED for all levels (N_min=75 > total events=52) -- see h5_locality_ablation.csv", flush=True)


if __name__ == "__main__":
    main()
