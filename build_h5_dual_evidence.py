#!/usr/bin/env python3
"""Sections 25-27: SEPARATE environmental (`E_E`) and foreign-object (`E_F`) evidence
families -- never `E_F = 1 - E_E`. Fit on the FULL 140-candidate population (not just the
52-candidate ENV/FOD-merged primary population): `y_env = 1 iff original_label==ENVIRONMENT`,
`y_fod = 1 iff original_label in {FOREIGN_OBJECT, MATERIAL_CHANGE}` -- these are NOT
complementary (`STATIC_STRUCTURE`/`SKIP`/`UNKNOWN` count as negative for BOTH), which is what
makes independent, non-complementary evidence meaningful here (fitting on the strict binary
52-candidate primary population would make `h^E`/`h^F` exact mirror images of each other by
construction, defeating the entire point of a dual-evidence design).

Single "expert" per family (no regime routing -- locality is already analytically
NOT_POWERED), so max-fusion over one element is trivial: `E_E(C) = e^E(C)`, `E_F(C) = e^F(C)`
directly. Reuses `geometric_margin`/`fit_margin_calibration`/`rectified_evidence` verbatim
from `candidate_attention/rfdetr_local_hyperplane_margins.py` -- the same frozen evidence
machinery used throughout this project's own local-hyperplane lineage. `tau=0.0` (frozen,
the same convention used everywhere else in this codebase).

Skip remains independent (Section 27): `SKIP`-labeled candidates are included in the FIT
population as negative evidence for both families (never trained as `ENVIRONMENT`), and any
`SKIP` candidate with elevated `E_F` is flagged `SKIP_FOD_CONFLICT`, never suppressed.

Writes `environment_evidence_predictions.csv`, `fod_evidence_predictions.csv`,
`dual_evidence_states.csv`, `env_fod_conflicts.csv`.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut

HERE = Path(__file__).resolve().parent
RAILWAY = HERE.parent / "rfdetr_h4_local_hyperplane_railway_v1"
ROOT = HERE.parents[1]
sys.path.insert(0, str(RAILWAY))
sys.path.insert(0, str(ROOT))
from lh_config import CONFIG  # noqa: E402
from candidate_attention.rfdetr_local_hyperplane_margins import fit_margin_calibration, geometric_margin, rectified_evidence  # noqa: E402
from candidate_attention.rfdetr_strg_scaler import fit_robust_scaler  # noqa: E402


def load_csv(name):
    with (HERE / name).open() as fh:
        return {r["annotation_id"]: r for r in csv.DictReader(fh)}


def build_x_m1(aid, pop, energy, comp):
    p, e, c = pop[aid], energy[aid], comp[aid]
    return np.array([
        np.log(max(float(e["E_Sigma"]), 0.0) + 1e-6), np.log(max(float(p["candidate_area"]), 0.0) + 1e-6),
        float(e["E_L"]), float(e["E_R"]), float(e["E_G"]), float(e["E_chrom"]),
        float(c["eta_L"]), float(c["eta_R"]), float(c["eta_G"]), float(c["eta_C"]),
    ])


def loo_evidence(x: np.ndarray, y: np.ndarray, tau: float) -> np.ndarray:
    """Pooled LOO rectified evidence -- calibrator fit on TRAIN-only margins each split."""
    loo = LeaveOneOut()
    evidence = np.zeros(len(y))
    for train_idx, test_idx in loo.split(x):
        if len(set(y[train_idx])) < 2:
            evidence[test_idx] = 0.0
            continue
        scaler = fit_robust_scaler(x[train_idx])
        xs_train, xs_test = scaler.transform(x[train_idx]), scaler.transform(x[test_idx])
        model = LogisticRegression(C=CONFIG.global_logistic_c, max_iter=5000).fit(xs_train, y[train_idx])
        w, b = model.coef_[0], float(model.intercept_[0])
        train_margins = np.array([geometric_margin(w, b, xi) for xi in xs_train])
        calib = fit_margin_calibration(train_margins)
        d_test = geometric_margin(w, b, xs_test[0])
        d_tilde = calib.calibrate(d_test)
        evidence[test_idx[0]] = rectified_evidence(d_tilde, tau)
    return evidence


def main() -> None:
    pop = load_csv("h5_full_population.csv")
    energy = load_csv("h5_energy_components.csv")
    comp = load_csv("h5_energy_composition.csv")

    aids = list(pop.keys())
    x = np.array([build_x_m1(a, pop, energy, comp) for a in aids])
    y_env = np.array([1 if pop[a]["original_label"] == "ENVIRONMENT" else 0 for a in aids])
    y_fod = np.array([1 if pop[a]["original_label"] in ("FOREIGN_OBJECT", "MATERIAL_CHANGE") else 0 for a in aids])
    print(f"Fitting on full 140-candidate population: {int(y_env.sum())} ENVIRONMENT-positive, {int(y_fod.sum())} FOREIGN_OBJECT-positive (not complementary -- {sum(1 for e, f in zip(y_env, y_fod) if e == 0 and f == 0)} negative for BOTH).", flush=True)

    tau = CONFIG.evidence_tau  # frozen 0.0, reused verbatim
    e_e = loo_evidence(x, y_env, tau)
    e_f = loo_evidence(x, y_fod, tau)

    def state(ee, ef, thresh=0.0):
        env_high, fod_high = ee > thresh, ef > thresh
        if env_high and fod_high:
            return "ENV_FOD_CONFLICT"
        if env_high:
            return "ENVIRONMENT_SUPPORTED"
        if fod_high:
            return "FOREIGN_OBJECT_SUPPORTED"
        return "UNKNOWN"

    env_rows, fod_rows, state_rows, conflict_rows = [], [], [], []
    for i, a in enumerate(aids):
        env_rows.append({"annotation_id": a, "candidate_id": pop[a]["candidate_id"], "y_env_family": int(y_env[i]), "E_E": float(e_e[i])})
        fod_rows.append({"annotation_id": a, "candidate_id": pop[a]["candidate_id"], "y_fod_family": int(y_fod[i]), "E_F": float(e_f[i])})
        st = state(e_e[i], e_f[i])
        row = {"annotation_id": a, "candidate_id": pop[a]["candidate_id"], "original_label": pop[a]["original_label"],
               "E_E": float(e_e[i]), "E_F": float(e_f[i]), "state": st}
        state_rows.append(row)
        if st == "ENV_FOD_CONFLICT" or (pop[a]["original_label"] == "SKIP" and e_f[i] > tau):
            conflict_rows.append({**row, "skip_fod_conflict": pop[a]["original_label"] == "SKIP" and e_f[i] > tau})

    with (HERE / "environment_evidence_predictions.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(env_rows[0].keys()))
        writer.writeheader()
        writer.writerows(env_rows)
    with (HERE / "fod_evidence_predictions.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fod_rows[0].keys()))
        writer.writeheader()
        writer.writerows(fod_rows)
    with (HERE / "dual_evidence_states.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(state_rows[0].keys()))
        writer.writeheader()
        writer.writerows(state_rows)
    with (HERE / "env_fod_conflicts.csv").open("w", newline="") as fh:
        if conflict_rows:
            writer = csv.DictWriter(fh, fieldnames=list(conflict_rows[0].keys()))
            writer.writeheader()
            writer.writerows(conflict_rows)
        else:
            writer = csv.DictWriter(fh, fieldnames=["status"])
            writer.writeheader()
            writer.writerow({"status": "no conflicts found"})

    from collections import Counter
    state_counts = Counter(r["state"] for r in state_rows)
    print(f"Wrote environment_evidence_predictions.csv, fod_evidence_predictions.csv, dual_evidence_states.csv, env_fod_conflicts.csv.", flush=True)
    print(f"State distribution: {dict(state_counts)}", flush=True)
    n_skip_fod_conflict = sum(1 for r in conflict_rows if r.get("skip_fod_conflict"))
    print(f"SKIP_FOD_CONFLICT (SKIP-labeled candidates with elevated E_F, never suppressed): {n_skip_fod_conflict}", flush=True)

    # --- precision of each family's support state against its own original_label ---
    env_supported = [r for r in state_rows if r["state"] == "ENVIRONMENT_SUPPORTED"]
    fod_supported = [r for r in state_rows if r["state"] == "FOREIGN_OBJECT_SUPPORTED"]
    env_precision = (sum(1 for r in env_supported if r["original_label"] == "ENVIRONMENT") / len(env_supported)) if env_supported else float("nan")
    fod_precision = (sum(1 for r in fod_supported if r["original_label"] in ("FOREIGN_OBJECT", "MATERIAL_CHANGE")) / len(fod_supported)) if fod_supported else float("nan")
    print(f"ENVIRONMENT_SUPPORTED precision: {env_precision:.3f} (n={len(env_supported)})", flush=True)
    print(f"FOREIGN_OBJECT_SUPPORTED precision: {fod_precision:.3f} (n={len(fod_supported)})", flush=True)
    print(f"UNKNOWN rate: {state_counts.get('UNKNOWN', 0) / len(state_rows):.3f}", flush=True)
    print(f"CONFLICT rate: {state_counts.get('ENV_FOD_CONFLICT', 0) / len(state_rows):.3f}", flush=True)


if __name__ == "__main__":
    main()
