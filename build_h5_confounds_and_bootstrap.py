#!/usr/bin/env python3
"""Sections 22-23, 31, 33: matching controls (energy / energy+area / energy+area+regime --
regime matching is `NOT_POWERED_FOR_REGIME_MATCHED` here, see below), the primary
event-grouped bootstrap for H5-A/H5-B, the matched-cause direct test, and the magnitude/area
confound audit for every `X_E`/`X_O` feature -- BEFORE trusting the striking M0->M1 AUC jump
found in `build_h5_models.py` (+0.28), exactly the skepticism this project's own established
discipline requires for any large effect.

Regime-matching (section 22's third control) is `NOT_POWERED_FOR_REGIME_MATCHED`: no regime
context was computed for these 140 candidates (locality itself is already analytically
NOT_POWERED, see `build_h5_models.py`'s own docstring) -- energy+area becomes primary, exactly
as spec section 22 itself instructs for this situation.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score

HERE = Path(__file__).resolve().parent
RAILWAY = HERE.parent / "rfdetr_h4_local_hyperplane_railway_v1"
ROOT = HERE.parents[1]
sys.path.insert(0, str(RAILWAY))
sys.path.insert(0, str(ROOT))
from lh_config import CONFIG  # noqa: E402
from candidate_attention.rfdetr_strg_equal_energy import match_equal_energy_pairs  # noqa: E402
from build_h5_models import X_E_NAMES, X_O_NAMES  # noqa: E402


def auc_ap(y, scores):
    if len(set(y)) < 2:
        return float("nan"), float("nan")
    return float(roc_auc_score(y, scores)), float(average_precision_score(y, scores))


def main() -> None:
    with (HERE / "predictions_global.csv").open() as fh:
        preds = list(csv.DictReader(fh))
    with (HERE / "h5_energy_components.csv").open() as fh:
        energy = {r["annotation_id"]: r for r in csv.DictReader(fh)}
    with (HERE / "h5_primary_population.csv").open() as fh:
        pop = {r["annotation_id"]: r for r in csv.DictReader(fh)}

    for r in preds:
        r["e_sigma"] = float(energy[r["annotation_id"]]["E_Sigma"])
        r["area"] = float(pop[r["annotation_id"]]["candidate_area"])

    y_true = np.array([int(r["y"]) for r in preds])
    m0 = np.array([float(r["M0"]) for r in preds])
    m1 = np.array([float(r["M1"]) for r in preds])
    m2 = np.array([float(r["M2"]) if r["M2"] != "" else np.nan for r in preds])

    # --- natural ---
    natural = {"population_control": "natural", "n": len(preds)}
    for name, s in (("M0", m0), ("M1", m1), ("M2", m2)):
        valid = ~np.isnan(s)
        auc, ap = auc_ap(y_true[valid], s[valid])
        natural[f"{name}_auc"] = auc
        natural[f"{name}_ap"] = ap

    # --- energy matched ---
    phys_ids = [r["annotation_id"] for r in preds if r["y"] == "1"]
    env_ids = [r["annotation_id"] for r in preds if r["y"] == "0"]
    by_id = {r["annotation_id"]: r for r in preds}
    phys_e = [by_id[c]["e_sigma"] for c in phys_ids]
    env_e = [by_id[c]["e_sigma"] for c in env_ids]
    pairs = match_equal_energy_pairs(np.log(np.array(phys_e) + 1e-6).tolist(), np.log(np.array(env_e) + 1e-6).tolist(),
                                      absolute_tolerance=CONFIG.energy_match_absolute_tolerance, relative_tolerance=CONFIG.energy_match_relative_tolerance)
    area_pairs = []
    for p in pairs:
        pr, nr = by_id[phys_ids[p.physical_id]], by_id[env_ids[p.environment_id]]
        if abs(np.log(pr["area"] + 1e-6) - np.log(nr["area"] + 1e-6)) <= CONFIG.area_log_match_tolerance:
            area_pairs.append(p)
    energy_ids = sorted({phys_ids[p.physical_id] for p in pairs} | {env_ids[p.environment_id] for p in pairs})
    area_ids = sorted({phys_ids[p.physical_id] for p in area_pairs} | {env_ids[p.environment_id] for p in area_pairs})

    def scored_subset(ids, label):
        idx = [i for i, r in enumerate(preds) if r["annotation_id"] in ids]
        out = {"population_control": label, "n": len(idx)}
        for name, s in (("M0", m0), ("M1", m1), ("M2", m2)):
            sub_y, sub_s = y_true[idx], s[idx]
            valid = ~np.isnan(sub_s)
            auc, ap = auc_ap(sub_y[valid], sub_s[valid])
            out[f"{name}_auc"] = auc
            out[f"{name}_ap"] = ap
        return out

    energy_matched = scored_subset(energy_ids, "energy_matched")
    energy_area_matched = scored_subset(area_ids, "energy_area_matched")
    regime_matched = {"population_control": "energy_area_regime_matched", "status": "NOT_POWERED_FOR_REGIME_MATCHED",
                       "reason": "no regime context computed for these 140 candidates; locality is already analytically NOT_POWERED (N_min=75 > 52 total events) -- energy+area is primary per spec section 22's own instruction"}

    all_results = [natural, energy_matched, energy_area_matched]
    with (HERE / "h5_energy_matched_results.csv").open("w", newline="") as fh:
        fieldnames = sorted({k for r in all_results for k in r})
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_results:
            writer.writerow({k: r.get(k, "") for k in fieldnames})
    with (HERE / "h5_energy_area_matched_results.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(energy_area_matched.keys()))
        writer.writeheader()
        writer.writerow(energy_area_matched)
    with (HERE / "h5_energy_area_regime_matched_results.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(regime_matched.keys()))
        writer.writeheader()
        writer.writerow(regime_matched)
    print(f"natural: M0={natural['M0_auc']:.4f} M1={natural['M1_auc']:.4f} M2={natural['M2_auc']:.4f}", flush=True)
    print(f"energy_matched (n={energy_matched['n']}): M0={energy_matched['M0_auc']:.4f} M1={energy_matched['M1_auc']:.4f} M2={energy_matched['M2_auc']:.4f}", flush=True)
    print(f"energy_area_matched (n={energy_area_matched['n']}): M0={energy_area_matched['M0_auc']:.4f} M1={energy_area_matched['M1_auc']:.4f} M2={energy_area_matched['M2_auc']:.4f}", flush=True)

    # --- Section 23/31: event-grouped (== candidate-grouped, 1:1 here) paired bootstrap, H5-A primary ---
    rng = np.random.default_rng(CONFIG.bootstrap_seed)
    n = len(preds)
    idx_all = np.arange(n)
    boot_deltas_a, boot_deltas_b = [], []
    valid_m2 = ~np.isnan(m2)
    for _ in range(CONFIG.bootstrap_n_replicates):
        sample = rng.choice(idx_all, size=n, replace=True)
        y_s = y_true[sample]
        if len(set(y_s)) < 2:
            continue
        auc0, _ = auc_ap(y_s, m0[sample])
        auc1, _ = auc_ap(y_s, m1[sample])
        boot_deltas_a.append(auc1 - auc0)
        m2_sample_mask = valid_m2[sample]
        if m2_sample_mask.sum() > 4 and len(set(y_s[m2_sample_mask])) > 1:
            auc1s, _ = auc_ap(y_s[m2_sample_mask], m1[sample][m2_sample_mask])
            auc2s, _ = auc_ap(y_s[m2_sample_mask], m2[sample][m2_sample_mask])
            boot_deltas_b.append(auc2s - auc1s)

    def summarize(deltas, observed):
        arr = np.array(deltas)
        ci_low, ci_high = np.quantile(arr, [0.025, 0.975])
        p = float(2 * min(np.mean(arr <= 0), np.mean(arr >= 0)))
        return {"observed_delta": observed, "ci_95_low": float(ci_low), "ci_95_high": float(ci_high), "bootstrap_p_value": p, "n_bootstrap_replicates": len(arr)}

    obs_a = natural["M1_auc"] - natural["M0_auc"]
    obs_b = natural["M2_auc"] - natural["M1_auc"]
    summary_a = summarize(boot_deltas_a, obs_a)
    summary_b = summarize(boot_deltas_b, obs_b)
    with (HERE / "bootstrap_results.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["comparison"] + list(summary_a.keys()))
        writer.writeheader()
        writer.writerow({"comparison": "H5-A_M1_vs_M0 (PRIMARY)", **summary_a})
        writer.writerow({"comparison": "H5-B_M2_vs_M1", **summary_b})
    print(f"H5-A bootstrap: delta={summary_a['observed_delta']:+.4f} CI=({summary_a['ci_95_low']:.4f},{summary_a['ci_95_high']:.4f}) p={summary_a['bootstrap_p_value']:.4g}", flush=True)
    print(f"H5-B bootstrap: delta={summary_b['observed_delta']:+.4f} CI=({summary_b['ci_95_low']:.4f},{summary_b['ci_95_high']:.4f}) p={summary_b['bootstrap_p_value']:.4g}", flush=True)

    # --- Section 23: matched-cause direct test on energy+area-matched pairs, P[d_F>0]>0.5 ---
    matched_pair_rows = []
    for p in area_pairs:
        pid, nid = phys_ids[p.physical_id], env_ids[p.environment_id]
        d_f = float(by_id[pid]["M1"]) - float(by_id[nid]["M1"])
        matched_pair_rows.append({"physical_id": pid, "environment_id": nid, "d_f": d_f})
    if matched_pair_rows:
        d_f_arr = np.array([r["d_f"] for r in matched_pair_rows])
        p_positive = float(np.mean(d_f_arr > 0))
        rng2 = np.random.default_rng(CONFIG.sampling_seed)
        boot_p = np.array([float(np.mean(d_f_arr[rng2.integers(0, len(d_f_arr), size=len(d_f_arr))] > 0)) for _ in range(CONFIG.bootstrap_n_replicates)])
        ci_low, ci_high = np.quantile(boot_p, [0.025, 0.975])
        with (HERE / "h5_matched_cause_tests.csv").open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=["n_pairs", "P_d_F_gt_0", "ci_95_low", "ci_95_high", "claim_supported"])
            writer.writeheader()
            writer.writerow({"n_pairs": len(matched_pair_rows), "P_d_F_gt_0": p_positive, "ci_95_low": float(ci_low), "ci_95_high": float(ci_high), "claim_supported": bool(ci_low > 0.5)})
        print(f"Matched-cause test (M1 margins): P[d_F>0]={p_positive:.3f} CI=({ci_low:.3f},{ci_high:.3f}) n_pairs={len(matched_pair_rows)}", flush=True)
    else:
        with (HERE / "h5_matched_cause_tests.csv").open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=["n_pairs", "status"])
            writer.writeheader()
            writer.writerow({"n_pairs": 0, "status": "NOT_POWERED"})

    # --- Section 33: magnitude/area confound audit ---
    log_e_sigma = np.log(np.array([by_id[r["annotation_id"]]["e_sigma"] for r in preds]) + 1e-6)
    log_area = np.log(np.array([by_id[r["annotation_id"]]["area"] for r in preds]) + 1e-6)
    corr_rows = []
    with (HERE / "h5_energy_components.csv").open() as fh:
        energy_by_id = {r["annotation_id"]: r for r in csv.DictReader(fh)}
    with (HERE / "h5_energy_composition.csv").open() as fh:
        comp_by_id = {r["annotation_id"]: r for r in csv.DictReader(fh)}
    with (HERE / "h5_localization_features.csv").open() as fh:
        loc_by_id = {r["annotation_id"]: r for r in csv.DictReader(fh)}
    with (HERE / "h5_scale_geometry.csv").open() as fh:
        scale_by_id = {r["annotation_id"]: r for r in csv.DictReader(fh)}
    with (HERE / "h5_ret_cov_features.csv").open() as fh:
        retcov_by_id = {r["annotation_id"]: r for r in csv.DictReader(fh)}
    source_map = {"E_L": energy_by_id, "E_R": energy_by_id, "E_G": energy_by_id, "E_chrom": energy_by_id,
                  "eta_L": comp_by_id, "eta_R": comp_by_id, "eta_G": comp_by_id, "eta_C": comp_by_id,
                  "Q_L": loc_by_id, "Q_R": loc_by_id, "Q_G": loc_by_id, "Q_C": loc_by_id,
                  "H_L_scale": scale_by_id, "H_R_scale": scale_by_id, "Gamma_L": scale_by_id, "Gamma_R": scale_by_id,
                  "z_ret_cov_0": retcov_by_id, "z_ret_cov_1": retcov_by_id, "z_ret_cov_2": retcov_by_id, "z_ret_cov_3": retcov_by_id,
                  "h_lambda": retcov_by_id, "r_eff": retcov_by_id, "a_lambda": retcov_by_id, "c_lambda": retcov_by_id}
    for feat in X_E_NAMES + X_O_NAMES:
        src = source_map[feat]
        vals = []
        for r in preds:
            row = src.get(r["annotation_id"])
            v = row.get(feat) if row else None
            vals.append(float(v) if v not in (None, "", "True", "False") else np.nan)
        vals = np.array(vals)
        valid = np.isfinite(vals)
        if valid.sum() < 5:
            corr_rows.append({"feature": feat, "spearman_rho_vs_log_E_Sigma": "", "spearman_rho_vs_log_A_C": "", "magnitude_or_area_confound": "NOT_POWERED"})
            continue
        rho_e, _ = spearmanr(vals[valid], log_e_sigma[valid])
        rho_a, _ = spearmanr(vals[valid], log_area[valid])
        flag = abs(rho_e) > 0.5 or abs(rho_a) > 0.5
        corr_rows.append({"feature": feat, "spearman_rho_vs_log_E_Sigma": float(rho_e), "spearman_rho_vs_log_A_C": float(rho_a), "magnitude_or_area_confound": "MAGNITUDE_OR_AREA_CONFOUND" if flag else "ok"})
    with (HERE / "h5_feature_correlations.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(corr_rows[0].keys()))
        writer.writeheader()
        writer.writerows(corr_rows)
    print("Wrote h5_feature_correlations.csv:", flush=True)
    for r in corr_rows:
        print(f"  {r['feature']}: rho_E={r['spearman_rho_vs_log_E_Sigma']} rho_A={r['spearman_rho_vs_log_A_C']} {r['magnitude_or_area_confound']}", flush=True)


if __name__ == "__main__":
    main()
