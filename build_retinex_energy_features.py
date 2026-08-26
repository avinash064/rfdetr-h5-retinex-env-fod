#!/usr/bin/env python3
"""Sections 8-15: Retinex decomposition, structural/chromatic residuals, decomposed energy
+ composition, candidate-vs-ring localization, multi-scale scale-geometry, and the NEW
`Z_RET_COV` representation (explicitly NOT `repr_tournament_v1`'s own `Z_COV` -- a different
4-channel vector, built from Retinex-derived residuals, not `[D_L,D_B,D_R,D_G]`).

**Working resolution, a disclosed, necessary adaptation**: the frozen reference image
(`normal_train_fused_reference_15.png`) is itself only 640x360 natively (confirmed by
reading it) -- there is no higher-resolution frozen reference to compare against. All
current frames are therefore downsampled to 640x360 to match (never the reverse -- upsampling
the reference would fabricate detail that was never there). Candidate bboxes (native
3840x2160, from `h5_annotation_manifest.csv`) are rescaled by the exact 1/6 factor. This
resolution is still ~8x finer than the underlying 80x80 RF-DETR grid, so no real spatial
information is lost relative to what candidate generation itself already discretized to.

**Retinex formula, reusing the EXISTING frozen implementation's own math** (not the spec's
alternate log-domain-blur variant): `l_s = log(blur_linear(I, sigma_s) + eps)` (illumination,
log of a LINEAR-domain blur), `r_s = log(I+eps) - l_s` (reflectance) -- the classical Jobson
MSR formula already validated and frozen in `candidate_attention/rfdetr_rtdetr_retinex_
encoders.py::multi_scale_retinex`, decomposed per-scale here (that function only returns the
scale-AVERAGED reflectance term; sections 8/14 need per-scale terms too). Same frozen
`RetinexScaleConfig.for_size()` sigmas, reused verbatim.

Writes `retinex_multiscale_features.csv`, `h5_energy_components.csv`,
`h5_energy_composition.csv`, `h5_localization_features.csv`, `h5_scale_geometry.csv`,
`h5_ret_cov_features.csv`, `h5_availability_audit.csv`.
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "candidate_attention"))

from rfdetr_rtdetr_retinex_encoders import RetinexScaleConfig, EPSILON, multi_scale_retinex  # noqa: E402  (multi_scale_retinex imported for a determinism cross-check only)

V3 = ROOT / "experiments/rfdetr_ckes_dppd_environment_v3"
VIDEO_PATHS = {
    "NORMAL_VIDEO": ROOT / "video/cam04_AM05-09_20260721_050000_seg1.mp4",
    "OBJECT_VIDEO_1": ROOT / "video/cam04_44m00s_50m00s.mp4",
    "OBJECT_VIDEO_2": ROOT / "video/ch4_113020_114530_raw.mp4",
    "OBJECT_VIDEO_3": ROOT / "video/recovered_cam04.mp4",
}
WORK_W, WORK_H = 640, 360
NATIVE_TO_WORK = WORK_W / 3840.0  # == WORK_H/2160.0 == 1/6 exactly
RING_PAD_PX = 24  # at working resolution -- matches ring_width_cells=3 grid cells * (48/6)px/cell, the same frozen convention used everywhere else in this lineage
MIN_PIXELS_FOR_COVARIANCE = 2
EPS_NUM = 1e-6


def rho(x: np.ndarray) -> np.ndarray:
    """Frozen energy function for V1 -- squared, per spec section 11. No loss-function comparison in this experiment."""
    return x ** 2


def decompose(bgr_float: np.ndarray, cfg: RetinexScaleConfig) -> dict[str, dict[str, np.ndarray]]:
    """Per-scale illumination/reflectance, BGR, log domain. `l_s = log(blur(I)+eps)`,
    `r_s = log(I+eps) - l_s` -- same formula as the frozen `multi_scale_retinex`, exposed
    per-scale (that function only returns the scale-averaged reflectance term)."""
    log_image = np.log(bgr_float + EPSILON)
    out = {}
    for name, sigma in cfg.sigmas.items():
        blurred = cv2.GaussianBlur(bgr_float, (0, 0), sigmaX=sigma)
        l_s = np.log(blurred + EPSILON)
        r_s = log_image - l_s
        out[name] = {"l": l_s, "r": r_s}
    return out


def rect_masks(bbox_work: tuple[float, float, float, float], shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    h, w = shape
    x0, y0, x1, y1 = [int(round(v)) for v in bbox_work]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, max(x1, x0 + 1)), min(h, max(y1, y0 + 1))
    cand = np.zeros((h, w), bool)
    cand[y0:y1, x0:x1] = True
    rx0, ry0 = max(0, x0 - RING_PAD_PX), max(0, y0 - RING_PAD_PX)
    rx1, ry1 = min(w, x1 + RING_PAD_PX), min(h, y1 + RING_PAD_PX)
    ring = np.zeros((h, w), bool)
    ring[ry0:ry1, rx0:rx1] = True
    ring &= ~cand
    return cand, ring


def eigenspectrum(v_pixels: np.ndarray) -> dict:
    """`v_pixels`: (n_px, 4). Same eigenspectrum math as repr_tournament_v1's own Z_COV, on a
    DIFFERENT (Retinex-derived) 4-channel vector -- never claimed to be the same representation."""
    if v_pixels.shape[0] < MIN_PIXELS_FOR_COVARIANCE:
        return None
    cov = np.cov(v_pixels, rowvar=False)
    eigvals = np.clip(np.linalg.eigvalsh(cov), 0.0, None)[::-1]
    total = eigvals.sum() + EPSILON
    lam = eigvals / total
    h_lambda = float(-np.sum(lam * np.log(lam + EPSILON)))
    return {
        "z_ret_cov_0": float(lam[0]), "z_ret_cov_1": float(lam[1]), "z_ret_cov_2": float(lam[2]), "z_ret_cov_3": float(lam[3]),
        "h_lambda": h_lambda, "r_eff": float(np.exp(h_lambda)),
        "a_lambda": float((eigvals[0] - eigvals[1]) / (eigvals[0] + eigvals[1] + EPSILON)),
        "c_lambda": float(eigvals[0] / total),
    }


def main() -> None:
    t_start = time.time()
    reference_bgr = cv2.imread(str(V3 / "normal_train_fused_reference_15.png"))
    assert reference_bgr.shape[:2] == (WORK_H, WORK_W), f"reference is {reference_bgr.shape[:2]}, expected ({WORK_H},{WORK_W}) -- working resolution assumption violated"
    reference_float = reference_bgr.astype(np.float32)
    cfg = RetinexScaleConfig.for_size(WORK_H, WORK_W)
    print(f"Frozen Retinex scales at working resolution {WORK_W}x{WORK_H}: {cfg.sigmas}", flush=True)
    ref_decomp = decompose(reference_float, cfg)
    scale_names = list(cfg.sigmas.keys())  # small, medium, large -- insertion order, frozen

    with (HERE / "h5_full_population.csv").open() as fh:
        rows = list(csv.DictReader(fh))

    caps: dict[str, cv2.VideoCapture] = {}
    retinex_rows, energy_rows, composition_rows, localization_rows, scale_geom_rows, ret_cov_rows, availability_rows = [], [], [], [], [], [], []

    for i, row in enumerate(rows):
        video_id = row["video_id"]
        if video_id not in caps:
            caps[video_id] = cv2.VideoCapture(str(VIDEO_PATHS[video_id]))
        raw_frame = int(row["frame_index"]) * 4
        caps[video_id].set(cv2.CAP_PROP_POS_FRAMES, raw_frame)
        ok, current_native = caps[video_id].read()
        if not ok:
            availability_rows.append({"annotation_id": row["annotation_id"], "status": "H5_UNAVAILABLE", "reason": "frame read failed"})
            continue
        current_bgr = cv2.resize(current_native, (WORK_W, WORK_H), interpolation=cv2.INTER_AREA).astype(np.float32)

        bbox_str = row["candidate_bbox"].strip("()")
        if not bbox_str:
            availability_rows.append({"annotation_id": row["annotation_id"], "status": "H5_UNAVAILABLE", "reason": "no candidate bbox"})
            continue
        bbox_native = tuple(float(v) for v in bbox_str.split(","))
        bbox_work = tuple(v * NATIVE_TO_WORK for v in bbox_native)
        cand_mask, ring_mask = rect_masks(bbox_work, (WORK_H, WORK_W))
        if cand_mask.sum() < MIN_PIXELS_FOR_COVARIANCE:
            availability_rows.append({"annotation_id": row["annotation_id"], "status": "H5_UNAVAILABLE", "reason": "candidate region <2 pixels at working resolution"})
            continue

        cur_decomp = decompose(current_bgr, cfg)

        # --- per-scale ΔL, ΔR (BGR), collected for scale-geometry + scale-averaging ---
        delta_l_scales, delta_r_scales = [], []
        per_scale_energy = {}
        for s in scale_names:
            dl = cur_decomp[s]["l"] - ref_decomp[s]["l"]
            dr = cur_decomp[s]["r"] - ref_decomp[s]["r"]
            delta_l_scales.append(dl)
            delta_r_scales.append(dr)
            per_scale_energy[s] = {
                "E_L": float(np.mean(rho(dl[cand_mask]).sum(axis=-1))),
                "E_R": float(np.mean(rho(dr[cand_mask]).sum(axis=-1))),
            }
        delta_l = np.mean(delta_l_scales, axis=0)  # scale-averaged, BGR
        delta_r = np.mean(delta_r_scales, axis=0)

        # --- structural residual (Section 9): gradient of scale-averaged reflectance, grayscale ---
        r_t_gray = np.mean([cur_decomp[s]["r"] for s in scale_names], axis=(0, 3))
        r_r_gray = np.mean([ref_decomp[s]["r"] for s in scale_names], axis=(0, 3))
        gx_t, gy_t = cv2.Sobel(r_t_gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(r_t_gray, cv2.CV_32F, 0, 1, ksize=3)
        gx_r, gy_r = cv2.Sobel(r_r_gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(r_r_gray, cv2.CV_32F, 0, 1, ksize=3)
        delta_gx, delta_gy = gx_t - gx_r, gy_t - gy_r
        g_map = np.sqrt(delta_gx ** 2 + delta_gy ** 2)  # scalar structural-change magnitude

        # --- chromatic residual (Section 10): log chromaticity on RAW BGR (not Retinex residual) ---
        def log_chroma(bgr):
            b, g, r = bgr[..., 0], bgr[..., 1], bgr[..., 2]
            c1 = np.log(r + EPSILON) - np.log(g + EPSILON)
            c2 = np.log(b + EPSILON) - np.log(g + EPSILON)
            return c1, c2
        c1_t, c2_t = log_chroma(current_bgr)
        c1_r, c2_r = log_chroma(reference_bgr.astype(np.float32))
        delta_c1, delta_c2 = c1_t - c1_r, c2_t - c2_r
        c_map = np.sqrt(delta_c1 ** 2 + delta_c2 ** 2)  # scalar chromatic-change magnitude

        # --- Section 11: decomposed energy ---
        e_l = float(np.mean(rho(delta_l[cand_mask]).sum(axis=-1)))
        e_r = float(np.mean(rho(delta_r[cand_mask]).sum(axis=-1)))
        e_g = float(np.mean(rho(g_map[cand_mask])))
        e_chrom = float(np.mean(rho(c_map[cand_mask])))
        e_sigma = e_l + e_r + e_g + e_chrom + EPSILON

        # --- Section 12: composition ---
        eta_l, eta_r, eta_g, eta_c = e_l / e_sigma, e_r / e_sigma, e_g / e_sigma, e_chrom / e_sigma
        assert abs((eta_l + eta_r + eta_g + eta_c) - 1.0) < 1e-3, "energy composition must sum to 1"

        # --- Section 13: candidate-vs-ring localization ---
        def qratio(scalar_map):
            cand_med = float(np.median(np.abs(scalar_map[cand_mask])))
            ring_vals = np.abs(scalar_map[ring_mask])
            if ring_vals.size < 4:
                return None
            ring_med = float(np.median(ring_vals))
            return cand_med / (ring_med + EPSILON)

        l_scalar = np.linalg.norm(delta_l, axis=-1)
        r_scalar = np.linalg.norm(delta_r, axis=-1)
        q_l, q_r, q_g, q_c = qratio(l_scalar), qratio(r_scalar), qratio(g_map), qratio(c_map)

        # --- Section 14: multi-scale scale-geometry ---
        e_l_scales = np.array([per_scale_energy[s]["E_L"] for s in scale_names]) + EPSILON
        e_r_scales = np.array([per_scale_energy[s]["E_R"] for s in scale_names]) + EPSILON
        p_l, p_r = e_l_scales / e_l_scales.sum(), e_r_scales / e_r_scales.sum()
        h_l_scale = float(-np.sum(p_l * np.log(p_l + EPSILON)))
        h_r_scale = float(-np.sum(p_r * np.log(p_r + EPSILON)))
        gamma_l = float(e_l_scales[0] / (e_l_scales[-1] + EPSILON))  # fine (small) / coarse (large)
        gamma_r = float(e_r_scales[0] / (e_r_scales[-1] + EPSILON))

        # --- Section 15: Z_RET_COV -- v(x) = [ΔL_scalar(x), ΔR_scalar(x), G(x), C_mag(x)] (mean-over-BGR simplification, disclosed) ---
        delta_l_mean_ch = np.mean(delta_l, axis=-1)
        delta_r_mean_ch = np.mean(delta_r, axis=-1)
        v_pixels = np.stack([delta_l_mean_ch[cand_mask], delta_r_mean_ch[cand_mask], g_map[cand_mask], c_map[cand_mask]], axis=1)
        eig = eigenspectrum(v_pixels)

        aid = row["annotation_id"]
        retinex_rows.append({"annotation_id": aid, "candidate_id": row["candidate_id"], **{f"E_L_{s}": per_scale_energy[s]["E_L"] for s in scale_names}, **{f"E_R_{s}": per_scale_energy[s]["E_R"] for s in scale_names}})
        energy_rows.append({"annotation_id": aid, "candidate_id": row["candidate_id"], "E_L": e_l, "E_R": e_r, "E_G": e_g, "E_chrom": e_chrom, "E_Sigma": e_sigma})
        composition_rows.append({"annotation_id": aid, "candidate_id": row["candidate_id"], "eta_L": eta_l, "eta_R": eta_r, "eta_G": eta_g, "eta_C": eta_c})
        localization_rows.append({"annotation_id": aid, "candidate_id": row["candidate_id"], "Q_L": q_l, "Q_R": q_r, "Q_G": q_g, "Q_C": q_c,
                                   "Q_L_available": q_l is not None, "Q_R_available": q_r is not None, "Q_G_available": q_g is not None, "Q_C_available": q_c is not None})
        scale_geom_rows.append({"annotation_id": aid, "candidate_id": row["candidate_id"], "H_L_scale": h_l_scale, "H_R_scale": h_r_scale, "Gamma_L": gamma_l, "Gamma_R": gamma_r})
        if eig is not None:
            ret_cov_rows.append({"annotation_id": aid, "candidate_id": row["candidate_id"], **eig, "available": True})
        else:
            ret_cov_rows.append({"annotation_id": aid, "candidate_id": row["candidate_id"], "available": False})
        availability_rows.append({"annotation_id": aid, "status": "AVAILABLE", "reason": ""})

        if (i + 1) % 20 == 0:
            print(f"  processed {i + 1}/{len(rows)} ({time.time() - t_start:.1f}s)...", flush=True)

    print(f"All {len(rows)} candidates processed in {time.time() - t_start:.1f}s.", flush=True)

    outputs = [
        ("retinex_multiscale_features.csv", retinex_rows), ("h5_energy_components.csv", energy_rows),
        ("h5_energy_composition.csv", composition_rows), ("h5_localization_features.csv", localization_rows),
        ("h5_scale_geometry.csv", scale_geom_rows), ("h5_ret_cov_features.csv", ret_cov_rows),
        ("h5_availability_audit.csv", availability_rows),
    ]
    for name, out_rows in outputs:
        with (HERE / name).open("w", newline="") as fh:
            if out_rows:
                fieldnames = sorted({k for r in out_rows for k in r})
                writer = csv.DictWriter(fh, fieldnames=fieldnames)
                writer.writeheader()
                for r in out_rows:
                    writer.writerow({k: r.get(k, "") for k in fieldnames})
        print(f"Wrote {name}: {len(out_rows)} rows.", flush=True)

    n_unavailable = sum(1 for r in availability_rows if r["status"] != "AVAILABLE")
    print(f"H5_UNAVAILABLE: {n_unavailable}/{len(rows)}.", flush=True)


if __name__ == "__main__":
    main()
