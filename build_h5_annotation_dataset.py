#!/usr/bin/env python3
"""Stage A (spec sections 4-5): builds the blinded human-cause-GT annotation dataset. NO
model fitting, NO Retinex feature computation, NO GT assignment happens here -- this script
only SAMPLES candidates (by independent event, never raw frame) and renders visualizations
for a human annotator.

**Source/context is used ONLY to stratify sampling for diversity, never to assign a label**
(spec section 4's own explicit rule) -- `env_state`/`skip_state` (H4's own witnesses,
read-only) and router-context raw signals (`dynamic_raw`, `d_l_global`) serve only as
sampling metadata here, exactly as the earlier real-GT experiments used them for regime
ROUTING, never as ground truth. The resulting manifest's own `label`/`subtype`/`confidence`
columns are all `UNLABELED` -- this script cannot and must not fill them in.

Reuses (read-only): `railway_v1/candidate_attention/rfdetr_h4_region_track.py` candidate_id
convention, `railway_v1/candidate_router_features.csv` (the full candidate population, all 4
videos -- NOT the Datumaro-restricted subset the earlier real-GT experiments used), H4's own
`h4_fusion.csv` for env_state/skip_state (sampling metadata only).

Writes `h5_annotation_manifest.csv` and one visualization PNG per sampled event in
`annotation_ui/`.
"""
from __future__ import annotations

import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
RAILWAY = HERE.parent / "rfdetr_h4_local_hyperplane_railway_v1"
H4 = HERE.parent / "rfdetr_h4_selective_ssm_v1"
V3 = HERE.parent / "rfdetr_ckes_dppd_environment_v3"
ROOT = HERE.parents[1]
sys.path.insert(0, str(RAILWAY))
sys.path.insert(0, str(ROOT))

from lh_config import CONFIG, TAU_RF  # noqa: E402
from candidate_attention.rfdetr_h4_region_track import RegionTracker, region_track_for_candidate  # noqa: E402

VIDEO_PATHS = {
    "NORMAL_VIDEO": ROOT / "video/cam04_AM05-09_20260721_050000_seg1.mp4",
    "OBJECT_VIDEO_1": ROOT / "video/cam04_44m00s_50m00s.mp4",
    "OBJECT_VIDEO_2": ROOT / "video/ch4_113020_114530_raw.mp4",
    "OBJECT_VIDEO_3": ROOT / "video/recovered_cam04.mp4",
}
GRID = 80
NATIVE_W, NATIVE_H = 3840, 2160
N_PER_BUCKET = 20
CONTEXT_FRAMES = 3  # prev/next N sample_index steps in the filmstrip
ANNOTATION_UI = HERE / "annotation_ui"
ANNOTATION_UI.mkdir(exist_ok=True)


def event_id_for(video_id: str, track_id: str) -> str:
    return f"{video_id}__{track_id}"


def load_candidates() -> list[dict]:
    with (RAILWAY / "candidate_router_features.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    with (H4 / "h4_fusion.csv").open() as fh:
        h4_lookup = {(r["video_id"], r["sample_index"], r["track_id"]): r for r in csv.DictReader(fh)}
    for r in rows:
        h4_row = h4_lookup.get((r["video_id"], r["sample_index"], r["track_id"]))
        r["env_state"] = h4_row["env_state"] if h4_row else ""
        r["skip_state"] = h4_row["skip_state"] if h4_row else ""
    return rows


def build_events(rows: list[dict]) -> dict[str, list[dict]]:
    events: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        events[event_id_for(r["video_id"], r["track_id"])].append(r)
    for eid in events:
        events[eid].sort(key=lambda r: int(r["sample_index"]))
    return events


def event_summary(event_rows: list[dict]) -> dict:
    env_states = [r["env_state"] for r in event_rows if r["env_state"]]
    skip_states = [r["skip_state"] for r in event_rows if r["skip_state"]]
    dynamic_vals = [float(r["dynamic_raw"]) for r in event_rows if r["dynamic_available"] == "True" and r["dynamic_raw"] not in ("", None)]
    illum_vals = [float(r["d_l_global"]) for r in event_rows if r["illum_available"] == "True" and r["d_l_global"] not in ("", None)]
    reg_valid_frac = float(np.mean([r["registration_valid"] == "True" for r in event_rows]))

    def mode(values):
        if not values:
            return ""
        counts = defaultdict(int)
        for v in values:
            counts[v] += 1
        return max(counts, key=counts.get)

    return {
        "video_id": event_rows[0]["video_id"],
        "dominant_env_state": mode(env_states), "dominant_skip_state": mode(skip_states),
        "mean_dynamic_raw": float(np.mean(dynamic_vals)) if dynamic_vals else None,
        "mean_d_l_global": float(np.mean(illum_vals)) if illum_vals else None,
        "registration_valid_fraction": reg_valid_frac,
        "n_observations": len(event_rows),
        "representative_row": event_rows[len(event_rows) // 2],  # temporally central observation
    }


def stratify(events: dict[str, dict]) -> dict[str, list[str]]:
    """Buckets are used ONLY to diversify sampling coverage -- never to assign GT."""
    dynamic_all = sorted(s["mean_dynamic_raw"] for s in events.values() if s["mean_dynamic_raw"] is not None)
    illum_all = sorted(s["mean_d_l_global"] for s in events.values() if s["mean_d_l_global"] is not None)
    dynamic_p80 = dynamic_all[int(0.8 * len(dynamic_all))] if dynamic_all else float("inf")
    illum_p90 = illum_all[int(0.9 * len(illum_all))] if illum_all else float("inf")
    illum_p10 = illum_all[int(0.1 * len(illum_all))] if illum_all else float("-inf")

    buckets: dict[str, list[str]] = defaultdict(list)
    for eid, s in events.items():
        if s["video_id"] == "NORMAL_VIDEO" and s["dominant_env_state"] == "ENV_STABLE" and s["dominant_skip_state"] == "SKIP_ABSENT":
            buckets["NORMAL_OPERATIONAL"].append(eid)
        if s["dominant_env_state"] == "ENV_TRANSITION":
            buckets["ILLUMINATION_TRANSITION"].append(eid)
        if s["dominant_env_state"] == "ENV_PERSISTENT":
            buckets["PERSISTENT_ENV_CHANGE"].append(eid)
        if s["mean_dynamic_raw"] is not None and s["mean_dynamic_raw"] >= dynamic_p80:
            buckets["HIGH_DYNAMIC_BACKGROUND"].append(eid)
        if s["dominant_skip_state"] in ("SKIP_TRANSIT", "SKIP_STALLED", "SKIP_ENTERING", "SKIP_EXITING"):
            buckets["SKIP_ACTIVITY"].append(eid)
        if s["video_id"] != "NORMAL_VIDEO":
            buckets["OBJECT_VIDEO_CANDIDATE"].append(eid)
        if s["mean_d_l_global"] is not None and (s["mean_d_l_global"] >= illum_p90 or s["mean_d_l_global"] <= illum_p10):
            buckets["EXTREME_ILLUMINATION_GLARE_PROXY"].append(eid)
    return buckets


def sample_events(buckets: dict[str, list[str]], seed: int = 0) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    chosen: list[tuple[str, str]] = []
    already_chosen: set[str] = set()
    for bucket_name in sorted(buckets.keys()):
        pool = [e for e in buckets[bucket_name] if e not in already_chosen]
        rng.shuffle(pool)
        picked = pool[:N_PER_BUCKET]
        for eid in picked:
            chosen.append((bucket_name, eid))
            already_chosen.add(eid)
    return chosen


def read_frame(cap: cv2.VideoCapture, raw_frame: int) -> np.ndarray | None:
    cap.set(cv2.CAP_PROP_POS_FRAMES, raw_frame)
    ok, frame = cap.read()
    return frame if ok else None


def recover_blob_bboxes(video_id: str, needed: set[tuple[int, int]]) -> dict[tuple[int, int], tuple[float, float, float, float]]:
    """Re-walks the IDENTICAL frozen tracker (same code/config as every real-GT experiment in
    this lineage) ONLY to recover native-pixel bboxes for the specific (sample_index,
    track_id) pairs already selected by sampling -- never used to generate new candidates or
    change which events were sampled."""
    from candidate_attention.rfdetr_strg_descriptor import F_C_CHANNELS
    channel_dirs = {"d_l": V3, "d_b": V3, "d_r": V3, "d_g": H4}
    channel_arrays = {name: np.load(channel_dirs[name] / f"cached_maps/{video_id}/{name}_80x80_float16.npy", mmap_mode="r") for name in F_C_CHANNELS}
    d_rf = np.load(V3 / f"cached_maps/{video_id}/d_rf_80x80_float16.npy", mmap_mode="r")
    tracker = RegionTracker(grid_size=CONFIG.grid_size, union_window_frames=CONFIG.region_union_window_frames, dilation_cells=CONFIG.region_dilation_cells, retire_frames=CONFIG.region_retire_frames)
    scale_x, scale_y = NATIVE_W / GRID, NATIVE_H / GRID
    max_i = max(i for i, _ in needed) + 1
    out = {}
    for i in range(min(max_i, d_rf.shape[0])):
        rf_active = np.asarray(d_rf[i], np.float32) >= TAU_RF
        assignments = tracker.step(rf_active, i)
        if not assignments:
            continue
        raw_count, raw_labels = cv2.connectedComponents(rf_active.astype(np.uint8), connectivity=8)
        tracks_with_fresh: set[int] = set()
        for raw_cid in range(1, raw_count):
            matched = region_track_for_candidate(raw_labels == raw_cid, assignments)
            if matched is not None:
                tracks_with_fresh.add(matched)
        for a in assignments:
            if a.track_id not in tracks_with_fresh or (i, a.track_id) not in needed:
                continue
            if not np.any(a.blob_mask):
                continue
            ys, xs = np.nonzero(a.blob_mask)
            out[(i, a.track_id)] = (xs.min() * scale_x, ys.min() * scale_y, (xs.max() + 1) * scale_x, (ys.max() + 1) * scale_y)
    return out


def render_annotation_image(video_id: str, cap: cv2.VideoCapture, reference_bgr: np.ndarray, rep_row: dict, bbox: tuple | None, out_path: Path) -> bool:
    sample_index = int(rep_row["sample_index"])
    raw_frame = sample_index * 4
    current = read_frame(cap, raw_frame)
    if current is None:
        return False

    current_annotated = current.copy()
    if bbox is not None:
        x0, y0, x1, y1 = [int(v) for v in bbox]
        cv2.rectangle(current_annotated, (x0, y0), (x1, y1), (0, 0, 255), 6)
    cv2.putText(current_annotated, f"{video_id} sample_index={sample_index} track={rep_row['track_id']}",
                (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 3)

    ref_small = cv2.resize(reference_bgr, (640, 360))
    cur_small = cv2.resize(current_annotated, (640, 360))
    top_row = np.hstack([ref_small, cur_small])
    cv2.putText(top_row, "REFERENCE", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(top_row, "CURRENT", (650, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    # filmstrip: prev N / candidate frame / next N sample_index steps
    thumbs = []
    for offset in range(-CONTEXT_FRAMES, CONTEXT_FRAMES + 1):
        raw = (sample_index + offset) * 4
        if raw < 0:
            thumbs.append(np.zeros((120, 213, 3), np.uint8))
            continue
        frame = read_frame(cap, raw)
        thumb = cv2.resize(frame, (213, 120)) if frame is not None else np.zeros((120, 213, 3), np.uint8)
        if offset == 0:
            cv2.rectangle(thumb, (0, 0), (212, 119), (0, 255, 255), 4)
        thumbs.append(thumb)
    filmstrip = np.hstack(thumbs)
    filmstrip_padded = np.zeros((120, top_row.shape[1], 3), np.uint8)
    filmstrip_padded[:, : filmstrip.shape[1]] = filmstrip[:, : top_row.shape[1]]

    montage = np.vstack([top_row, filmstrip_padded])
    return cv2.imwrite(str(out_path), montage)


def main() -> None:
    print("Loading full candidate population (all 4 videos)...", flush=True)
    rows = load_candidates()
    print(f"{len(rows)} candidate rows loaded.", flush=True)
    events = build_events(rows)
    print(f"{len(events)} independent events (video_id__track_id).", flush=True)
    summaries = {eid: event_summary(rows_) for eid, rows_ in events.items()}
    buckets = stratify(summaries)
    for name, ids in sorted(buckets.items()):
        print(f"  bucket {name}: {len(ids)} candidate events available", flush=True)

    sampled = sample_events(buckets, seed=0)
    print(f"Sampled {len(sampled)} events total across {len(buckets)} buckets (cap {N_PER_BUCKET}/bucket).", flush=True)

    needed_by_video: dict[str, set[tuple[int, int]]] = defaultdict(set)
    for _, eid in sampled:
        rep_row = summaries[eid]["representative_row"]
        needed_by_video[summaries[eid]["video_id"]].add((int(rep_row["sample_index"]), int(rep_row["track_id"])))

    bboxes: dict[str, dict[tuple[int, int], tuple]] = {}
    for video_id, needed in needed_by_video.items():
        print(f"Recovering blob bboxes for {video_id} ({len(needed)} needed)...", flush=True)
        bboxes[video_id] = recover_blob_bboxes(video_id, needed)
        print(f"  recovered {len(bboxes[video_id])}/{len(needed)}.", flush=True)

    caps: dict[str, cv2.VideoCapture] = {}
    references: dict[str, np.ndarray] = {}
    reference_bgr_master = cv2.imread(str(V3 / "normal_train_fused_reference_15.png"))

    manifest_rows = []
    n_rendered = 0
    for idx, (bucket_name, eid) in enumerate(sampled):
        summary = summaries[eid]
        video_id = summary["video_id"]
        rep_row = summary["representative_row"]
        if video_id not in caps:
            caps[video_id] = cv2.VideoCapture(str(VIDEO_PATHS[video_id]))
            references[video_id] = reference_bgr_master  # same single frozen reference for all videos, per railway_v1's own convention
        annotation_id = f"H5_{idx:04d}_{bucket_name}"
        out_path = ANNOTATION_UI / f"{annotation_id}.png"
        bbox = bboxes[video_id].get((int(rep_row["sample_index"]), int(rep_row["track_id"])))
        ok = render_annotation_image(video_id, caps[video_id], references[video_id], rep_row, bbox, out_path)
        if ok:
            n_rendered += 1

        manifest_rows.append({
            "annotation_id": annotation_id, "candidate_id": f"{video_id}__{rep_row['sample_index']}__{rep_row['track_id']}",
            "event_id": eid, "video_id": video_id, "frame_index": rep_row["sample_index"],
            "timestamp": rep_row["time_seconds"], "sampling_bucket": bucket_name,
            "candidate_bbox": str(tuple(round(float(v), 1) for v in bbox)) if bbox is not None else "", "candidate_area": rep_row["area_80"],
            "reference_path": str(V3 / "normal_train_fused_reference_15.png"),
            "current_path": "", "candidate_mask_path": "",
            "context_clip_path": str(out_path) if ok else "",
            "label": "UNLABELED", "subtype": "UNLABELED", "confidence": "UNLABELED", "notes": "",
        })
        if (idx + 1) % 20 == 0:
            print(f"  rendered {idx + 1}/{len(sampled)}...", flush=True)

    with (HERE / "h5_annotation_manifest.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)
    print(f"\nWrote h5_annotation_manifest.csv: {len(manifest_rows)} rows ({n_rendered} visualizations rendered).", flush=True)
    print("ALL label/subtype/confidence columns are UNLABELED -- this script assigns NO ground truth.", flush=True)


if __name__ == "__main__":
    main()
