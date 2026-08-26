# Validation Methodology: H5 — Regime-Conditioned Residual Energy Decomposition

## 1. What this experiment is, and why it stops early

H5 asks whether the *composition* of residual change-energy across illumination,
reflectance, structural, chromatic, and multi-scale channels — not just its magnitude —
carries information about the true **cause** of a change (`ENVIRONMENT` vs.
`FOREIGN_OBJECT` vs. `MATERIAL_CHANGE` vs. `STATIC_STRUCTURE` vs. `SKIP` vs. `UNKNOWN`).

This is a fundamentally different kind of ground truth than every prior experiment in this
lineage used. `obstruction_gt_v1`/`native_v1`/the tournament/the confirmatory re-test all
reused an EXISTING human-drawn Datumaro annotation (`person`/`obstruction` bounding boxes,
provided by the user). **No such annotation exists for "cause of change."** H4's own
`A15_final`/`env_state`/`skip_state` are the system's own internal decision logic, not
independent human judgment — spec section 3 explicitly forbids using them as H5's GT, exactly
the discipline the entire real-GT lineage in this project has been built around (H4-proxy
labels were already shown, twice, not to reliably reflect genuine object presence).

**Spec section 41 is explicit about this exact situation**: if human ENV/FOD labels are not
yet frozen, `STOP_AFTER_DATASET_BUILD` — do not train on substitutes. This experiment follows
that instruction precisely: it builds Stage A (the annotation dataset and infrastructure)
completely and correctly, then stops, honestly, before any feature engineering or modeling.

## 2. What was built (Stage A, sections 2, 4-7)

- `H5_FREEZE.json`: freezes RF threshold, reference image hash, registration/candidate-
  generation configuration, router thresholds, and — importantly — the Retinex scale
  configuration to reuse. A real, existing frozen classical Multi-Scale Retinex
  implementation was found in `candidate_attention/rfdetr_rtdetr_retinex_encoders.py`
  (`RETINEX_SCALE_FRACTIONS = {"small": 0.01, "medium": 0.05, "large": 0.20}`, size-relative
  Gaussian sigmas, deterministic, no learned model) — reused verbatim per the spec's own
  preference, rather than inventing new absolute-pixel sigma values.
- `build_h5_annotation_dataset.py`: samples 140 INDEPENDENT EVENTS (never raw frames) from
  the full candidate population (all 4 videos, 6,531 total events), stratified across 7
  buckets for coverage diversity — normal operation, illumination transition, persistent
  environmental change, high dynamic background, skip activity, object-video candidates, and
  an extreme-illumination/glare proxy. **Bucket membership is sampling metadata only** —
  built from H4's own `env_state`/`skip_state` and router-context signals, exactly the same
  "context, never GT" discipline the router itself follows — never written into the
  manifest's own label columns (contract-tested).
- For each sampled event, the identical frozen `RegionTracker` was re-walked (same
  determinism-checked pattern as every prior experiment) to recover the candidate's real
  native-pixel bounding box (100% recovery rate, 140/140) for accurate visualization —
  not approximated or omitted.
- `annotation_ui/*.png`: one montage per sampled event — reference frame, current frame with
  candidate box, and a 7-frame filmstrip (3 before, the candidate frame, 3 after) for
  temporal context. Future frames are explicitly for the human annotator's own judgment only
  — never a model feature (spec section 5's own rule).
- `H5_ANNOTATION_PROTOCOL.md`: the labeling instructions (label set, subtype taxonomy,
  confidence field, and explicit anti-shortcut rules — never infer from video identity or
  sampling bucket).
- `freeze_human_gt.py` / `run_h5_modeling.py`: the freeze gate and its own enforcement —
  running `run_h5_modeling.py` today aborts with `STOP_AFTER_DATASET_BUILD`, a real,
  executable check, not just a documented intention (contract-tested).

## 3. Update: human annotation completed, sections 8-39 now built

The human annotation pass was completed (140/140 labeled) and frozen
(`h5_human_gt_frozen.csv`, SHA256 `461059af...`). Per an explicit instruction given during
this build ("all material change is foreign object"), `MATERIAL_CHANGE` is merged into
`FOREIGN_OBJECT` for the primary test population (`assemble_h5_population.py`, disclosed,
never rewriting the frozen GT itself) — giving a 52-candidate primary population (15
`ENVIRONMENT` / 37 `FOREIGN_OBJECT`-merged).

Sections 8-39 were then implemented: Retinex decomposition (reusing the frozen classical MSR
formula and scale config from `candidate_attention/rfdetr_rtdetr_retinex_encoders.py`, at the
reference image's own native 640x360 resolution — there is no higher-resolution frozen
reference to compare against), decomposed energy/composition/localization/scale-geometry/
`Z_RET_COV` features, the M0/M1/M2 model ladder (Leave-One-Out CV, a disclosed deviation from
"5 folds" given the small sample), the H5-A/B/C ablations, matching controls, the matched-
cause test, the dual environmental/FOD evidence stage, and the confound/safety audits.

**The single most important finding is not in the spec's own claim matrix**: a trivial
video-identity-only rule achieves 98.1% accuracy on this exact 52-candidate sample. See
`RESULTS_H5.md` for the full, confound-first writeup.

## 4. What remains deliberately not built

Per spec section 36's own explicit instruction, no next-generation representation (Hamilton/
quaternion/SPD-manifold/new kernel/learned embedding) is proposed as a follow-on, regardless
of this experiment's own verdict. The correctly-scoped next step is more, better-balanced
annotation data on the representation already built here — not new theory.
