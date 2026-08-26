# Results: H5 — Retinex Energy Decomposition for ENV-vs-FOD Separation

## Read this first: the headline number is confounded

A statistical rule using **only video identity** — "call it `FOREIGN_OBJECT` unless the
video is `NORMAL_VIDEO`" — gets **51/52 (98.1%) accuracy** on this exact sample. 14/15
`ENVIRONMENT` candidates came from `NORMAL_VIDEO`; 36/37 `FOREIGN_OBJECT`-merged candidates
came from `OBJECT_VIDEO_1/2/3`. There is no within-video contrast to test against (only 1
`FOREIGN_OBJECT` example exists in `NORMAL_VIDEO`; only 2 `ENVIRONMENT` examples exist across
all three object videos combined). **Every result below must be read through this lens** —
the strong statistics are real, but they cannot currently be distinguished from a
camera/sensor/compression-source classifier. See `h5_source_confound_audit.csv`.

## Verdict

```
overall_verdict_by_literal_criteria:  H5_ENERGY_DECOMPOSITION_SUPPORTED
confound_adjusted_verdict:            H5_ENERGY_DECOMPOSITION_UNRESOLVED_DUE_TO_SOURCE_CONFOUND
```

Both are reported (`verdict_h5.json`) rather than picking one — the numbers genuinely satisfy
spec section 39's stated bar, and the confound genuinely undermines trusting what that bar
was designed to detect. Resolving this requires a second, source-balanced annotation pass
(`ENVIRONMENT` examples from the object videos, `FOREIGN_OBJECT`/`MATERIAL_CHANGE` examples
from `NORMAL_VIDEO`), not more statistics on the current sample.

## Primary population (Section 3, with the user's own explicit merge rule)

Per direct instruction during this build ("all material change is foreign object"):
`FOREIGN_OBJECT_STATES = {FOREIGN_OBJECT, MATERIAL_CHANGE}`. The original frozen GT
(`h5_human_gt_frozen.csv`) is untouched; this merge is applied only when constructing
`h5_primary_population.csv` (`original_label` preserved alongside the merged `y_binary`).

| | n |
|---|---|
| `ENVIRONMENT` | 15 |
| `FOREIGN_OBJECT` (9 original `FOREIGN_OBJECT` + 28 `MATERIAL_CHANGE`) | 37 |
| Excluded (`STATIC_STRUCTURE`/`SKIP`/`UNKNOWN`) | 88 |

## H5-A: does decomposed energy composition beat raw magnitude?

| Population control | M0 (magnitude only) AUC | M1 (+ decomposed energy) AUC |
|---|---|---|
| Natural (n=52) | 0.651 | **0.932** |
| Energy-matched (n=44) | 0.506 | **0.915** |
| Energy+area-matched (n=34) | 0.457 (below chance) | **0.923** |

Event-grouped paired bootstrap: delta=**+0.281**, 95% CI **(0.110, 0.464)**, p≈0. Note how
`M0` — which uses exactly the energy/area quantities being matched on — collapses to chance
or below once matched, while `M1` stays strong; this is genuinely reassuring against a naive
"bigger candidates are just more likely to be objects" reading, but it does **not** address
the video-source confound above, which is orthogonal to energy/area matching entirely.

## H5-B: does localization/organization add value beyond energy composition?

`M2` (+ `Q_L/Q_R/Q_G/Q_C`, multi-scale entropy, `Z_RET_COV`) AUC = 0.908 vs `M1`'s 0.932 —
**delta = −0.023, CI (−0.094, 0.040), p = 0.47. Not significant.** Organization does not help
here; if anything it adds noise (24-dimensional feature space, 52 samples).

## H5-C/H5-F: locality — analytically NOT_POWERED

`N_min = 75` (frozen, never lowered) exceeds the entire 52-candidate primary population (52
unique events, confirmed 1:1 with candidates). No regime can ever be powered regardless of
assignment — local models are **provably identical** to global models here, not empirically
found to be similar. `predictions_local.csv` is byte-identical to `predictions_global.csv`.

## H5-G: matched-cause direct test

26 energy+area-matched (`FOREIGN_OBJECT`, `ENVIRONMENT`) pairs: `P[M1 margin favors FOD] =
0.962`, 95% CI (0.885, 1.000). Consistent with H5-A — again, consistent with either a genuine
physical signal or a source-confound signal.

## H5-J/H5-K: dual evidence families

Fit on the full 140-candidate population (not just the 52-candidate primary set — `STATIC_
STRUCTURE`/`SKIP`/`UNKNOWN` serve as genuine negatives for BOTH families, making `E_E`/`E_F`
non-complementary by construction, never `E_F = 1 - E_E`):

| State | n |
|---|---|
| `ENVIRONMENT_SUPPORTED` | 33 |
| `FOREIGN_OBJECT_SUPPORTED` | 33 |
| `ENV_FOD_CONFLICT` | 37 |
| `UNKNOWN` | 37 |

Precision against `original_label`: `ENVIRONMENT_SUPPORTED` = **21.2%**,
`FOREIGN_OBJECT_SUPPORTED` = **51.5%** — much weaker than the clean binary `M1` result. The
full population is harder (imbalanced, `SKIP`-dominated, 88/140 negative-for-both), and this
gap is reported honestly rather than smoothed over. 32 `SKIP`-labeled candidates show
elevated `E_F` (`SKIP_FOD_CONFLICT`) — never suppressed, per spec section 27.

## Safety metrics

| Model | FNR_FOD | FPR_ENV |
|---|---|---|
| M0 | 8.1% | 73.3% |
| M1 | **5.4%** | **26.7%** |
| M2 | 5.4% | 33.3% |

`M1` improves both axes over `M0` at the default threshold — but `M0`'s own calibration is
poor to begin with (heavily biased toward predicting the majority class under the 37:15
imbalance), so this comparison is weaker evidence than the AUC-based tests above.

## What would resolve the confound

A second annotation pass specifically targeting: `ENVIRONMENT` examples from `OBJECT_
VIDEO_1/2/3`, and `FOREIGN_OBJECT`/`MATERIAL_CHANGE` examples from `NORMAL_VIDEO`. Only once
both classes exist in meaningful numbers within EACH video can a within-video-only ablation
test cleanly separate "genuine cause-of-change energy signature" from "which camera this
came from." Per spec section 36, this experiment does not propose a new representation as
the next step — the next step is better-balanced data on the exact representation already
built here.
