# H5 — Regime-Conditioned Residual Energy Decomposition (Selective Retinex Energy Geometry)

## 0. Verdict — read this before anything else

```
overall_verdict_by_literal_criteria:  H5_ENERGY_DECOMPOSITION_SUPPORTED
confound_adjusted_verdict:            H5_ENERGY_DECOMPOSITION_UNRESOLVED_DUE_TO_SOURCE_CONFOUND
```

Decomposed Retinex energy composition (`M1`) separates human-labeled `ENVIRONMENT` from
`FOREIGN_OBJECT` causes far better than raw change magnitude (`M0`) — AUC 0.65→0.93, a
statistically robust jump (bootstrap CI (0.11, 0.46), p≈0) that *survives* energy+area
matching. **But** a trivial rule using only which video a candidate came from gets 98.1%
accuracy on this exact sample — there is no clean within-video contrast to rule out a
camera/sensor confound yet. Both verdicts are reported deliberately; neither is picked for
the reader. See §6 for the full numbers and §8 for what would resolve this.

## 1. What H5 asks

> When environmental and genuine foreign-object candidates have comparable total residual
> energy, area, and operating regime, does the *distribution* of change-energy across
> illumination, reflectance, structural, chromatic, and scale components carry information
> about the true cause of the change — beyond what magnitude alone already tells you?

This is the first experiment in this project's lineage to use **human cause-of-change GT**
(`ENVIRONMENT`/`FOREIGN_OBJECT`/`MATERIAL_CHANGE`/`STATIC_STRUCTURE`/`SKIP`/`UNKNOWN`) rather
than object-presence boxes — see [[project_ivs_rail_obstruction_gt_v1]] and its lineage for
the earlier GT. H4's own internal decision logic (`A15_final`/`env_state`/`skip_state`) is
explicitly forbidden as a substitute; those signals are used **only** to stratify which
candidates get sampled for annotation, never to assign a label.

## 2. Architecture

![H5 architecture: regime-conditioned residual energy decomposition, from frozen upstream pipeline to dual evidence decisions](docs/architecture_diagram.png)

### 2.1 Retinex decomposition

Classical Multi-Scale Retinex (MSR), reusing the codebase's own already-frozen, tested
implementation (`candidate_attention/rfdetr_rtdetr_retinex_encoders.py`) rather than
inventing new math. For a BGR image `I(x)` in log domain:

```
ℓ(x) = log(I(x) + ε)
```

For each frozen scale `s ∈ {small, medium, large}` (sigma = fraction × min(H, W), fractions
`{0.01, 0.05, 0.20}`, frozen — never tuned in this experiment):

```
l_s(x) = log( GaussianBlur(I, σ_s)(x) + ε )        illumination estimate, scale s
r_s(x) = ℓ(x) − l_s(x)                              reflectance residual, scale s
```

(This blurs in the *linear* domain then log-differences — the classical Jobson MSR formula
already validated and frozen elsewhere in this codebase — rather than the spec's own
alternate log-domain-blur variant, per the spec's own preference for reusing an existing
frozen implementation over inventing a new one.)

At working resolution 640×360 (see §2.7): `σ = {3.6, 18.0, 72.0}` pixels.

Per-candidate residuals, scale-averaged over `s`:

```
ΔL(x) = mean_s[ l_t,s(x) − l_r,s(x) ]     illumination change
ΔR(x) = mean_s[ r_t,s(x) − r_r,s(x) ]     reflectance change
```

(`t` = current frame, `r` = reference frame — the SAME single frozen reference this entire
project's lineage has always used, `normal_train_fused_reference_15.png`.)

### 2.2 Structural residual

Gradient of the scale-averaged, grayscale reflectance:

```
r̄_t(x) = mean over BGR and scales of r_t,s(x)         (grayscale reflectance, current)
r̄_r(x) = mean over BGR and scales of r_r,s(x)         (grayscale reflectance, reference)

∇r̄_t = Sobel(r̄_t),   ∇r̄_r = Sobel(r̄_r)     (dx, dy each)
ΔG(x) = ∇r̄_t(x) − ∇r̄_r(x)
G(x)  = ‖ΔG(x)‖₂  =  √(ΔG_x(x)² + ΔG_y(x)²)         structural-change magnitude
```

### 2.3 Chromatic residual

Log chromaticity computed on the **raw** BGR image directly (not the Retinex residual):

```
c₁(x) = log(R(x)+ε) − log(G(x)+ε)
c₂(x) = log(B(x)+ε) − log(G(x)+ε)

Δc₁ = c₁,t − c₁,r,   Δc₂ = c₂,t − c₂,r
C(x) = ‖(Δc₁(x), Δc₂(x))‖₂                            chromatic-change magnitude
```

### 2.4 Decomposed energy (frozen `ρ(x) = x²`, no loss-function comparison in V1)

Over the candidate region `C` (native bbox rescaled to working resolution — see §2.7):

```
E_L = mean_{x∈C}[ ρ(ΔL(x)) summed over BGR ]
E_R = mean_{x∈C}[ ρ(ΔR(x)) summed over BGR ]
E_G = mean_{x∈C}[ ρ(G(x)) ]
E_chrom = mean_{x∈C}[ ρ(C(x)) ]
E_Σ = E_L + E_R + E_G + E_chrom + ε
```

### 2.5 Energy composition — *where* the energy lives, not *how much*

```
η_L = E_L/E_Σ,  η_R = E_R/E_Σ,  η_G = E_G/E_Σ,  η_C = E_chrom/E_Σ
                                              (∑η_j = 1, asserted to <1e-3 numerically)
```

### 2.6 Candidate-vs-ring localization

`Ring(C)` = a 24px-padded rectangle around `C`'s bbox, minus `C` itself (working resolution —
the same `ring_width_cells=3`-grid-cell convention used throughout this project, rescaled).

```
Q_L = median_{x∈C}|ΔL(x)| / median_{x∈Ring(C)}|ΔL(x)|         (same form for Q_R, Q_G, Q_C)
```

### 2.7 Multi-scale scale-geometry

```
p_{L,s} = E_L^(s) / Σ_j E_L^(j)                    per-scale energy fraction
H_L^scale = −Σ_s p_{L,s} log(p_{L,s} + ε)           scale entropy    (same for H_R^scale)
Γ_L = E_L^(small) / (E_L^(large) + ε)               fine/coarse ratio (same for Γ_R)
```

### 2.8 `Z_RET_COV` — a NEW representation, not the earlier `Z_COV`

Explicitly **not** `repr_tournament_v1`'s own `Z_COV` (which used `[D_L,D_B,D_R,D_G]`, the
cached grayscale-ish residual channels). Here, per pixel in `C`:

```
v(x) = [ ΔL̄(x), ΔR̄(x), G(x), C(x) ]      (ΔL̄, ΔR̄ = mean-over-BGR simplification of ΔL, ΔR)
Σ_RET(C) = Cov_{x∈C}[v(x)]                 (4×4)
λ₁ ≥ λ₂ ≥ λ₃ ≥ λ₄ ≥ 0  = eigenvalues(Σ_RET)
λ̃ᵢ = λᵢ / (Σⱼλⱼ + ε)
Z_RET-COV = [λ̃₁,λ̃₂,λ̃₃,λ̃₄, H_λ, R_eff=e^{H_λ}, A_λ=(λ̃₁−λ̃₂)/(λ̃₁+λ̃₂+ε), C_λ=λ̃₁]
```

### 2.9 Feature hierarchy and model ladder

```
X_M = [log(E_Σ+ε), log(A_C+ε)]                                    2-dim, magnitude only
X_E = [E_L,E_R,E_G,E_chrom, η_L,η_R,η_G,η_C]                       8-dim, decomposed energy
X_O = [Q_L,Q_R,Q_G,Q_C, H_L^scale,H_R^scale, Γ_L,Γ_R, Z_RET-COV]   16-dim, localization/organization

M0 = LogisticRegression(X_M)
M1 = LogisticRegression(X_M ⊕ X_E)
M2 = LogisticRegression(X_M ⊕ X_E ⊕ X_O)
```

`LogisticRegression` only for V1 — no polynomial kernel, no GBM, no neural model (this
experiment tests *representation*, not model capacity). TRAIN-only robust scaling
(`(x−median)/(1.4826·MAD+ε)`) every fold.

### 2.10 Locality — analytically resolved, not empirically fit

```
L_j == G_j  for j ∈ {0,1,2}   ⟺   N_min(=75, frozen) > N_events(=52, entire primary population)
```

No regime can ever be powered regardless of assignment — this is a direct algebraic
consequence of the frozen gate versus the sample size, not an empirical finding requiring a
fit. `predictions_local.csv` is byte-identical to `predictions_global.csv`.

### 2.11 Dual evidence families

Separate, independently-fit families (never `E_F = 1 − E_E`), reusing this project's own
frozen margin-calibration machinery (`candidate_attention/rfdetr_local_hyperplane_margins.py`):

```
d(x) = (wᵀx + b) / (‖w‖₂ + ε)                       geometric margin
d̃(x) = (d(x) − median_TRAIN(d)) / (1.4826·MAD_TRAIN(d) + ε)     robust calibration
e(x) = max(0, d̃(x) − τ),  τ = 0 (frozen)             rectified evidence

E_E(C) = e^E(C)     (single expert, no regime routing — max-fusion over 1 element is trivial)
E_F(C) = e^F(C)

state(C) = ENV_FOD_CONFLICT   if E_E>0 and E_F>0
         = ENVIRONMENT_SUPPORTED    if E_E>0 only
         = FOREIGN_OBJECT_SUPPORTED if E_F>0 only
         = UNKNOWN              otherwise
```

`h^E` and `h^F` are fit on the **full** 140-candidate population (not just the 52-candidate
binary primary set) with `y_env = 1[original_label=ENVIRONMENT]` and `y_fod =
1[original_label∈{FOREIGN_OBJECT,MATERIAL_CHANGE}]` — these are NOT complementary
(`STATIC_STRUCTURE`/`SKIP`/`UNKNOWN` are negative for both), which is what makes independent,
non-complementary evidence meaningful (fitting on the strict binary partition would make
`h^E`/`h^F` exact mirror images by construction).

## 3. Flow

```
build_h5_annotation_dataset.py      Stage A: 140 events sampled (7 buckets), tracker re-walk
      │                             for real bboxes, montage visualizations
      ▼
[HUMAN: H5_ANNOTATION_PROTOCOL.md via annotation_ui.html]  →  h5_annotation_manifest_completed.csv
      ▼
freeze_human_gt.py  →  h5_human_gt_frozen.csv (SHA256-pinned, immutable from here on)
      ▼
assemble_h5_population.py           primary population + user-instructed MATERIAL_CHANGE merge
      ▼
build_retinex_energy_features.py    §2.1-2.8: Retinex/structural/chromatic/energy/
      │                             composition/localization/scale-geometry/Z_RET_COV
      ▼
build_h5_models.py                  §2.9-2.10: M0/M1/M2 ladder (LOO-CV), H5-A/B/C ablations
      ▼
build_h5_confounds_and_bootstrap.py matching controls, primary bootstrap, matched-cause test,
      │                             magnitude/area confound audit
      ▼
build_h5_secondary_analyses.py      safety/video/subtype metrics, hard subsets, scale audit
      ▼
build_h5_dual_evidence.py           §2.11: separate E_E/E_F families
      ▼
generate_h5_contact_sheets.py       review images
      ▼
finalize (claim_matrix_h5.csv, verdict_h5.json)
```

## 4. A design decision worth flagging: working resolution

The frozen reference image (`normal_train_fused_reference_15.png`) is natively only 640×360
— there is no higher-resolution frozen reference to compare against. All current frames are
downsampled to match (never the reverse — upsampling the reference would fabricate detail
that was never captured). This is still ~8× finer than the underlying 80×80 RF-DETR grid, so
no real spatial information is lost relative to what candidate generation itself already
discretized to.

## 5. Population

| | n |
|---|---|
| Sampled/annotated (Stage A) | 140 |
| `ENVIRONMENT` | 15 |
| `FOREIGN_OBJECT` (original) | 9 |
| `MATERIAL_CHANGE` | 28 |
| **Primary population** (`ENVIRONMENT` vs `FOREIGN_OBJECT`+`MATERIAL_CHANGE`, per explicit user instruction "all material change is foreign object") | **52** (15 ENV / 37 FOD) |
| `STATIC_STRUCTURE` | 1 |
| `SKIP` | 86 |
| `UNKNOWN` | 1 |

## 6. Results

### 6.1 Comparison table — M0 vs M1 vs M2, every population control

| Population control | n | M0 AUC | M1 AUC | M2 AUC | Δ(M1−M0) | Δ(M2−M1) |
|---|---|---|---|---|---|---|
| Natural | 52 | 0.651 | **0.932** | 0.908 | +0.281 | −0.023 |
| Energy-matched | 44 | 0.506 | **0.915** | 0.897 | +0.409 | −0.018 |
| Energy+area-matched | 34 | 0.457 (below chance) | **0.923** | 0.899 | +0.466 | −0.024 |

Event-grouped paired bootstrap (natural population, 52 events): **H5-A** delta=+0.281, 95% CI
(0.110, 0.464), p≈0. **H5-B** delta=−0.023, 95% CI (−0.094, 0.040), p=0.47 (not significant).

### 6.2 Safety metrics (threshold=0.5)

| Model | FNR_FOD | FPR_ENV | Balanced accuracy |
|---|---|---|---|
| M0 | 8.1% | 73.3% | poor (majority-class bias under 37:15 imbalance) |
| M1 | **5.4%** | **26.7%** | best |
| M2 | 5.4% | 33.3% | between M0 and M1 |

### 6.3 Matched-cause direct test (H5-G)

26 energy+area-matched pairs: `P[M1 margin favors FOREIGN_OBJECT] = 0.962`, 95% CI (0.885, 1.000).

### 6.4 Dual evidence states (140-candidate population)

| State | n | Precision vs `original_label` |
|---|---|---|
| `ENVIRONMENT_SUPPORTED` | 33 | 21.2% |
| `FOREIGN_OBJECT_SUPPORTED` | 33 | 51.5% |
| `ENV_FOD_CONFLICT` | 37 | — (never suppressed to one side) |
| `UNKNOWN` | 37 | — (never forced) |

Much weaker than the clean binary `M1` result — the full population is harder (imbalanced,
`SKIP`-dominated). 32 `SKIP`-labeled candidates show elevated `E_F` (`SKIP_FOD_CONFLICT`),
disclosed rather than suppressed, per spec section 27.

### 6.5 The confound (§0) — the real headline

| Check | Value |
|---|---|
| Trivial video-identity-only rule accuracy | **98.1%** (51/52) |
| `ENVIRONMENT` candidates from `NORMAL_VIDEO` | 14/15 (93.3%) |
| `FOREIGN_OBJECT` candidates from object videos | 36/37 (97.3%) |
| Within-video contrast available? | **No** — 1 FOD example in `NORMAL_VIDEO`, 2 ENV examples across all 3 object videos |

## 7. Claim matrix (`claim_matrix_h5.csv`)

| Claim | Verdict | One-line basis |
|---|---|---|
| H5-A: energy composition beats magnitude | SUPPORTED | delta=+0.281, CI(0.11,0.46), p≈0 |
| H5-B: survives energy matching | SUPPORTED | M1=0.915 vs M0=0.506 |
| H5-C: survives energy+area matching | SUPPORTED | M1=0.923 vs M0=0.457 (below chance) |
| H5-D: survives regime matching | NOT_POWERED | no regime context computed; moot given H5-F |
| H5-E: organization adds value (M2>M1) | NOT_SUPPORTED | delta=−0.023, p=0.47 |
| H5-F: locality beats global | NOT_POWERED | N_min=75 > 52 total events, algebraically guaranteed |
| H5-G: matched pairs separable | SUPPORTED | P[d_F>0]=0.962, CI(0.885,1.0) |
| H5-H: generalizes across videos | **NOT_SUPPORTED** | 98.1% trivial video-only accuracy — see §6.5 |
| H5-I: FNR does not worsen | SUPPORTED | M1 FNR=5.4% vs M0 FNR=8.1% |
| H5-J: dual evidence meaningful | PARTIALLY_SUPPORTED | states non-degenerate but weak precision (21–52%) |
| H5-K: env evidence never erases FOD evidence | SUPPORTED | by construction, 37 genuine CONFLICT states exist |

## 8. Conclusion

Decomposed Retinex energy composition is a genuinely strong discriminator of human-labeled
cause-of-change in this sample — far stronger than raw magnitude, robust to energy/area
matching, and safer at the default operating point. **That strength is currently
inseparable from which camera the candidate came from.** This is not a failure of the
Retinex feature engineering (§2.1–2.8 are mathematically sound and reused frozen,
already-validated primitives throughout); it is a limitation of the *current 52-candidate
annotation sample*, whose sampling buckets happened to draw `ENVIRONMENT` almost entirely
from one video and `FOREIGN_OBJECT` almost entirely from three others.

The correctly-scoped next step, per spec section 36's own "do not extend to new theory"
discipline: **a second, source-balanced annotation pass** — `ENVIRONMENT` examples
specifically from `OBJECT_VIDEO_1/2/3`, `FOREIGN_OBJECT`/`MATERIAL_CHANGE` examples
specifically from `NORMAL_VIDEO` — so a within-video ablation can finally separate genuine
physical cause-of-change signal from camera/sensor signature. Not a new representation, not
a bigger model, not a different classifier — more balanced data on the pipeline already
built here.

## 9. Rerun order

```
1.  build_h5_annotation_dataset.py         Stage A -- sampling + visualization
2.  build_annotation_ui.py                 generates annotation_ui.html
    [HUMAN STEP: annotate via annotation_ui.html, using H5_ANNOTATION_PROTOCOL.md]
3.  freeze_human_gt.py <completed manifest> --annotator <name>
4.  run_h5_modeling.py                     confirms the gate opens
5.  assemble_h5_population.py              primary population + MATERIAL_CHANGE merge
6.  build_retinex_energy_features.py       §2.1-2.8 features
7.  build_h5_models.py                     M0/M1/M2 ladder, H5-A/B/C ablations
8.  build_h5_confounds_and_bootstrap.py    matching controls, primary bootstrap, confound audit
9.  build_h5_secondary_analyses.py         safety/video/subtype metrics, hard subsets, scale audit
10. build_h5_dual_evidence.py              §2.11 separate E_E/E_F families
11. generate_h5_contact_sheets.py          review images
```

Regression suite: `/home/avinash/venv/bin/python3 -m pytest tests/ -q` (15 tests) — live gate
check, frozen-GT hash integrity, `MATERIAL_CHANGE`-merge disclosure, source-confound
disclosure, and a check that `E_E`/`E_F` are never complementary by construction. Confirmed
via `find -newer` that no upstream experiment was touched.
