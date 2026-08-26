# H5 Annotation Protocol — Cause-of-Change Labeling

## How to annotate

Open `annotation_ui.html` directly in a browser (double-click it, or `file://` — no server
needed). It's a self-contained local tool: the left sidebar lists all 140 candidates
(green dot = labeled), the center shows the same reference/current/filmstrip montage
described below, and the form at the bottom lets you set label, subtype, confidence, and
notes. Progress autosaves to the browser's own storage as you go, so closing the tab is safe.
Keyboard shortcuts: `1`–`6` picks a label, `Enter` saves and advances, `←`/`→` navigate.

When you're done (or want to stop partway and resume later), click **Export CSV** — this
downloads `h5_annotation_manifest_completed.csv` in the exact format `freeze_human_gt.py`
expects. To resume a session on a different machine/browser, use **Import CSV** to reload a
previously exported file. If you'd rather not use the tool, editing
`h5_annotation_manifest.csv` directly (or a copy) works identically — the tool is a
convenience, not a requirement.

## What you are labeling

For each sampled candidate (one row in `h5_annotation_manifest.csv`, one image in
`annotation_ui/`), decide **what caused the visible change** between the reference frame and
the current frame at the highlighted (red box) location. You are NOT labeling "is this a
foreign object" alone — you are labeling the *cause*.

## What you will see

Each `annotation_ui/H5_####_<bucket>.png` file is a montage:
- **Top-left**: the reference frame (what "normal" looks like at this camera).
- **Top-right**: the current frame, with a red box around the flagged candidate region and a
  text label giving the video/frame/track identifiers.
- **Bottom strip**: a filmstrip of 7 frames — 3 before, the candidate frame (yellow border), 3
  after — for temporal context. These future frames are for YOUR judgment only; they are
  never used as model input.

You will **not** see: any model score, router regime, energy value, or covariance feature —
those are computed later and must never influence your label (spec section 4's own
requirement). The `sampling_bucket` column in the manifest (e.g. `SKIP_ACTIVITY`,
`HIGH_DYNAMIC_BACKGROUND`) is how this candidate was *found*, not a hint about its answer —
ignore it when deciding.

## Labels (`label` column)

| Label | Use when... |
|---|---|
| `ENVIRONMENT` | The change is confidently explained by an environmental/photometric cause: shadow movement, illumination transition, glare/reflection, weather/light variation, benign dynamic background (e.g. swaying vegetation, reflections on rail), sensor/compression artifact. |
| `FOREIGN_OBJECT` | A genuine newly-appearing or moving localized physical object: a person, debris, a tool, a bag, a rock, a new obstruction. |
| `MATERIAL_CHANGE` | A physical surface/material modification that is not a discrete foreign object: a stain, oil, water accumulation, a deposit, surface damage. **Do not label this `ENVIRONMENT`** — it is a distinct, physical cause. |
| `STATIC_STRUCTURE` | The box is sitting on a permanent scene fixture (a beam, bracket, grating) that isn't actually changing — a candidate-generation artifact, not a real event. |
| `SKIP` | The change is adequately explained by normal skip-car operation (the car itself moving/entering/exiting). |
| `UNKNOWN` | You genuinely cannot tell, or the evidence conflicts. **Do not force a guess** — `UNKNOWN` is a valid, useful answer. |

## Subtypes (`subtype` column, optional)

If you chose `ENVIRONMENT`: `SHADOW`, `ILLUMINATION`, `GLARE_REFLECTION`,
`WEATHER_PHOTOMETRIC`, `DYNAMIC_BACKGROUND`, `SENSOR_NOISE`, `COMPRESSION`, `OTHER_ENV`.

If you chose `FOREIGN_OBJECT`: `PERSON`, `DEBRIS`, `TOOL`, `BAG`, `ROCK`,
`FOREIGN_OBSTRUCTION`, `OTHER_OBJECT`.

If you chose `MATERIAL_CHANGE`: `STAIN`, `OIL`, `WATER_ACCUMULATION`, `DEPOSIT`,
`SURFACE_DAMAGE`, `OTHER_MATERIAL`.

Leave blank/`UNLABELED` for `STATIC_STRUCTURE`, `SKIP`, `UNKNOWN`.

## Confidence (`confidence` column)

`HIGH` / `MEDIUM` / `LOW` — your own honest confidence in the `label` you chose. Low-confidence
labels are still useful (they get weighted differently downstream) — don't inflate confidence
to seem more certain.

## Rules

1. **One label per row, never split across two.** If two things are both plausible, use
   `UNKNOWN` with a note explaining the ambiguity, rather than picking arbitrarily.
2. **Never infer the label from which video it came from.** `OBJECT_VIDEO_1/2/3` are known to
   contain real objects in general, but THIS SPECIFIC candidate might still be a shadow or a
   static fixture — judge only what's in the image.
3. **Never infer the label from the sampling bucket.** A candidate sampled from
   `SKIP_ACTIVITY` is not automatically `SKIP` — the bucket is how it was found, not what it is.
4. **A person or object that has been in the scene the whole time is `STATIC_STRUCTURE`, not
   `FOREIGN_OBJECT`.** `FOREIGN_OBJECT` means something changed — appeared, moved, or is newly
   there relative to the reference.
5. **Fill in every field**: `label`, `subtype` (or `UNLABELED`), `confidence`, `notes` (free
   text, optional but encouraged for anything ambiguous — future reviewers will read this).

## Output

Edit `h5_annotation_manifest.csv` directly (or a copy) — fill in `label`/`subtype`/
`confidence`/`notes` for as many rows as you can complete. When done, this file (or your
edited copy) becomes the input to the freeze step (`freeze_human_gt.py`), which produces
`h5_human_gt_frozen.csv` and its own SHA256 — after that point, no field may be changed
without re-freezing under a new, disclosed revision.
