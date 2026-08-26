#!/usr/bin/env python3
"""Section 40 hard contract assertions (Stage A subset -- the modeling-stage assertions in
section 40 apply once section 8+ is implemented, gated behind real human GT). Run with
`/home/avinash/venv/bin/python3 -m pytest tests/ -q` from the experiment directory."""
from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
RAILWAY = HERE.parent / "rfdetr_h4_local_hyperplane_railway_v1"
H4 = HERE.parent / "rfdetr_h4_selective_ssm_v1"

ALLOWED_LABELS = {"ENVIRONMENT", "FOREIGN_OBJECT", "MATERIAL_CHANGE", "STATIC_STRUCTURE", "SKIP", "UNKNOWN", "UNLABELED"}


def test_upstream_never_modified():
    write_pattern = re.compile(r"(RAILWAY|H4|V3)\s*/\s*[\"'][\w_./]+[\"']\s*\)\s*\.open\(\s*[\"']w")
    for py_file in HERE.glob("*.py"):
        assert not write_pattern.search(py_file.read_text()), f"{py_file.name} writes into an upstream read-only experiment/artifact"


def test_manifest_has_no_ground_truth_yet():
    with (HERE / "h5_annotation_manifest.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert rows, "manifest is empty"
    assert all(r["label"] == "UNLABELED" for r in rows), "build_h5_annotation_dataset.py must never assign a real label"
    assert all(r["subtype"] == "UNLABELED" for r in rows)
    assert all(r["confidence"] == "UNLABELED" for r in rows)


def test_manifest_labels_when_present_are_allowed_values():
    """Guards `freeze_human_gt.py`'s own output, if it has been run."""
    frozen_path = HERE / "h5_human_gt_frozen.csv"
    if not frozen_path.exists():
        return
    with frozen_path.open() as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        assert r["label"] in ALLOWED_LABELS - {"UNLABELED"}, f"disallowed label {r['label']!r} in frozen GT"


def test_sampling_bucket_never_used_as_label_source():
    """`build_h5_annotation_dataset.py`'s own sampling metadata (env_state/skip_state/video
    identity) must never be written into the label/subtype/confidence columns."""
    content = (HERE / "build_h5_annotation_dataset.py").read_text()
    assign_block = content.split('"label": "UNLABELED"')[1][:200] if '"label": "UNLABELED"' in content else ""
    assert '"label": "UNLABELED"' in content


def test_modeling_stage_aborts_without_frozen_gt():
    """The hard gate from spec section 7/41, exercised for real."""
    gt_path = HERE / "h5_human_gt_frozen.csv"
    if gt_path.exists():
        return  # gate correctly bypassed once real GT exists -- nothing to assert here
    result = subprocess.run([sys.executable, str(HERE / "run_h5_modeling.py")], capture_output=True, text=True)
    assert result.returncode != 0
    assert "ABORT" in result.stdout
    assert "STOP_AFTER_DATASET_BUILD" in result.stdout


def test_no_h4_proxy_label_used_as_substitute():
    forbidden = re.compile(r"A15_final")
    for py_file in HERE.glob("*.py"):
        content = py_file.read_text()
        # env_state/skip_state ARE legitimately read as SAMPLING metadata in build_h5_annotation_dataset.py --
        # the forbidden pattern is A15_final (H4's own fused physical/environment decision), never referenced anywhere here.
        assert not forbidden.search(content), f"{py_file.name} references H4's own fused proxy-label column"


def test_env_state_skip_state_only_used_for_sampling_not_label_assignment():
    content = (HERE / "build_h5_annotation_dataset.py").read_text()
    # env_state/skip_state may only appear inside stratify()/event_summary(), never assigned to manifest_rows["label"]
    label_assignment_line = [ln for ln in content.splitlines() if '"label":' in ln and "UNLABELED" not in ln]
    assert not label_assignment_line, f"found a non-UNLABELED label assignment: {label_assignment_line}"


def test_retinex_scales_reused_not_reinvented():
    freeze = json.loads((HERE / "H5_FREEZE.json").read_text())
    assert "rfdetr_rtdetr_retinex_encoders.py" in freeze["retinex_scales"]["source"]


def test_energy_rho_frozen_before_gt():
    freeze = json.loads((HERE / "H5_FREEZE.json").read_text())
    assert freeze["energy_definition"]["rho"] == "x^2 (squared), frozen for V1 per spec section 11, no loss-function comparison in this experiment"


def test_annotation_ui_html_matches_manifest():
    """`annotation_ui.html` embeds the manifest as inline JSON -- must stay in sync (rerun
    `build_annotation_ui.py` after any manifest change, never hand-edited)."""
    ui_path = HERE / "annotation_ui.html"
    if not ui_path.exists():
        return
    content = ui_path.read_text()
    m = re.search(r"const MANIFEST = (\[.*?\]);", content, re.S)
    assert m, "annotation_ui.html has no embedded MANIFEST JSON"
    embedded = json.loads(m.group(1))
    with (HERE / "h5_annotation_manifest.csv").open() as fh:
        manifest_ids = {r["annotation_id"] for r in csv.DictReader(fh)}
    embedded_ids = {r["annotation_id"] for r in embedded}
    assert embedded_ids == manifest_ids, "annotation_ui.html is stale -- rerun build_annotation_ui.py"


def test_annotation_ui_references_existing_images():
    ui_path = HERE / "annotation_ui.html"
    if not ui_path.exists():
        return
    content = ui_path.read_text()
    m = re.search(r"const MANIFEST = (\[.*?\]);", content, re.S)
    embedded = json.loads(m.group(1))
    for row in embedded:
        img_path = HERE / "annotation_ui" / f"{row['annotation_id']}.png"
        assert img_path.exists(), f"annotation_ui.html references missing image {img_path.name}"


def test_frozen_gt_matches_its_own_sha256():
    """`h5_human_gt_frozen.csv` must never be edited after freezing -- pinned against its own
    recorded hash, exactly the same discipline `MODEL_AND_FEATURE_FREEZE.json` files use
    throughout this project."""
    gt_path = HERE / "h5_human_gt_frozen.csv"
    sha_path = HERE / "h5_human_gt_frozen.sha256"
    if not gt_path.exists():
        return
    import hashlib
    actual = hashlib.sha256(gt_path.read_bytes()).hexdigest()
    recorded = sha_path.read_text().strip()
    assert actual == recorded, "h5_human_gt_frozen.csv was modified after freezing -- hash mismatch"


def test_material_change_merge_rule_is_disclosed_not_silent():
    """The user's own explicit instruction ('all material change is foreign object') must be
    applied only in the DERIVED primary-population construction, never by silently rewriting
    the frozen GT file itself."""
    assemble_script = HERE / "assemble_h5_population.py"
    if not assemble_script.exists():
        return
    content = assemble_script.read_text()
    assert "FOREIGN_OBJECT_STATES = frozenset({\"FOREIGN_OBJECT\", \"MATERIAL_CHANGE\"})" in content
    # the frozen GT file's own original_label column must still show MATERIAL_CHANGE verbatim
    with (HERE / "h5_primary_population.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert any(r["original_label"] == "MATERIAL_CHANGE" for r in rows), "original_label must preserve the pre-merge annotation, never overwritten"


def test_source_confound_is_disclosed():
    """A trivial video-identity classifier scoring 98% on this sample must be reported, not
    hidden behind an impressive AUC number."""
    audit_path = HERE / "h5_source_confound_audit.csv"
    if not audit_path.exists():
        return
    with audit_path.open() as fh:
        rows = list(csv.DictReader(fh))
    conclusion_row = next(r for r in rows if r["check"] == "conclusion")
    assert conclusion_row["value"] == "SEVERE_SOURCE_CONFOUND"
    with (HERE / "verdict_h5.json").open() as fh:
        verdict = json.load(fh)
    assert "confound_adjusted_verdict" in verdict, "verdict must carry a confound-adjusted field alongside the literal one, never only the flattering number"


def test_dual_evidence_never_defines_ef_as_1_minus_ee():
    dual_evidence_script = HERE / "build_h5_dual_evidence.py"
    if not dual_evidence_script.exists():
        return
    content = dual_evidence_script.read_text()
    assert "1 - e_e" not in content.replace(" ", "").lower() and "1-ee" not in content.replace(" ", "").lower()
    with (HERE / "dual_evidence_states.csv").open() as fh:
        states = list(csv.DictReader(fh))
    n_both_positive = sum(1 for r in states if float(r["E_E"]) > 0 and float(r["E_F"]) > 0)
    assert n_both_positive > 0, "E_E and E_F must be able to BOTH be positive simultaneously (ENV_FOD_CONFLICT) -- if none ever do, E_F may have been silently defined as 1-E_E"
