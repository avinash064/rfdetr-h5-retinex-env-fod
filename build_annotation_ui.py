#!/usr/bin/env python3
"""Generates a self-contained, local, offline HTML/CSS/JS annotation tool
(`annotation_ui.html`) for `H5_ANNOTATION_PROTOCOL.md` -- an interactive alternative to
manually editing `h5_annotation_manifest.csv` by hand. Opens directly via `file://` (no
server needed): the manifest is embedded as inline JSON, images are referenced by relative
path into `annotation_ui/`, and progress autosaves to the browser's own `localStorage` so
nothing is lost between sessions. The only way OUT of the browser is the "Export CSV" button,
which produces a file in the exact schema `freeze_human_gt.py` expects.

Rerun this script any time `h5_annotation_manifest.csv` changes (e.g. a larger sampling
pass) -- it always regenerates from the CSV, never hand-edited.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    with (HERE / "h5_annotation_manifest.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    data_json = json.dumps(rows)

    html = HTML_TEMPLATE.replace("__DATA_JSON__", data_json)
    out_path = HERE / "annotation_ui.html"
    out_path.write_text(html)
    print(f"Wrote annotation_ui.html ({len(rows)} candidates embedded). Open it directly in a browser (file://).", flush=True)


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>H5 Annotation — Cause of Change</title>
<style>
  :root {
    --bg: #14161a; --panel: #1c1f26; --panel-2: #23262e; --border: #333743;
    --text: #e8e9ec; --text-dim: #9aa0ab; --accent: #4f8cff; --accent-dim: #2a4a86;
    --env: #58c46a; --fod: #e0554f; --mat: #d9a441; --stat: #7c8391; --skip: #7d5fe0; --unk: #555b68;
    --good: #58c46a; --warn: #e0b34f;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; background: var(--bg); color: var(--text); font-family: -apple-system, "Segoe UI", Roboto, sans-serif; height: 100%; }
  body { display: flex; flex-direction: column; }

  header { background: var(--panel); border-bottom: 1px solid var(--border); padding: 10px 16px; display: flex; align-items: center; gap: 18px; flex-wrap: wrap; }
  header h1 { font-size: 15px; margin: 0; font-weight: 600; color: var(--text); }
  header .stat { font-size: 13px; color: var(--text-dim); }
  header .stat b { color: var(--text); }
  header .spacer { flex: 1; }
  button { background: var(--panel-2); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 7px 14px; font-size: 13px; cursor: pointer; }
  button:hover { background: var(--accent-dim); border-color: var(--accent); }
  button.primary { background: var(--accent); border-color: var(--accent); }
  button.primary:hover { filter: brightness(1.1); }
  button:disabled { opacity: 0.4; cursor: default; }
  input[type=file] { display: none; }

  .progress-bar { height: 4px; background: var(--panel-2); border-radius: 2px; overflow: hidden; width: 160px; }
  .progress-bar .fill { height: 100%; background: var(--good); transition: width 0.2s; }

  .body { flex: 1; display: flex; min-height: 0; }

  aside { width: 300px; background: var(--panel); border-right: 1px solid var(--border); display: flex; flex-direction: column; }
  .filters { padding: 10px; border-bottom: 1px solid var(--border); display: flex; flex-direction: column; gap: 6px; }
  .filters select, .filters input[type=text] { background: var(--panel-2); color: var(--text); border: 1px solid var(--border); border-radius: 5px; padding: 6px 8px; font-size: 12px; }
  .list { flex: 1; overflow-y: auto; }
  .item { padding: 8px 12px; border-bottom: 1px solid var(--border); cursor: pointer; font-size: 12px; display: flex; align-items: center; gap: 8px; }
  .item:hover { background: var(--panel-2); }
  .item.active { background: var(--accent-dim); }
  .item .dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; background: var(--border); }
  .item.done .dot { background: var(--good); }
  .item .idx { color: var(--text-dim); width: 28px; flex-shrink: 0; }
  .item .id { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .item .bucket-chip { font-size: 9px; padding: 2px 5px; border-radius: 4px; background: var(--panel-2); color: var(--text-dim); flex-shrink: 0; }

  main { flex: 1; display: flex; flex-direction: column; min-width: 0; }
  .imgwrap { flex: 1; display: flex; align-items: center; justify-content: center; background: #0a0b0d; overflow: auto; padding: 10px; min-height: 0; }
  .imgwrap img { max-width: 100%; max-height: 100%; border-radius: 6px; cursor: zoom-in; }
  .imgwrap img.zoomed { max-width: none; max-height: none; width: 1800px; cursor: zoom-out; }

  .meta { padding: 8px 16px; background: var(--panel); border-top: 1px solid var(--border); font-size: 12px; color: var(--text-dim); display: flex; gap: 18px; flex-wrap: wrap; }
  .meta span b { color: var(--text); }

  .form { background: var(--panel); border-top: 1px solid var(--border); padding: 14px 16px 18px; }
  .row { display: flex; gap: 22px; margin-bottom: 12px; flex-wrap: wrap; }
  .field-group { display: flex; flex-direction: column; gap: 6px; }
  .field-group .label-title { font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--text-dim); }
  .btn-group { display: flex; gap: 6px; flex-wrap: wrap; }
  .choice-btn { background: var(--panel-2); border: 1.5px solid var(--border); color: var(--text); border-radius: 6px; padding: 7px 12px; font-size: 12.5px; cursor: pointer; }
  .choice-btn:hover { border-color: var(--accent); }
  .choice-btn.selected { color: #0a0b0d; font-weight: 600; border-color: transparent; }
  .choice-btn[data-label=ENVIRONMENT].selected { background: var(--env); }
  .choice-btn[data-label=FOREIGN_OBJECT].selected { background: var(--fod); }
  .choice-btn[data-label=MATERIAL_CHANGE].selected { background: var(--mat); }
  .choice-btn[data-label=STATIC_STRUCTURE].selected { background: var(--stat); }
  .choice-btn[data-label=SKIP].selected { background: var(--skip); }
  .choice-btn[data-label=UNKNOWN].selected { background: var(--unk); }
  .choice-btn[data-conf].selected { background: var(--accent); }
  select#subtype { background: var(--panel-2); color: var(--text); border: 1.5px solid var(--border); border-radius: 6px; padding: 7px 10px; font-size: 12.5px; min-width: 220px; }
  textarea#notes { background: var(--panel-2); color: var(--text); border: 1.5px solid var(--border); border-radius: 6px; padding: 8px; font-size: 12.5px; width: 100%; min-height: 44px; resize: vertical; font-family: inherit; }
  .nav-row { display: flex; gap: 8px; align-items: center; margin-top: 4px; }
  .hint { font-size: 11px; color: var(--text-dim); margin-left: auto; }
  kbd { background: var(--panel-2); border: 1px solid var(--border); border-radius: 3px; padding: 1px 5px; font-size: 10px; }
</style>
</head>
<body>

<header>
  <h1>H5 Cause-of-Change Annotation</h1>
  <div class="stat"><b id="doneCount">0</b> / <span id="totalCount">0</span> labeled</div>
  <div class="progress-bar"><div class="fill" id="progressFill" style="width:0%"></div></div>
  <div class="stat" id="bucketBreakdown"></div>
  <div class="spacer"></div>
  <button onclick="document.getElementById('importInput').click()">Import CSV</button>
  <input type="file" id="importInput" accept=".csv">
  <button class="primary" onclick="exportCSV()">Export CSV</button>
</header>

<div class="body">
  <aside>
    <div class="filters">
      <input type="text" id="searchBox" placeholder="Search id / video / event...">
      <select id="bucketFilter"><option value="">All buckets</option></select>
      <select id="statusFilter">
        <option value="">All statuses</option>
        <option value="unlabeled">Unlabeled only</option>
        <option value="labeled">Labeled only</option>
      </select>
    </div>
    <div class="list" id="list"></div>
  </aside>

  <main>
    <div class="imgwrap"><img id="mainImg" src="" alt="candidate" onclick="this.classList.toggle('zoomed')"></div>
    <div class="meta" id="metaBar"></div>
    <div class="form">
      <div class="row">
        <div class="field-group">
          <div class="label-title">Cause (1-6)</div>
          <div class="btn-group" id="labelButtons"></div>
        </div>
        <div class="field-group">
          <div class="label-title">Subtype</div>
          <select id="subtype"><option value="UNLABELED">UNLABELED</option></select>
        </div>
        <div class="field-group">
          <div class="label-title">Confidence</div>
          <div class="btn-group" id="confButtons"></div>
        </div>
      </div>
      <div class="field-group" style="margin-bottom:10px">
        <div class="label-title">Notes</div>
        <textarea id="notes" placeholder="Optional — explain ambiguity, why UNKNOWN, etc."></textarea>
      </div>
      <div class="nav-row">
        <button onclick="nav(-1)">&larr; Prev <kbd>&larr;</kbd></button>
        <button class="primary" onclick="saveAndNext()">Save &amp; Next <kbd>Enter</kbd></button>
        <button onclick="nav(1)">Next &rarr; <kbd>&rarr;</kbd></button>
        <button onclick="jumpNextUnlabeled()">Jump to next unlabeled</button>
        <span class="hint">Labels: <kbd>1</kbd> ENV &nbsp;<kbd>2</kbd> FOD &nbsp;<kbd>3</kbd> MATERIAL &nbsp;<kbd>4</kbd> STATIC &nbsp;<kbd>5</kbd> SKIP &nbsp;<kbd>6</kbd> UNKNOWN</span>
      </div>
    </div>
  </main>
</div>

<script>
const MANIFEST = __DATA_JSON__;
const STORAGE_KEY = "h5_annotations_v1";

const LABELS = ["ENVIRONMENT", "FOREIGN_OBJECT", "MATERIAL_CHANGE", "STATIC_STRUCTURE", "SKIP", "UNKNOWN"];
const LABEL_SHORT = {ENVIRONMENT: "ENV", FOREIGN_OBJECT: "FOD", MATERIAL_CHANGE: "MATERIAL", STATIC_STRUCTURE: "STATIC", SKIP: "SKIP", UNKNOWN: "UNKNOWN"};
const SUBTYPES = {
  ENVIRONMENT: ["SHADOW", "ILLUMINATION", "GLARE_REFLECTION", "WEATHER_PHOTOMETRIC", "DYNAMIC_BACKGROUND", "SENSOR_NOISE", "COMPRESSION", "OTHER_ENV"],
  FOREIGN_OBJECT: ["PERSON", "DEBRIS", "TOOL", "BAG", "ROCK", "FOREIGN_OBSTRUCTION", "OTHER_OBJECT"],
  MATERIAL_CHANGE: ["STAIN", "OIL", "WATER_ACCUMULATION", "DEPOSIT", "SURFACE_DAMAGE", "OTHER_MATERIAL"],
  STATIC_STRUCTURE: [], SKIP: [], UNKNOWN: [],
};
const CONFIDENCES = ["HIGH", "MEDIUM", "LOW"];

let state = loadState();
let items = MANIFEST.map(r => ({...r, ...(state[r.annotation_id] || {})}));
let currentIdx = 0;
let filtered = items;

function loadState() {
  try { return JSON.parse(localStorage.getItem(STORAGE_KEY)) || {}; } catch (e) { return {}; }
}
function persist() {
  const toSave = {};
  items.forEach(it => {
    if (it.label && it.label !== "UNLABELED") {
      toSave[it.annotation_id] = {label: it.label, subtype: it.subtype, confidence: it.confidence, notes: it.notes};
    }
  });
  localStorage.setItem(STORAGE_KEY, JSON.stringify(toSave));
}

function buildLabelButtons() {
  const el = document.getElementById("labelButtons");
  el.innerHTML = "";
  LABELS.forEach((lab, i) => {
    const b = document.createElement("button");
    b.className = "choice-btn"; b.dataset.label = lab;
    b.textContent = `${i+1}. ${LABEL_SHORT[lab]}`;
    b.onclick = () => setLabel(lab);
    el.appendChild(b);
  });
}
function buildConfButtons() {
  const el = document.getElementById("confButtons");
  el.innerHTML = "";
  CONFIDENCES.forEach(c => {
    const b = document.createElement("button");
    b.className = "choice-btn"; b.dataset.conf = c; b.textContent = c;
    b.onclick = () => { current().confidence = c; renderForm(); };
    el.appendChild(b);
  });
}

function current() { return filtered[currentIdx]; }

function setLabel(lab) {
  const it = current();
  it.label = lab;
  const validSubtypes = SUBTYPES[lab] || [];
  if (!validSubtypes.includes(it.subtype)) it.subtype = "UNLABELED";
  renderForm();
}

function populateSubtypeOptions(label) {
  const sel = document.getElementById("subtype");
  const opts = ["UNLABELED", ...(SUBTYPES[label] || [])];
  sel.innerHTML = opts.map(o => `<option value="${o}">${o}</option>`).join("");
}

function renderForm() {
  const it = current();
  if (!it) return;
  document.getElementById("mainImg").src = "annotation_ui/" + it.annotation_id + ".png";
  document.getElementById("mainImg").classList.remove("zoomed");
  document.getElementById("metaBar").innerHTML =
    `<span><b>${it.annotation_id}</b></span>` +
    `<span>video: <b>${it.video_id}</b></span>` +
    `<span>frame: <b>${it.frame_index}</b></span>` +
    `<span>event: <b>${it.event_id}</b></span>` +
    `<span>sampling bucket: <b>${it.sampling_bucket}</b> <span style="opacity:.6">(context only — not a hint)</span></span>`;

  document.querySelectorAll(".choice-btn[data-label]").forEach(b => b.classList.toggle("selected", b.dataset.label === it.label));
  populateSubtypeOptions(it.label);
  document.getElementById("subtype").value = it.subtype && it.subtype !== "" ? it.subtype : "UNLABELED";
  document.querySelectorAll(".choice-btn[data-conf]").forEach(b => b.classList.toggle("selected", b.dataset.conf === it.confidence));
  document.getElementById("notes").value = it.notes || "";

  document.querySelectorAll("#list .item").forEach(el => el.classList.toggle("active", el.dataset.id === it.annotation_id));
  const activeEl = document.querySelector(`#list .item[data-id="${it.annotation_id}"]`);
  if (activeEl) activeEl.scrollIntoView({block: "nearest"});
}

function commitFormToItem() {
  const it = current();
  if (!it) return;
  it.subtype = document.getElementById("subtype").value;
  it.notes = document.getElementById("notes").value;
}

function nav(delta) {
  commitFormToItem();
  currentIdx = Math.max(0, Math.min(filtered.length - 1, currentIdx + delta));
  renderForm();
}
function saveAndNext() {
  commitFormToItem();
  persist();
  renderList();
  renderHeader();
  nav(1);
}
function jumpNextUnlabeled() {
  commitFormToItem();
  for (let i = 1; i <= filtered.length; i++) {
    const idx = (currentIdx + i) % filtered.length;
    if (!filtered[idx].label || filtered[idx].label === "UNLABELED") { currentIdx = idx; renderForm(); return; }
  }
}

function renderHeader() {
  const doneN = items.filter(it => it.label && it.label !== "UNLABELED").length;
  document.getElementById("doneCount").textContent = doneN;
  document.getElementById("totalCount").textContent = items.length;
  document.getElementById("progressFill").style.width = (100 * doneN / items.length) + "%";
  const byBucket = {};
  items.forEach(it => {
    byBucket[it.sampling_bucket] = byBucket[it.sampling_bucket] || [0, 0];
    byBucket[it.sampling_bucket][1]++;
    if (it.label && it.label !== "UNLABELED") byBucket[it.sampling_bucket][0]++;
  });
  document.getElementById("bucketBreakdown").textContent =
    Object.entries(byBucket).map(([b, [d, t]]) => `${b.slice(0, 4)}:${d}/${t}`).join("  ");
}

function renderList() {
  const search = document.getElementById("searchBox").value.toLowerCase();
  const bucketF = document.getElementById("bucketFilter").value;
  const statusF = document.getElementById("statusFilter").value;
  filtered = items.filter(it => {
    if (bucketF && it.sampling_bucket !== bucketF) return false;
    const isLabeled = it.label && it.label !== "UNLABELED";
    if (statusF === "labeled" && !isLabeled) return false;
    if (statusF === "unlabeled" && isLabeled) return false;
    if (search && !(it.annotation_id + it.video_id + it.event_id).toLowerCase().includes(search)) return false;
    return true;
  });
  const list = document.getElementById("list");
  list.innerHTML = filtered.map((it, i) => {
    const done = it.label && it.label !== "UNLABELED";
    return `<div class="item ${done ? 'done' : ''}" data-id="${it.annotation_id}" onclick="selectById('${it.annotation_id}')">
      <span class="dot"></span><span class="idx">${i}</span>
      <span class="id">${it.annotation_id}</span>
      <span class="bucket-chip">${done ? it.label.slice(0,3) : ''}</span>
    </div>`;
  }).join("");
  if (!filtered.includes(current())) currentIdx = 0;
}

function selectById(id) {
  commitFormToItem();
  const idx = filtered.findIndex(it => it.annotation_id === id);
  if (idx >= 0) { currentIdx = idx; renderForm(); }
}

function exportCSV() {
  commitFormToItem();
  persist();
  const cols = ["annotation_id", "candidate_id", "event_id", "video_id", "frame_index", "timestamp",
                "candidate_bbox", "candidate_area", "reference_path", "current_path", "candidate_mask_path",
                "context_clip_path", "label", "subtype", "confidence", "notes"];
  const escape = v => `"${String(v ?? "").replace(/"/g, '""')}"`;
  const lines = [cols.join(",")];
  items.forEach(it => {
    lines.push(cols.map(c => escape(it[c] ?? (c === "label" || c === "subtype" || c === "confidence" ? "UNLABELED" : ""))).join(","));
  });
  const blob = new Blob([lines.join("\n")], {type: "text/csv"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "h5_annotation_manifest_completed.csv";
  a.click();
}

function importCSV(file) {
  const reader = new FileReader();
  reader.onload = e => {
    const text = e.target.result;
    const lines = text.split(/\r?\n/).filter(l => l.length);
    const header = parseCSVLine(lines[0]);
    const byId = {};
    for (let i = 1; i < lines.length; i++) {
      const vals = parseCSVLine(lines[i]);
      const row = {}; header.forEach((h, j) => row[h] = vals[j]);
      byId[row.annotation_id] = row;
    }
    items.forEach(it => {
      const r = byId[it.annotation_id];
      if (r) { it.label = r.label; it.subtype = r.subtype; it.confidence = r.confidence; it.notes = r.notes; }
    });
    persist(); renderList(); renderHeader(); renderForm();
  };
  reader.readAsText(file);
}
function parseCSVLine(line) {
  const out = []; let cur = ""; let inQ = false;
  for (let i = 0; i < line.length; i++) {
    const c = line[i];
    if (inQ) {
      if (c === '"' && line[i+1] === '"') { cur += '"'; i++; }
      else if (c === '"') inQ = false;
      else cur += c;
    } else {
      if (c === '"') inQ = true;
      else if (c === ',') { out.push(cur); cur = ""; }
      else cur += c;
    }
  }
  out.push(cur);
  return out;
}

document.getElementById("importInput").addEventListener("change", e => {
  if (e.target.files[0]) importCSV(e.target.files[0]);
});
document.getElementById("searchBox").addEventListener("input", renderList);
document.getElementById("bucketFilter").addEventListener("change", renderList);
document.getElementById("statusFilter").addEventListener("change", () => { renderList(); renderForm(); });

document.addEventListener("keydown", e => {
  if (e.target.tagName === "TEXTAREA" || e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  if (e.key >= "1" && e.key <= "6") { setLabel(LABELS[parseInt(e.key) - 1]); }
  else if (e.key === "Enter") { saveAndNext(); }
  else if (e.key === "ArrowRight") { nav(1); }
  else if (e.key === "ArrowLeft") { nav(-1); }
});

function init() {
  const buckets = [...new Set(MANIFEST.map(r => r.sampling_bucket))].sort();
  const bf = document.getElementById("bucketFilter");
  buckets.forEach(b => { const o = document.createElement("option"); o.value = b; o.textContent = b; bf.appendChild(o); });
  buildLabelButtons();
  buildConfButtons();
  renderList();
  renderHeader();
  renderForm();
}
init();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
