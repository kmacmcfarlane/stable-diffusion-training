#!/usr/bin/env python3
"""Build a one-image-at-a-time caption comparison viewer (static HTML, data embedded).

Layout: the current image large on top; a divider; below it a field selector and a row of
captioner columns showing that field's value for the current image, so one caption field is
compared across captioners at a time. An "All fields" view shows the full field x captioner table.

Rating: click a caption cell (or press its column number) once = usable, twice = strong, a
third time clears; 0 marks "none usable" for the field. A progress bar counts reviewed fields
(a field is reviewed once anything in it is rated or marked none usable). Results (R) shows
field x captioner score totals and copies, saves or imports the selections as JSON. Blind (B)
hides captioner names and shuffles columns per image. Ratings live in the browser's
localStorage, keyed by the page id (title + images + captioners).

Keys: left/right image, up/down field, 1-9 rate column, 0 none usable, R results, B blind, Esc.

  compare_viewer.py --images IMAGES_DIR --out viewer.html NAME=RUN_DIR [NAME=RUN_DIR ...]

IMAGES_DIR holds <stem>.jpg previews, referenced relatively from the page.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

FIELDS = [
    ("high_level_description", "High-level description"),
    ("aesthetics", "Aesthetics"),
    ("art_style", "Art style / photo"),
    ("lighting", "Lighting"),
    ("medium", "Medium"),
    ("color_palette", "Colour palette"),
    ("background", "Background"),
    ("elements", "Elements"),
    ("_stats", "Stats"),
]

HTML = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>__TITLE__</title>
<style>
*{box-sizing:border-box}
html,body{height:100%;overflow:hidden}
body{margin:0;background:#141418;color:#e6e6ea;font:14px/1.5 system-ui,sans-serif;height:100vh;height:100dvh;display:flex;flex-direction:column}
header,#split,#tabs,#prog{flex:0 0 auto}
header{display:flex;align-items:center;gap:10px;padding:8px 14px;background:#1c1c22;border-bottom:1px solid #2c2c34}
header h1{font-size:14px;margin:0;flex:1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
button{background:#2a2a33;color:#e6e6ea;border:1px solid #3a3a46;border-radius:6px;padding:6px 12px;font-size:14px;cursor:pointer}
button:hover{background:#353542}
button.on{background:#4b6bdf;border-color:#4b6bdf;color:#fff}
#count{color:#9a9aa6;min-width:64px;text-align:center}
#prog{height:22px;background:#101014;position:relative;border-bottom:1px solid #2c2c34;cursor:pointer}
#progfill{position:absolute;left:0;top:0;bottom:0;background:linear-gradient(90deg,#2f8f5b,#4bbf7b);transition:width .2s}
#progticks{position:absolute;inset:0;display:flex}
#progticks span{flex:1;border-right:1px solid #0006;position:relative}
#progticks span.cur{outline:2px solid #fff;outline-offset:-2px}
#progticks span i{position:absolute;left:0;bottom:0;height:4px;background:#ffd34d}
#progtext{position:absolute;right:8px;top:1px;font-size:12px;color:#fff;text-shadow:0 1px 2px #000;pointer-events:none}
#top{flex:0 0 42vh;flex:0 0 42dvh;min-height:0;overflow:hidden;display:flex;justify-content:center;align-items:center;padding:8px;background:#0e0e11}
#top img{display:block;max-width:100%;max-height:100%;width:auto;height:auto;object-fit:contain;box-shadow:0 2px 16px #000a}
#split{position:relative;height:10px;cursor:row-resize;background:#1a1a20;display:flex;align-items:center;justify-content:center;touch-action:none;user-select:none}
#split::before{content:"";display:block;width:100%;height:3px;background:#4a4a5a}
#split:hover::before,#split.drag::before{background:#6d8cff}
#split::after{content:"";position:absolute;width:40px;height:6px;border-top:2px solid #9a9aa6;border-bottom:2px solid #9a9aa6}
body.dragging{cursor:row-resize;user-select:none}
body.dragging img{pointer-events:none}
#tabs{display:flex;flex-wrap:wrap;align-items:center;gap:4px;padding:8px 14px;background:#1c1c22;border-bottom:1px solid #2c2c34}
#tabs button{padding:4px 10px;font-size:13px}
#tabs button.done::after{content:" ✓";color:#4bbf7b}
#tabs button.on.done::after{color:#d8ffe6}
.gap{flex:1}
#note{width:280px;background:#101014;color:#e6e6ea;border:1px solid #3a3a46;border-radius:6px;padding:4px 8px;font:13px system-ui}
#bottom{flex:1 1 0;min-height:0;overflow:auto;padding:12px 14px}
.hint{color:#9a9aa6;font-size:12px;margin:0 0 8px}
.spread{display:grid;grid-template-columns:repeat(var(--n),minmax(220px,1fr));gap:10px;align-items:start}
.col{background:#1d1d24;border:2px solid #2c2c36;border-radius:8px;padding:10px;cursor:pointer;position:relative}
.col:hover,.rc:hover{border-color:#55556a}
.r1{border-color:#3fbf73 !important;background:#18261e}
.r2{border-color:#ffd34d !important;background:#2a2714}
.badge{position:absolute;top:6px;right:8px;font-size:12px;font-weight:700}
.r1 .badge{color:#3fbf73} .r2 .badge{color:#ffd34d}
.col h3{margin:0 0 6px;font-size:13px;color:#9ab4ff;padding-right:60px}
.col h3 kbd{background:#2a2a33;border:1px solid #3a3a46;border-radius:3px;padding:0 4px;font-size:11px;color:#ccc;margin-right:4px}
.val{white-space:pre-wrap}
.empty{color:#777;font-style:italic}
.sw{display:inline-block;width:26px;height:26px;border-radius:4px;border:1px solid #0008;margin:0 3px 3px 0;vertical-align:middle}
.hex{font:11px monospace;color:#aaa}
ol{margin:0;padding-left:20px} li{margin:0 0 6px}
li .pal{margin-top:2px}
table.all{border-collapse:collapse;width:100%;table-layout:fixed}
table.all th,table.all td{border:1px solid #2c2c36;padding:6px 8px;vertical-align:top;text-align:left}
table.all th{background:#1d1d24;color:#9ab4ff;font-size:13px;position:sticky;top:-12px;z-index:1}
table.all td.k{width:140px;color:#9ab4ff;font-weight:600;background:#1a1a20}
table.all td.rc{cursor:pointer;border-width:2px;position:relative}
.nonebtn{margin-top:10px}
.warn{color:#ff7b7b}
.muted{color:#9a9aa6}
#overlay{position:fixed;inset:0;background:#000b;display:none;align-items:center;justify-content:center;z-index:10}
#overlay.show{display:flex}
#panel{background:#1b1b21;border:1px solid #3a3a46;border-radius:10px;padding:18px 20px;max-width:min(1200px,95vw);max-height:90vh;overflow:auto}
#panel h2{margin:0 0 10px;font-size:17px}
#panel h3{margin:16px 0 6px;font-size:14px;color:#9ab4ff}
table.res{border-collapse:collapse;font-size:13px}
table.res th,table.res td{border:1px solid #33333d;padding:5px 10px;text-align:right}
table.res th{background:#23232b;color:#9ab4ff}
table.res td:first-child,table.res th:first-child{text-align:left}
table.res tr.tot td,table.res td.tot{font-weight:700;background:#202028}
table.res td .sub{color:#9a9aa6;font-weight:400;font-size:11px}
.heat{background:rgba(63,191,115,var(--a))}
.rowbtns{display:flex;gap:8px;flex-wrap:wrap;margin-top:14px}
#io{width:100%;height:120px;margin-top:10px;background:#101014;color:#cfcfd6;border:1px solid #3a3a46;border-radius:6px;font:12px monospace;display:none}
</style></head><body>
<header>
  <button id="prev" title="Previous image (←)">◀ Back</button>
  <span id="count"></span>
  <button id="next" title="Next image (→)">Next ▶</button>
  <h1 id="name"></h1>
  <button id="blind" title="Hide captioner names and shuffle columns per image (B)">Blind</button>
  <button id="resbtn" title="Results, export, import (R)">Results</button>
</header>
<div id="prog" title="Fields reviewed across all images; click a segment to jump to that image"><div id="progfill"></div><div id="progticks"></div><div id="progtext"></div></div>
<div id="top"><img id="img" alt=""></div>
<div id="split" title="Drag to resize; double-click to reset"></div>
<div id="tabs"></div>
<div id="bottom"></div>
<div id="overlay"><div id="panel"></div></div>
<script>
const DATA = __DATA__;
const FIELDS = __FIELDS__;
const RATED = FIELDS.filter(([k]) => k !== "_stats");
const VIEWS = [...FIELDS, ["_all", "All fields"]];
const KEY = "captionRatings:" + DATA.id;
const N = DATA.samples.length;
let i = 0, f = 0;
// state: r[stem][field][run] = 1 usable | 2 strong; none[stem][field] = true; notes[stem] = text
// Imported or stored data is untrusted: keep only known images, fields and captioners, scores 1|2,
// string notes; state objects have no prototype so keys like __proto__ are inert.
const STEMS = new Set(DATA.samples.map(s => s.stem)), RUNS = new Set(DATA.runs);
const RKEYS = new Set(FIELDS.filter(([k]) => k !== "_stats").map(([k]) => k));
const dict = () => Object.create(null);
function sanitize(o) {
  const out = { r: dict(), none: dict(), notes: dict(), blind: !!(o && o.blind === true), shownDone: !!(o && o.shownDone === true) };
  const put = (stem, k, r, v) => {
    if (!STEMS.has(stem) || !RKEYS.has(k) || !RUNS.has(r) || !(v === 1 || v === 2)) return;
    (out.r[stem] = out.r[stem] || dict());
    (out.r[stem][k] = out.r[stem][k] || dict())[r] = v;
  };
  const markNone = (stem, k) => { if (STEMS.has(stem) && RKEYS.has(k)) (out.none[stem] = out.none[stem] || dict())[k] = true; };
  if (!o || typeof o !== "object") return out;
  if (Array.isArray(o.ratings)) for (const e of o.ratings) if (Array.isArray(e)) put(e[0], e[1], e[2], e[3]);   // export format
  if (o.r && typeof o.r === "object") for (const stem of Object.keys(o.r)) {                                   // stored format
    const fs = o.r[stem]; if (!fs || typeof fs !== "object") continue;
    for (const k of Object.keys(fs)) { const rs = fs[k]; if (rs && typeof rs === "object") for (const r of Object.keys(rs)) put(stem, k, r, rs[r]); }
  }
  if (Array.isArray(o.none_usable)) for (const e of o.none_usable) if (Array.isArray(e)) markNone(e[0], e[1]);
  if (o.none && typeof o.none === "object") for (const stem of Object.keys(o.none)) {
    const fs = o.none[stem]; if (fs && typeof fs === "object") for (const k of Object.keys(fs)) if (fs[k] === true) markNone(stem, k);
  }
  if (o.notes && typeof o.notes === "object") for (const stem of Object.keys(o.notes)) {
    if (STEMS.has(stem) && typeof o.notes[stem] === "string") out.notes[stem] = o.notes[stem].slice(0, 5000);
  }
  return out;
}
let S = sanitize(null);
try { S = sanitize(JSON.parse(localStorage.getItem(KEY) || "{}")); } catch (e) {}
const save = () => localStorage.setItem(KEY, JSON.stringify(S));

const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const swatches = p => (p && p.length) ? p.map(c => `<span class="sw" style="background:${esc(c)}" title="${esc(c)}"></span>`).join("") + `<div class="hex">${p.map(esc).join(" ")}</div>` : `<span class="empty">none</span>`;
const txt = s => (s === undefined || s === "") ? `<span class="empty">empty</span>` : `<div class="val">${esc(s)}</div>`;

function value(cap, key, stats) {
  if (!cap) return `<span class="empty">no caption</span>`;
  const sd = cap.style_description || {}, cd = cap.compositional_deconstruction || {};
  switch (key) {
    case "high_level_description": return txt(cap.high_level_description);
    case "aesthetics": case "lighting": case "medium": return txt(sd[key]);
    case "art_style": return sd.art_style !== undefined ? txt(sd.art_style) : `<span class="muted">photo:</span> ${txt(sd.photo)}`;
    case "color_palette": return swatches(sd.color_palette);
    case "background": return txt(cd.background);
    case "elements": {
      const els = cd.elements || [];
      if (!els.length) return `<span class="empty">none</span>`;
      return `<div class="muted">${els.length} element${els.length > 1 ? "s" : ""}</div><ol>` + els.map(e =>
        `<li>${e.type === "text" ? `<b>[text: ${esc(e.text)}]</b> ` : ""}${esc(e.desc)}${e.color_palette ? `<div class="pal">${swatches(e.color_palette)}</div>` : ""}</li>`).join("") + `</ol>`;
    }
    case "_stats": {
      if (!stats) return `<span class="empty">no stats</span>`;
      const w = stats.warnings || [];
      return `${stats.tokens} tokens<br>${stats.elements} elements<br>medium: ${esc(stats.medium)}<br>` +
        (w.length ? `<span class="warn">${w.length} verifier warnings:<br>${w.map(esc).join("<br>")}</span>` : `verifier: pass`);
    }
  }
}

// ---- ratings
const rating = (stem, key, run) => ((S.r[stem] || {})[key] || {})[run] || 0;
function setRating(stem, key, run, v) {
  S.r[stem] = S.r[stem] || dict(); S.r[stem][key] = S.r[stem][key] || dict();
  if (v) S.r[stem][key][run] = v; else delete S.r[stem][key][run];
  if (v && S.none[stem]) delete S.none[stem][key];
  save();
}
const cycle = (stem, key, run) => setRating(stem, key, run, (rating(stem, key, run) + 1) % 3);
const fieldDone = (stem, key) => Object.keys((S.r[stem] || {})[key] || {}).length > 0 || !!(S.none[stem] || {})[key];
const imageDone = stem => RATED.filter(([k]) => fieldDone(stem, k)).length;
function toggleNone(stem, key) {
  S.none[stem] = S.none[stem] || dict();
  if (S.none[stem][key]) delete S.none[stem][key];
  else { S.none[stem][key] = true; if (S.r[stem]) delete S.r[stem][key]; }
  save();
}

// ---- blind mode: per-image deterministic shuffle, letters instead of names
function hash(s) { let h = 2166136261; for (const c of s) { h ^= c.charCodeAt(0); h = Math.imul(h, 16777619); } return h >>> 0; }
function order(stem) {
  const runs = [...DATA.runs];
  if (!S.blind) return runs;
  let h = hash(stem);
  for (let k = runs.length - 1; k > 0; k--) { h = Math.imul(h ^ (h >>> 15), 2246822507) >>> 0; const j = h % (k + 1); [runs[k], runs[j]] = [runs[j], runs[k]]; }
  return runs;
}
const label = (run, pos) => S.blind ? `Captioner ${String.fromCharCode(65 + pos)}` : run;
const cls = v => (v === 1 || v === 2) ? "r" + v : "";
const badge = v => v === 2 ? `<span class="badge">★★ strong</span>` : v === 1 ? `<span class="badge">✓ usable</span>` : "";

// ---- progress
function progress() {
  let done = 0;
  const ticks = DATA.samples.map((s, k) => {
    const d = imageDone(s.stem); done += d;
    return `<span class="${k === i ? "cur" : ""}" data-k="${k}" title="${k + 1}: ${d}/${RATED.length} fields"><i style="width:${100 * d / RATED.length}%"></i></span>`;
  }).join("");
  const total = N * RATED.length;
  document.getElementById("progfill").style.width = (100 * done / total) + "%";
  document.getElementById("progticks").innerHTML = ticks;
  const full = DATA.samples.filter(s => imageDone(s.stem) === RATED.length).length;
  document.getElementById("progtext").textContent = `${done}/${total} fields · ${full}/${N} images complete`;
  return done === total;
}

function render() {
  const s = DATA.samples[i];
  document.getElementById("img").src = s.src;
  document.getElementById("name").textContent = s.stem + (s.size ? `  (${s.size})` : "");
  document.getElementById("count").textContent = `${i + 1} / ${N}`;
  document.getElementById("blind").classList.toggle("on", S.blind);
  const key = VIEWS[f][0], runs = order(s.stem);
  document.getElementById("tabs").innerHTML = VIEWS.map((v, k) =>
    `<button class="${k === f ? "on" : ""} ${RATED.some(([rk]) => rk === v[0]) && fieldDone(s.stem, v[0]) ? "done" : ""}" data-k="${k}">${esc(v[1])}</button>`).join("") +
    `<span class="gap"></span><input id="note" placeholder="note for this image (saved)" value="${esc(S.notes[s.stem] || "")}">`;
  document.getElementById("note").oninput = e => { const t = e.target.value; if (t) S.notes[s.stem] = t.slice(0, 5000); else delete S.notes[s.stem]; save(); };
  const rateable = RATED.some(([k]) => k === key);
  let html;
  if (key === "_all") {
    html = `<p class="hint">Click a cell: once = usable ✓, twice = strong ★★, third time clears.</p>` +
      `<table class="all"><tr><th class="k"></th>${runs.map((r, p) => `<th>${esc(label(r, p))}</th>`).join("")}</tr>` +
      FIELDS.map(([k, lab]) => `<tr><td class="k">${esc(lab)}${k !== "_stats" && fieldDone(s.stem, k) ? " ✓" : ""}</td>${runs.map(r => {
        const v = k === "_stats" ? 0 : rating(s.stem, k, r);
        return `<td class="${k === "_stats" ? "" : "rc"} ${cls(v)}" data-run="${esc(r)}" data-field="${k}">${badge(v)}${value(s.caps[r], k, s.stats[r])}</td>`;
      }).join("")}</tr>`).join("") + `</table>`;
  } else {
    html = (rateable ? `<p class="hint">Click a caption (or press its number): once = usable ✓, twice = strong ★★, third time clears. Press 0 if none is usable.</p>` : "") +
      `<div class="spread" style="--n:${runs.length}">` +
      runs.map((r, p) => {
        const v = rateable ? rating(s.stem, key, r) : 0;
        return `<div class="col ${cls(v)}" data-run="${esc(r)}" data-field="${rateable ? key : ""}">${badge(v)}<h3>${rateable ? `<kbd>${p + 1}</kbd>` : ""}${esc(label(r, p))}</h3>${value(s.caps[r], key, s.stats[r])}</div>`;
      }).join("") + `</div>` +
      (rateable ? `<button class="nonebtn ${(S.none[s.stem] || {})[key] ? "on" : ""}" id="nonebtn">None usable for this field (0)</button>` : "");
  }
  document.getElementById("bottom").innerHTML = html;
  const nb = document.getElementById("nonebtn");
  if (nb) nb.onclick = () => { toggleNone(s.stem, key); render(); };
  history.replaceState(null, "", `#${i + 1}/${key}`);
  if (progress() && !S.shownDone) { S.shownDone = true; save(); showResults(); }
}

document.getElementById("bottom").addEventListener("click", e => {
  const c = e.target.closest("[data-run]");
  if (!c || !c.dataset.field || e.target.closest("button")) return;
  if (window.getSelection && String(window.getSelection()).length) return; // selecting text, not rating
  cycle(DATA.samples[i].stem, c.dataset.field, c.dataset.run); render();
});
document.getElementById("progticks").addEventListener("click", e => { const k = e.target.closest("[data-k]"); if (k) { i = +k.dataset.k; render(); } });

// ---- results, export, import
function tally() {
  const t = {}; // t[field][run] = {score, usable, strong}
  for (const [k] of RATED) { t[k] = {}; for (const r of DATA.runs) t[k][r] = { score: 0, usable: 0, strong: 0 }; }
  for (const s of DATA.samples) for (const [k] of RATED) for (const r of DATA.runs) {
    const v = rating(s.stem, k, r); if (!v) continue;
    t[k][r].score += v; if (v === 1) t[k][r].usable++; else t[k][r].strong++;
  }
  return t;
}
function exportObj() {
  const ratings = [], none = [];
  for (const s of DATA.samples) for (const [k] of RATED) {
    for (const r of DATA.runs) { const v = rating(s.stem, k, r); if (v) ratings.push([s.stem, k, r, v]); }
    if ((S.none[s.stem] || {})[k]) none.push([s.stem, k]);
  }
  const t = tally(), summary = {};
  for (const r of DATA.runs) { summary[r] = {}; for (const [k] of RATED) summary[r][k] = t[k][r].score; summary[r].total = RATED.reduce((a, [k]) => a + t[k][r].score, 0); }
  return { kind: "caption-ratings/v1", page: DATA.id, title: document.title, saved: new Date().toISOString(),
    scale: "1 = usable, 2 = strong", runs: DATA.runs, fields: RATED.map(([k]) => k), images: DATA.samples.map(s => s.stem),
    ratings, none_usable: none, notes: S.notes, summary };
}
function showResults() {
  const t = tally(), runs = DATA.runs, max = N * 2;
  const colTot = r => RATED.reduce((a, [k]) => a + t[k][r].score, 0);
  const rowTot = k => runs.reduce((a, r) => a + t[k][r].score, 0);
  const grand = runs.reduce((a, r) => a + colTot(r), 0);
  const cell = x => `<td class="heat" style="--a:${(Number(x.score) / max * 0.9).toFixed(2)}">${Number(x.score)}<div class="sub">✓${Number(x.usable)} ★${Number(x.strong)}</div></td>`;
  let h = `<h2>Results</h2><div class="muted">Score per cell = usable ×1 + strong ×2, summed over ${N} images (max ${max} per cell). ` +
    `${progress() ? "All fields reviewed." : "Not finished yet: totals so far."}</div>`;
  h += `<h3>By field and captioner</h3><table class="res"><tr><th>Field</th>${runs.map(r => `<th>${esc(r)}</th>`).join("")}<th>Total</th></tr>` +
    RATED.map(([k, lab]) => `<tr><td>${esc(lab)}</td>${runs.map(r => cell(t[k][r])).join("")}<td class="tot">${rowTot(k)}</td></tr>`).join("") +
    `<tr class="tot"><td>Total</td>${runs.map(r => `<td>${colTot(r)}<div class="sub">${(100 * colTot(r) / (max * RATED.length)).toFixed(0)}% of max</div></td>`).join("")}<td>${grand}</td></tr></table>`;
  const ranked = [...runs].sort((a, b) => colTot(b) - colTot(a));
  h += `<h3>Ranking</h3><ol>${ranked.map(r => `<li>${esc(r)}: ${colTot(r)}</li>`).join("")}</ol>`;
  const noneCount = Object.values(S.none).reduce((a, o) => a + Object.keys(o).length, 0);
  h += `<div class="muted">"None usable" marked on ${noneCount} image-field(s). Notes on ${Object.keys(S.notes).length} image(s).</div>`;
  h += `<div class="rowbtns"><button id="copy">Copy selections (JSON)</button><button id="dl">Save selections (.json)</button>` +
    `<button id="imp">Import…</button><button id="clr">Clear all</button><span class="gap"></span><button id="close">Close (Esc)</button></div>` +
    `<textarea id="io" spellcheck="false"></textarea><input type="file" id="file" accept=".json,application/json" style="display:none">`;
  const P = document.getElementById("panel"); P.innerHTML = h;
  document.getElementById("overlay").classList.add("show");
  const io = document.getElementById("io");
  document.getElementById("copy").onclick = async () => {
    const text = JSON.stringify(exportObj());
    try { await navigator.clipboard.writeText(text); document.getElementById("copy").textContent = "Copied ✓"; }
    catch (e) { io.style.display = "block"; io.value = text; io.select(); document.execCommand("copy"); document.getElementById("copy").textContent = "Selected below — copy it"; }
  };
  document.getElementById("dl").onclick = () => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([JSON.stringify(exportObj(), null, 1)], { type: "application/json" }));
    a.download = `caption-ratings-${DATA.id}-${new Date().toISOString().slice(0, 16).replace(/[:T]/g, "")}.json`; a.click();
  };
  document.getElementById("imp").onclick = () => document.getElementById("file").click();
  document.getElementById("file").onchange = async e => {
    let o; try { o = JSON.parse(await e.target.files[0].text()); } catch (err) { alert("Not a JSON file."); return; }
    const blind = S.blind; S = sanitize(o); S.blind = blind;
    save(); render(); showResults();
  };
  document.getElementById("clr").onclick = () => { if (confirm("Clear every rating, 'none usable' mark and note on this page?")) { const blind = S.blind; S = sanitize(null); S.blind = blind; save(); render(); showResults(); } };
  document.getElementById("close").onclick = hideResults;
}
const hideResults = () => document.getElementById("overlay").classList.remove("show");
document.getElementById("overlay").addEventListener("click", e => { if (e.target.id === "overlay") hideResults(); });
document.getElementById("resbtn").onclick = showResults;
document.getElementById("blind").onclick = () => { S.blind = !S.blind; save(); render(); };

// ---- navigation and keys
const go = d => { i = (i + d + N) % N; render(); };
const field = d => { f = (f + d + VIEWS.length) % VIEWS.length; render(); };
document.getElementById("prev").onclick = () => go(-1);
document.getElementById("next").onclick = () => go(1);
document.getElementById("tabs").addEventListener("click", e => { const k = e.target.dataset.k; if (k !== undefined) { f = +k; render(); } });
document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") { if (e.key === "Escape") e.target.blur(); return; }
  const open = document.getElementById("overlay").classList.contains("show");
  if (e.key === "Escape") { hideResults(); return; }
  if (open) return;
  const key = VIEWS[f][0], stem = DATA.samples[i].stem;
  if (e.key === "ArrowRight") go(1);
  else if (e.key === "ArrowLeft") go(-1);
  else if (e.key === "ArrowDown") field(1);
  else if (e.key === "ArrowUp") field(-1);
  else if (e.key === "r" || e.key === "R") showResults();
  else if (e.key === "b" || e.key === "B") { S.blind = !S.blind; save(); render(); }
  else if (/^[1-9]$/.test(e.key) && RATED.some(([k]) => k === key)) {
    const run = order(stem)[+e.key - 1]; if (!run) return; cycle(stem, key, run); render();
  } else if (e.key === "0" && RATED.some(([k]) => k === key)) { toggleNone(stem, key); render(); }
  else return;
  e.preventDefault();
});

// ---- draggable divider between image and comparison panel; height remembered across reloads
const top_ = document.getElementById("top"), split = document.getElementById("split");
const clampTop = px => Math.max(60, Math.min(px, window.innerHeight - 180));
const setTop = px => { top_.style.flexBasis = clampTop(px) + "px"; };
const saved = +localStorage.getItem("viewerTopPx");
if (saved) setTop(saved);
split.addEventListener("pointerdown", e => {
  e.preventDefault(); split.setPointerCapture(e.pointerId);
  const startY = e.clientY, startH = top_.getBoundingClientRect().height;
  split.classList.add("drag"); document.body.classList.add("dragging");
  const move = ev => setTop(startH + ev.clientY - startY);
  const up = () => {
    split.removeEventListener("pointermove", move); split.removeEventListener("pointerup", up);
    split.classList.remove("drag"); document.body.classList.remove("dragging");
    localStorage.setItem("viewerTopPx", Math.round(top_.getBoundingClientRect().height));
  };
  split.addEventListener("pointermove", move); split.addEventListener("pointerup", up);
});
split.addEventListener("dblclick", () => { top_.style.flexBasis = ""; localStorage.removeItem("viewerTopPx"); });
window.addEventListener("resize", () => { if (top_.style.flexBasis) setTop(parseFloat(top_.style.flexBasis)); });

const h = location.hash.slice(1).split("/");
if (h[0] && +h[0] >= 1 && +h[0] <= N) i = +h[0] - 1;
if (h[1]) { const k = VIEWS.findIndex(v => v[0] === h[1]); if (k >= 0) f = k; }
render();
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="Ideogram 4 caption comparison")
    ap.add_argument("--sizes", help="optional JSON {stem: [w, h]} of original image sizes")
    ap.add_argument("runs", nargs="+", help="NAME=RUN_DIR")
    a = ap.parse_args()
    runs = [(n, Path(d)) for n, d in (r.split("=", 1) for r in a.runs)]
    out = Path(a.out)
    sizes = json.loads(Path(a.sizes).read_text()) if a.sizes else {}
    checks = {}
    for n, d in runs:
        cj = d / "check.json"
        checks[n] = {r["stem"]: r for r in json.loads(cj.read_text())} if cj.exists() else {}
    samples = []
    for img in sorted(Path(a.images).glob("*.jpg")):
        caps = {}
        for n, d in runs:
            f = d / f"{img.stem}.json"
            caps[n] = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
        sz = sizes.get(img.stem)
        samples.append(
            {
                "stem": img.stem,
                "src": os.path.relpath(img, out.parent),
                "size": f"{sz[0]}×{sz[1]}" if sz else "",
                "caps": caps,
                "stats": {n: checks[n].get(img.stem) for n, _ in runs},
            }
        )
    import hashlib

    page_id = hashlib.sha1(json.dumps([a.title, [s["stem"] for s in samples], [n for n, _ in runs]]).encode()).hexdigest()[:10]
    data = {"id": page_id, "runs": [n for n, _ in runs], "samples": samples}
    page = (
        HTML.replace("__TITLE__", a.title)
        .replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
        .replace("__FIELDS__", json.dumps(FIELDS))
    )
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out} ({len(samples)} images x {len(runs)} captioners)")


if __name__ == "__main__":
    main()
