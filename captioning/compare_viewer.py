#!/usr/bin/env python3
"""Build a one-image-at-a-time caption comparison viewer (static HTML, data embedded).

Layout: the current image large on top; a divider; below it a field selector and a row of
captioner columns showing that field's value for the current image, so one caption field is
compared across captioners at a time. An "All fields" view shows the full field x captioner table.

Keys: left/right (or the buttons) change image; up/down (or the tabs) change field.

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
header,#split,#tabs{flex:0 0 auto}
header{display:flex;align-items:center;gap:12px;padding:8px 14px;background:#1c1c22;border-bottom:1px solid #2c2c34}
header h1{font-size:15px;margin:0;flex:1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
button{background:#2a2a33;color:#e6e6ea;border:1px solid #3a3a46;border-radius:6px;padding:6px 14px;font-size:14px;cursor:pointer}
button:hover{background:#353542}
#count{color:#9a9aa6;min-width:70px;text-align:center}
#top{flex:0 0 46vh;flex:0 0 46dvh;min-height:0;overflow:hidden;display:flex;justify-content:center;align-items:center;padding:8px;background:#0e0e11}
#top img{display:block;max-width:100%;max-height:100%;width:auto;height:auto;object-fit:contain;box-shadow:0 2px 16px #000a}
#split{position:relative;height:10px;cursor:row-resize;background:#1a1a20;display:flex;align-items:center;justify-content:center;touch-action:none;user-select:none}
#split::before{content:"";display:block;width:100%;height:3px;background:#4a4a5a}
#split:hover::before,#split.drag::before{background:#6d8cff}
#split::after{content:"";position:absolute;width:40px;height:6px;border-top:2px solid #9a9aa6;border-bottom:2px solid #9a9aa6}
body.dragging{cursor:row-resize;user-select:none}
body.dragging img{pointer-events:none}
#tabs{display:flex;flex-wrap:wrap;gap:4px;padding:8px 14px;background:#1c1c22;border-bottom:1px solid #2c2c34}
#tabs button{padding:4px 10px;font-size:13px}
#tabs button.on{background:#4b6bdf;border-color:#4b6bdf;color:#fff}
#bottom{flex:1 1 0;min-height:0;overflow:auto;padding:12px 14px}
.spread{display:grid;grid-template-columns:repeat(var(--n),minmax(220px,1fr));gap:10px;align-items:start}
.col{background:#1d1d24;border:1px solid #2c2c36;border-radius:8px;padding:10px}
.col h3{margin:0 0 6px;font-size:13px;color:#9ab4ff}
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
.warn{color:#ff7b7b}
.muted{color:#9a9aa6}
</style></head><body>
<header>
  <button id="prev" title="Previous image (←)">◀ Back</button>
  <span id="count"></span>
  <button id="next" title="Next image (→)">Next ▶</button>
  <h1 id="name"></h1>
  <span class="muted">← → image · ↑ ↓ field · drag the divider</span>
</header>
<div id="top"><img id="img" alt=""></div>
<div id="split" title="Drag to resize; double-click to reset"></div>
<div id="tabs"></div>
<div id="bottom"></div>
<script>
const DATA = __DATA__;
const FIELDS = __FIELDS__;
const VIEWS = [...FIELDS, ["_all", "All fields"]];
let i = 0, f = 0;
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const swatches = p => (p && p.length) ? p.map(c => `<span class="sw" style="background:${esc(c)}" title="${esc(c)}"></span>`).join("") + `<div class="hex">${p.map(esc).join(" ")}</div>` : `<span class="empty">none</span>`;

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
const txt = s => (s === undefined || s === "") ? `<span class="empty">empty</span>` : `<div class="val">${esc(s)}</div>`;

function render() {
  const s = DATA.samples[i];
  document.getElementById("img").src = s.src;
  document.getElementById("name").textContent = s.stem + (s.size ? `  (${s.size})` : "");
  document.getElementById("count").textContent = `${i + 1} / ${DATA.samples.length}`;
  document.getElementById("tabs").innerHTML = VIEWS.map((v, k) => `<button class="${k === f ? "on" : ""}" data-k="${k}">${esc(v[1])}</button>`).join("");
  const key = VIEWS[f][0], runs = DATA.runs;
  let html;
  if (key === "_all") {
    html = `<table class="all"><tr><th class="k"></th>${runs.map(r => `<th>${esc(r)}</th>`).join("")}</tr>` +
      FIELDS.map(([k, label]) => `<tr><td class="k">${esc(label)}</td>${runs.map(r => `<td>${value(s.caps[r], k, s.stats[r])}</td>`).join("")}</tr>`).join("") + `</table>`;
  } else {
    html = `<div class="spread" style="--n:${runs.length}">` +
      runs.map(r => `<div class="col"><h3>${esc(r)}</h3>${value(s.caps[r], key, s.stats[r])}</div>`).join("") + `</div>`;
  }
  document.getElementById("bottom").innerHTML = html;
  location.hash = `${i + 1}/${key}`;
}
const go = d => { i = (i + d + DATA.samples.length) % DATA.samples.length; render(); };
const field = d => { f = (f + d + VIEWS.length) % VIEWS.length; render(); };
document.getElementById("prev").onclick = () => go(-1);
document.getElementById("next").onclick = () => go(1);
document.getElementById("tabs").onclick = e => { const k = e.target.dataset.k; if (k !== undefined) { f = +k; render(); } };
document.addEventListener("keydown", e => {
  if (e.key === "ArrowRight") { go(1); e.preventDefault(); }
  else if (e.key === "ArrowLeft") { go(-1); e.preventDefault(); }
  else if (e.key === "ArrowDown") { field(1); e.preventDefault(); }
  else if (e.key === "ArrowUp") { field(-1); e.preventDefault(); }
});
// draggable divider between image and comparison panel; height remembered across reloads
const top_ = document.getElementById("top"), split = document.getElementById("split");
const clampTop = px => Math.max(60, Math.min(px, window.innerHeight - 160));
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
if (h[0] && +h[0] >= 1 && +h[0] <= DATA.samples.length) i = +h[0] - 1;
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
    data = {"runs": [n for n, _ in runs], "samples": samples}
    page = (
        HTML.replace("__TITLE__", a.title)
        .replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
        .replace("__FIELDS__", json.dumps(FIELDS))
    )
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out} ({len(samples)} images x {len(runs)} captioners)")


if __name__ == "__main__":
    main()
