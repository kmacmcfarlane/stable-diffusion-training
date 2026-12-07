#!/usr/bin/env python3
"""Build a static review page for LoRA training-run evaluation grids (data embedded, images relative).

Reads the mirror that fetch_grids.py writes (RUNS_DIR/<run>/<tag>/<prompt>__s<seed>__<preset>.jpg,
<run>/e1-prompts.json, <run>/summary.json) and writes RUNS_DIR/index.html (or --out).

The page: pick a run, or two to compare (stacked rows or side by side). The matrix has prompts as
rows (ablation variants of one subject kept together) and checkpoints as columns (base, step
500 ... final). Toggles: sampler preset (normal CFG, CFG1 = conditional pass only, or both
stacked), seed, prompt kind and variant filters, thumbnail size, caption panel. Click an image for
the large view: left/right = checkpoint, up/down = prompt.

Rating (browser localStorage, keyed by the page title): the best checkpoint per prompt (star),
the best checkpoint per run, "overbaked" and "no style" flags per run x prompt x checkpoint,
a notes box per run. Results (R) shows the tallies and copies, saves or imports the ratings as
JSON (kind "lora-grid-ratings/v1"). Imports are sanitised; nothing untrusted reaches innerHTML.

  grid_review_page.py RUNS_DIR [--out RUNS_DIR/index.html] [--title "..."] [RUN ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

SAFE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
IMG = re.compile(r"^(?P<prompt>[A-Za-z0-9._-]+?)__s(?P<seed>\d+)__(?P<preset>[A-Za-z0-9_]+)\.jpg$")
VARIANT_ORDER = ["phrase", "slug", "phraseonly", "none"]
PRESET_ORDER = ["V4_DEFAULT_20", "CFG1_20"]


def tag_key(t: str):
    if t == "base":
        return (0, 0, t)
    m = re.search(r"(\d+)$", t)
    if t == "final":
        return (2, 0, t)
    return (1, int(m.group(1)) if m else 0, t)


def tag_label(t: str) -> str:
    m = re.fullmatch(r"step0*(\d+)", t)
    return m.group(1) if m else t


def load_run(d: Path) -> dict | None:
    pj = d / "e1-prompts.json"
    if not pj.is_file():
        return None
    prompts = {}
    for p in json.loads(pj.read_text(encoding="utf-8")):
        if isinstance(p, dict) and SAFE.match(str(p.get("name", ""))):
            prompts[p["name"]] = {"kind": str(p.get("kind", "")), "variant": str(p.get("variant", "")),
                                  "caption": p.get("caption")}
    images, seeds, presets = {}, set(), set()
    for td in sorted((x for x in d.iterdir() if x.is_dir() and SAFE.match(x.name)), key=lambda x: tag_key(x.name)):
        files = []
        for f in sorted(td.glob("*.jpg")):
            m = IMG.match(f.name)
            if m:
                files.append(f.stem)
                seeds.add(int(m["seed"]))
                presets.add(m["preset"])
        if files:
            images[td.name] = files
    sj = d / "summary.json"
    summary = json.loads(sj.read_text()) if sj.is_file() else {}
    return {"name": d.name, "summary": summary, "tags": list(images), "prompts": prompts, "images": images,
            "_seeds": seeds, "_presets": presets}


def subject(name: str, variant: str) -> str:
    return name[: -len(variant) - 1] if variant and name.endswith("-" + variant) else name


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs_dir", help="local mirror written by fetch_grids.py")
    ap.add_argument("--out", help="output HTML (default RUNS_DIR/index.html)")
    ap.add_argument("--title", default="LoRA grid review")
    ap.add_argument("runs", nargs="*", help="only these runs (default: all)")
    a = ap.parse_args()
    root = Path(a.runs_dir)
    out = Path(a.out) if a.out else root / "index.html"
    runs = []
    for d in sorted(x for x in root.iterdir() if x.is_dir() and SAFE.match(x.name)):
        if a.runs and d.name not in a.runs:
            continue
        r = load_run(d)
        if r:
            runs.append(r)
    if not runs:
        raise SystemExit(f"no runs with e1-prompts.json under {root}")

    # prompt order: subjects in first-seen order, ablation variants of a subject together
    order, meta = [], {}
    for r in runs:
        for n, p in r["prompts"].items():
            if n not in meta:
                meta[n] = {"name": n, "kind": p["kind"], "variant": p["variant"], "subject": subject(n, p["variant"])}
                order.append(n)
    subj_first = {}
    for k, n in enumerate(order):
        subj_first.setdefault(meta[n]["subject"], k)
    vk = lambda v: VARIANT_ORDER.index(v) if v in VARIANT_ORDER else len(VARIANT_ORDER)
    first = {n: k for k, n in enumerate(order)}
    order.sort(key=lambda n: (subj_first[meta[n]["subject"]], vk(meta[n]["variant"]), first[n]))

    seeds = sorted(set().union(*(r.pop("_seeds") for r in runs)))
    presets = sorted(set().union(*(r.pop("_presets") for r in runs)),
                     key=lambda p: (PRESET_ORDER.index(p) if p in PRESET_ORDER else 99, p))
    tags = sorted({t for r in runs for t in r["tags"]}, key=tag_key)
    rel = os.path.relpath(root, out.parent).replace(os.sep, "/")
    data = {
        "id": hashlib.sha1(a.title.encode()).hexdigest()[:10],
        "base": "" if rel == "." else rel + "/",
        "runs": runs,
        "prompts": [meta[n] for n in order],
        "seeds": seeds,
        "presets": presets,
        "tagLabels": {t: tag_label(t) for t in tags},
        "tagOrder": tags,
        "kinds": sorted({m["kind"] for m in meta.values()}),
        "variants": sorted({m["variant"] for m in meta.values()}, key=vk),
    }
    page = HTML.replace("__TITLE__", a.title.replace("&", "&amp;").replace("<", "&lt;")).replace(
        "__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    out.write_text(page, encoding="utf-8")
    n_img = sum(len(v) for r in runs for v in r["images"].values())
    print(f"wrote {out}: {len(runs)} run(s), {len(order)} prompts, {len(tags)} checkpoints, {n_img} images")


HTML = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>__TITLE__</title>
<style>
*{box-sizing:border-box}
html,body{height:100%;overflow:hidden}
body{margin:0;background:#141418;color:#e6e6ea;font:13px/1.45 system-ui,sans-serif;height:100vh;height:100dvh;display:flex;flex-direction:column}
header{flex:0 0 auto;display:flex;flex-wrap:wrap;align-items:center;gap:6px 10px;padding:6px 12px;background:#1c1c22;border-bottom:1px solid #2c2c34}
header h1{font-size:14px;margin:0 6px 0 0;white-space:nowrap}
button,select{background:#2a2a33;color:#e6e6ea;border:1px solid #3a3a46;border-radius:6px;padding:4px 10px;font-size:13px;cursor:pointer}
button:hover{background:#353542}
button.on{background:#4b6bdf;border-color:#4b6bdf;color:#fff}
button:disabled{opacity:.4;cursor:default}
.seg{display:inline-flex;align-items:center;gap:0}
.seg>span{color:#9a9aa6;margin-right:5px}
.seg button{border-radius:0;margin-left:-1px;padding:4px 8px}
.seg button:first-of-type{border-radius:6px 0 0 6px}.seg button:last-of-type{border-radius:0 6px 6px 0}
.gap{flex:1}
#strips{flex:0 0 auto;display:flex;flex-direction:column;background:#18181d;border-bottom:1px solid #2c2c34}
.strip{display:flex;align-items:center;gap:10px;padding:4px 12px}
.strip+.strip{border-top:1px solid #24242c}
.strip .rn{font-weight:700;color:#9ab4ff;white-space:nowrap}
.strip .rl{display:inline-block;min-width:18px;text-align:center;border-radius:4px;background:#4b6bdf;color:#fff;font-weight:700;margin-right:6px;padding:0 4px}
.strip .rl.b{background:#bf6b2f}
.strip .info{color:#9a9aa6;white-space:nowrap}
.strip input{flex:1;min-width:120px;background:#101014;color:#e6e6ea;border:1px solid #3a3a46;border-radius:6px;padding:3px 8px;font:13px system-ui}
#main{flex:1 1 0;min-height:0;display:flex}
#matrix{flex:1 1 0;min-width:0;overflow:auto;position:relative}
#grid{display:grid;align-items:stretch}
#grid>div{border-bottom:1px solid #22222a}
.ch{position:sticky;top:0;z-index:3;background:#1c1c22;color:#9ab4ff;font-weight:700;text-align:center;padding:4px 2px;border-bottom:1px solid #3a3a46 !important;white-space:nowrap;overflow:hidden}
.ch .rb{color:#ffd34d}
.ch.corner{left:0;z-index:4;text-align:left;padding-left:10px;color:#9a9aa6;font-weight:400}
.sep{background:#0b0b0e}
.rh{position:sticky;left:0;z-index:2;background:#1a1a20;padding:6px 8px 6px 10px;border-right:1px solid #2c2c34;cursor:default;overflow:hidden}
.rh .pn{font-weight:700;word-break:break-all}
.rh .chips{margin:3px 0}
.chip{display:inline-block;font-size:11px;border-radius:9px;padding:0 7px;margin:0 3px 2px 0;background:#2a2a33;color:#cfcfd6}
.chip.k-anchor{background:#3b2f4f}.chip.v-phrase{background:#22384a}.chip.v-slug{background:#3d3420}.chip.v-phraseonly{background:#233d2f}.chip.v-none{background:#3d2424}
.rh .bests{font-size:12px;color:#ffd34d}
.rh.cur{background:#232336}
.g0 .rh{background:#1a1a20}.g1 .rh{background:#1e1e26}
.sl{position:sticky;z-index:2;background:#16161b;color:#9a9aa6;font-size:11px;padding:4px 6px;display:flex;align-items:center;border-right:1px solid #2c2c34;white-space:nowrap}
.grpTop{border-top:2px solid #3a3a46 !important}
.cell{position:relative;padding:2px;cursor:zoom-in;min-width:0}
.cell img{display:block;width:100%;aspect-ratio:1/1;object-fit:contain;background:#0e0e11;border:2px solid transparent;border-radius:3px}
.cell.best img{border-color:#ffd34d}
.cell.runbest{background:#2a2714}
.cell.ob img{outline:3px solid #e05050;outline-offset:-3px}
.missing{color:#55555f;display:flex;align-items:center;justify-content:center;font-size:12px}
.badges{position:absolute;left:5px;bottom:5px;display:flex;gap:3px;pointer-events:none}
.badges b{font-size:10px;padding:0 4px;border-radius:3px;color:#fff}
.badges .bb{background:#a88a10}.badges .bo{background:#c03838}.badges .bn{background:#555566}
.tools{position:absolute;right:5px;top:5px;display:none;gap:2px}
.cell:hover .tools{display:flex}
.tools button{padding:0 5px;font-size:11px;line-height:17px;border-radius:3px;background:#000b;border-color:#555}
.tools button.on{background:#4b6bdf}
#split{flex:0 0 8px;cursor:col-resize;background:#1a1a20;display:flex;align-items:center;justify-content:center;touch-action:none;user-select:none}
#split::before{content:"";display:block;height:100%;width:3px;background:#3a3a46}
#split:hover::before,#split.drag::before{background:#6d8cff}
body.dragging{cursor:col-resize;user-select:none}
body.dragging img{pointer-events:none}
#side{flex:0 0 320px;min-width:0;overflow:auto;padding:10px 12px;background:#17171c}
body.noside #side,body.noside #split{display:none}
#side h2{font-size:14px;margin:0 0 4px;word-break:break-all}
.cap{margin:6px 0 12px}
.cap .rnm{color:#9ab4ff;font-weight:700;margin:8px 0 2px}
.cap dt{color:#9ab4ff;font-size:11px;text-transform:uppercase;letter-spacing:.04em;margin-top:6px}
.cap dd{margin:0;white-space:pre-wrap}
.sw{display:inline-block;width:20px;height:20px;border-radius:4px;border:1px solid #0008;margin:0 3px 3px 0;vertical-align:middle}
.muted{color:#9a9aa6}
#lb{position:fixed;inset:0;background:#0b0b0e;display:none;flex-direction:column;z-index:10}
#lb.show{display:flex}
#lbhead{flex:0 0 auto;display:flex;align-items:center;gap:10px;padding:6px 12px;background:#1c1c22;border-bottom:1px solid #2c2c34}
#lbhead h2{margin:0;font-size:15px}
#lbhead .tag{color:#ffd34d;font-weight:700}
#lbimgs{flex:1 1 0;min-height:0;display:flex;gap:10px;padding:8px;justify-content:center}
.lbi{flex:1 1 0;min-width:0;max-width:calc(100vh - 150px);display:flex;flex-direction:column;align-items:center}
.lbi .lab{color:#9a9aa6;font-size:12px;margin-bottom:3px;white-space:nowrap}
.lbi .imw{flex:1 1 0;min-height:0;width:100%;display:flex;align-items:flex-start;justify-content:center}
.lbi img{max-width:100%;max-height:100%;object-fit:contain;border:3px solid transparent;border-radius:4px}
.lbi.best img{border-color:#ffd34d}
.lbi .rbtns{display:flex;gap:4px;margin-top:4px}
#lbcap{flex:0 0 auto;max-height:22vh;overflow:auto;padding:6px 14px;background:#17171c;border-top:1px solid #2c2c34;font-size:12px}
#lbcap .cap{display:flex;flex-wrap:wrap;gap:2px 18px;margin:0}
#lbcap dl{margin:0}
#overlay{position:fixed;inset:0;background:#000b;display:none;align-items:center;justify-content:center;z-index:11}
#overlay.show{display:flex}
#panel{background:#1b1b21;border:1px solid #3a3a46;border-radius:10px;padding:16px 20px;max-width:min(1300px,95vw);max-height:90vh;overflow:auto}
#panel h2{margin:0 0 8px;font-size:17px}
#panel h3{margin:14px 0 6px;font-size:14px;color:#9ab4ff}
table.res{border-collapse:collapse;font-size:12px}
table.res th,table.res td{border:1px solid #33333d;padding:4px 9px;text-align:right}
table.res th{background:#23232b;color:#9ab4ff}
table.res td:first-child,table.res th:first-child{text-align:left}
.heat{background:rgba(255,211,77,var(--a))}
.heatr{background:rgba(224,80,80,var(--a))}
.rowbtns{display:flex;gap:8px;flex-wrap:wrap;margin-top:14px}
#io{width:100%;height:110px;margin-top:10px;background:#101014;color:#cfcfd6;border:1px solid #3a3a46;border-radius:6px;font:12px monospace}
.msg{color:#4bbf7b;margin-left:8px}
ul.ev{margin:4px 0;padding-left:18px;color:#9a9aa6;font-size:12px}
</style></head><body>
<header id="hdr"></header>
<div id="strips"></div>
<div id="main"><div id="matrix"><div id="grid"></div></div><div id="split" title="Drag to resize; double-click to reset"></div><div id="side"></div></div>
<div id="lb"><div id="lbhead"></div><div id="lbimgs"></div><div id="lbcap"></div></div>
<div id="overlay"><div id="panel"></div></div>
<script>
"use strict";
const DATA = __DATA__;
const KEY = "loraGridRatings:" + DATA.id, VKEY = "loraGridView:" + DATA.id;
const RUNS = DATA.runs.map(r => r.name), RUN = Object.create(null);
for (const r of DATA.runs) RUN[r.name] = r;
const TAGS = Object.create(null);
for (const r of DATA.runs) TAGS[r.name] = new Set(r.tags);
const PROMPTS = new Set(DATA.prompts.map(p => p.name)), PMETA = Object.create(null);
for (const p of DATA.prompts) PMETA[p.name] = p;
const FLAGS = ["overbaked", "no_style"];
const PRESET_NAMES = { V4_DEFAULT_20: "normal", CFG1_20: "CFG1" };
const pname = p => PRESET_NAMES[p] || p;
const tlabel = t => DATA.tagLabels[t] || t;
const dict = () => Object.create(null);
const has = (o, k) => Object.prototype.hasOwnProperty.call(o, k);

// ---- DOM builder: text is always set as text, never parsed as HTML
function el(tag, props, ...kids) {
  const e = document.createElement(tag);
  if (props) for (const k of Object.keys(props)) {
    const v = props[k];
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") e.className = v;
    else if (k === "text") e.textContent = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "data") for (const d of Object.keys(v)) e.dataset[d] = v[d];
    else if (k === "style") e.style.cssText = v;
    else if (k in e && typeof e[k] !== "function" && k !== "list") e[k] = v;
    else e.setAttribute(k, v);
  }
  for (const c of kids.flat(Infinity)) if (c !== null && c !== undefined && c !== false) e.append(c instanceof Node ? c : String(c));
  return e;
}
const $ = id => document.getElementById(id);

// ---- ratings state. Stored and imported data are untrusted: only known runs, prompts, checkpoints and
// flags survive; every container is prototype-free so keys like __proto__ are inert.
function blank() { return { best: dict(), runBest: dict(), flags: dict(), notes: dict() }; }
const okRun = r => typeof r === "string" && has(TAGS, r);
const okTag = (r, t) => okRun(r) && typeof t === "string" && TAGS[r].has(t);
const okPrompt = p => typeof p === "string" && PROMPTS.has(p);
function sanitize(o) {
  const R = blank();
  if (!o || typeof o !== "object") return R;
  const bp = o.best_checkpoint_per_prompt;
  if (Array.isArray(bp)) for (const e of bp) if (Array.isArray(e) && okTag(e[0], e[2]) && okPrompt(e[1])) (R.best[e[0]] = R.best[e[0]] || dict())[e[1]] = e[2];
  const br = o.best_checkpoint_per_run;
  if (br && typeof br === "object" && !Array.isArray(br)) for (const r of Object.keys(br)) if (okTag(r, br[r])) R.runBest[r] = br[r];
  if (Array.isArray(o.flags)) for (const e of o.flags) if (Array.isArray(e) && okTag(e[0], e[2]) && okPrompt(e[1]) && FLAGS.includes(e[3])) setFlag(R, e[0], e[1], e[2], e[3], true);
  const n = o.notes;
  if (n && typeof n === "object" && !Array.isArray(n)) for (const r of Object.keys(n)) if (okRun(r) && typeof n[r] === "string" && n[r]) R.notes[r] = n[r].slice(0, 5000);
  return R;
}
function setFlag(R, run, prompt, tag, f, on) {
  const a = (R.flags[run] = R.flags[run] || dict()), b = (a[prompt] = a[prompt] || dict()), c = (b[tag] = b[tag] || dict());
  if (on) c[f] = true; else delete c[f];
}
const flag = (run, prompt, tag, f) => !!(((R.flags[run] || {})[prompt] || {})[tag] || {})[f];
const best = (run, prompt) => (R.best[run] || {})[prompt] || "";
function stored() {
  const bp = [], fl = [];
  for (const r of RUNS) for (const p of DATA.prompts) {
    const b = best(r, p.name); if (b) bp.push([r, p.name, b]);
    for (const t of RUN[r].tags) for (const f of FLAGS) if (flag(r, p.name, t, f)) fl.push([r, p.name, t, f]);
  }
  const br = {}, notes = {};
  for (const r of RUNS) { if (R.runBest[r]) br[r] = R.runBest[r]; if (R.notes[r]) notes[r] = R.notes[r]; }
  return { best_checkpoint_per_prompt: bp, best_checkpoint_per_run: br, flags: fl, notes };
}
function tally(r) {
  const t = {};
  for (const tag of RUN[r].tags) t[tag] = { best_votes: 0, overbaked: 0, no_style: 0 };
  for (const p of DATA.prompts) {
    const b = best(r, p.name); if (b && t[b]) t[b].best_votes++;
    for (const tag of RUN[r].tags) for (const f of FLAGS) if (flag(r, p.name, tag, f)) t[tag][f]++;
  }
  return t;
}
function exportObj() {
  const summary = {}, checkpoints = {};
  for (const r of RUNS) { summary[r] = tally(r); checkpoints[r] = RUN[r].tags; }
  return { kind: "lora-grid-ratings/v1", page: DATA.id, title: document.title, saved: new Date().toISOString(),
    runs: RUNS, checkpoints, prompts: DATA.prompts.map(p => p.name), ...stored(), summary };
}
let R = blank();
try { R = sanitize(JSON.parse(localStorage.getItem(KEY) || "{}")); } catch (e) {}
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(stored())); } catch (e) {} };

// ---- view state (not ratings): sanitised the same way
const V = { a: RUNS[RUNS.length - 1], b: "", layout: "stack", preset: DATA.presets[0] || "", seed: String(DATA.seeds[0] ?? ""),
  kinds: [...DATA.kinds], variants: [...DATA.variants], size: "fit", side: true };
try {
  const s = JSON.parse(localStorage.getItem(VKEY) || "{}");
  if (s && typeof s === "object") {
    if (okRun(s.a)) V.a = s.a;
    if (s.b === "" || okRun(s.b)) V.b = s.b;
    if (["stack", "side"].includes(s.layout)) V.layout = s.layout;
    if (s.preset === "both" || DATA.presets.includes(s.preset)) V.preset = s.preset;
    if (s.seed === "both" || DATA.seeds.map(String).includes(s.seed)) V.seed = s.seed;
    if (Array.isArray(s.kinds)) V.kinds = DATA.kinds.filter(k => s.kinds.includes(k));
    if (Array.isArray(s.variants)) V.variants = DATA.variants.filter(k => s.variants.includes(k));
    if (["fit", "160", "240", "320"].includes(s.size)) V.size = s.size;
    if (typeof s.side === "boolean") V.side = s.side;
  }
} catch (e) {}
if (V.b === V.a) V.b = "";
const saveView = () => { try { localStorage.setItem(VKEY, JSON.stringify(V)); } catch (e) {} };

const shownRuns = () => V.b ? [V.a, V.b] : [V.a];
const presets = () => V.preset === "both" ? DATA.presets : [V.preset];
const seeds = () => V.seed === "both" ? DATA.seeds.map(String) : [V.seed];
const visiblePrompts = () => DATA.prompts.filter(p => V.kinds.includes(p.kind) && V.variants.includes(p.variant));
const tagsFor = runs => DATA.tagOrder.filter(t => runs.some(r => TAGS[r].has(t)));
const letter = r => r === V.a ? "A" : "B";
const stem = (p, s, pr) => `${p}__s${s}__${pr}`;
const hasImg = (r, t, st) => !!(RUN[r].images[t] || []).includes(st);
const src = (r, t, st) => DATA.base + [r, t, st + ".jpg"].map(encodeURIComponent).join("/");

// ---- header
function seg(label, opts, cur, set, title) {
  return el("span", { class: "seg", title }, el("span", { text: label }),
    opts.map(([v, l]) => el("button", { class: v === cur ? "on" : "", text: l, data: { v }, onclick: () => set(v) })));
}
function multi(label, all, cur, set) {
  return el("span", { class: "seg" }, el("span", { text: label }),
    all.map(v => el("button", { class: cur.includes(v) ? "on" : "", text: v, data: { v }, onclick: () => {
      set(cur.includes(v) ? cur.filter(x => x !== v) : all.filter(x => x === v || cur.includes(x)));
    } })));
}
function header() {
  const H = $("hdr"); H.replaceChildren();
  const runOpts = (cur, none) => [none ? el("option", { value: "", text: "— none —" }) : null,
    ...RUNS.map(r => el("option", { value: r, text: r, selected: r === cur }))];
  const sa = el("select", { id: "runA", title: "Run A" }, runOpts(V.a)); sa.value = V.a;
  sa.onchange = () => { V.a = sa.value; if (V.b === V.a) V.b = ""; update(); };
  const sb = el("select", { id: "runB", title: "Run B (compare)" }, runOpts(V.b, true)); sb.value = V.b;
  sb.onchange = () => { V.b = sb.value === V.a ? "" : sb.value; update(); };
  H.append(el("h1", { text: document.title }), el("span", { class: "muted", text: "A" }), sa, el("span", { class: "muted", text: "vs B" }), sb,
    seg("", [["stack", "Stacked"], ["side", "Side by side"]], V.layout, v => { V.layout = v; update(); }, "Compare layout"),
    seg("Preset", [...DATA.presets.map(p => [p, pname(p)]), ["both", "Both"]], V.preset, v => { V.preset = v; update(); },
      "normal = full CFG; CFG1 = guidance 1, conditional pass only (the overfit indicator). P cycles"),
    seg("Seed", [...DATA.seeds.map(s => [String(s), String(s)]), ["both", "Both"]], V.seed, v => { V.seed = v; update(); }, "S cycles"),
    multi("Kind", DATA.kinds, V.kinds, v => { V.kinds = v; update(); }),
    multi("Variant", DATA.variants, V.variants, v => { V.variants = v; update(); }),
    seg("Size", [["fit", "Fit"], ["160", "S"], ["240", "M"], ["320", "L"]], V.size, v => { V.size = v; update(); }, "Thumbnail size"),
    el("span", { class: "gap" }),
    el("button", { id: "sidebtn", class: V.side ? "on" : "", text: "Caption", title: "Caption panel (C)", onclick: () => { V.side = !V.side; update(); } }),
    el("button", { id: "resbtn", text: "Results", title: "Results, export, import (R)", onclick: showResults }));
  for (const b of H.querySelectorAll(".seg button")) if (["stack", "side"].includes(b.dataset.v)) b.disabled = !V.b;
}

// ---- run strips: summary, best checkpoint for the run, notes
function strips() {
  const S = $("strips"); S.replaceChildren();
  for (const r of shownRuns()) {
    const s = RUN[r].summary || {};
    const bits = [];
    if (s.step != null) bits.push(`step ${s.step}/${s.total_steps}`);
    if (s.final_loss != null) bits.push(`final loss ${s.final_loss}`); else if (s.loss != null) bits.push(`loss ${s.loss}`);
    bits.push(s.done ? "done" : "running");
    bits.push(`${RUN[r].tags.length} checkpoint grid(s)`);
    const sel = el("select", { class: "runbest", title: "Best checkpoint for this run overall", data: { run: r } },
      el("option", { value: "", text: "—" }), RUN[r].tags.map(t => el("option", { value: t, text: tlabel(t) })));
    sel.value = R.runBest[r] || "";
    sel.onchange = () => { if (sel.value) R.runBest[r] = sel.value; else delete R.runBest[r]; save(); marks(); };
    const note = el("input", { class: "note", placeholder: `notes for ${r} (saved)`, value: R.notes[r] || "", data: { run: r } });
    note.oninput = () => { const t = note.value; if (t) R.notes[r] = t.slice(0, 5000); else delete R.notes[r]; save(); };
    S.append(el("div", { class: "strip" },
      el("span", { class: "rn", title: (s.events || []).join("\n") }, el("span", { class: "rl" + (r === V.b ? " b" : ""), text: letter(r) }), r),
      el("span", { class: "info", text: bits.join(" · ") }),
      el("span", { class: "muted", text: "best overall" }), sel, note));
  }
}

// ---- matrix
let COLS = [], ROWS = [], hoverPrompt = "";
function layout() {
  const runs = shownRuns(), side = V.b && V.layout === "side";
  COLS = side ? [...tagsFor([V.a]).map(t => ({ run: V.a, tag: t })), { sep: true }, ...tagsFor([V.b]).map(t => ({ run: V.b, tag: t }))]
              : tagsFor(runs).map(t => ({ run: null, tag: t }));
  const subs = [];
  for (const r of side ? [null] : runs) for (const pr of presets()) for (const s of seeds()) subs.push({ run: r, preset: pr, seed: s });
  ROWS = visiblePrompts().map(p => ({ p, subs }));
}
function matrix() {
  layout();
  const G = $("grid"); G.replaceChildren();
  const subN = ROWS.length ? ROWS[0].subs.length : 1, lab = subN > 1;
  const cw = V.size === "fit" ? "minmax(60px,200px)" : V.size + "px";  // fit: share the width, at most 200px
  G.style.gridTemplateColumns = `190px ${lab ? "86px " : ""}` + COLS.map(c => c.sep ? "8px" : cw).join(" ");
  // column header
  G.append(el("div", { class: "ch corner", style: lab ? "grid-column:span 2" : "", text: `${ROWS.length} prompts` }));
  for (const c of COLS) {
    if (c.sep) { G.append(el("div", { class: "ch sep" })); continue; }
    const head = el("div", { class: "ch", data: { tag: c.tag, run: c.run || "" } },
      (c.run ? letter(c.run) + " " : "") + tlabel(c.tag), el("span", { class: "rb" }));
    G.append(head);
  }
  let g = 0, prev = null, line = 2;
  for (const row of ROWS) {
    if (prev !== null && row.p.subject !== prev) g ^= 1;
    const top = prev !== null && row.p.subject !== prev ? " grpTop" : "";
    prev = row.p.subject;
    const n = row.subs.length;
    const rh = el("div", { class: `rh g${g}${top}`, style: `grid-row:${line} / span ${n}`, data: { prompt: row.p.name },
      title: captionText(V.a, row.p.name), onmouseenter: () => showCaption(row.p.name), onclick: () => showCaption(row.p.name, true) },
      el("div", { class: "pn", text: row.p.name }),
      el("div", { class: "chips" }, el("span", { class: "chip k-" + row.p.kind, text: row.p.kind }), el("span", { class: "chip v-" + row.p.variant, text: row.p.variant })),
      el("div", { class: "bests" }));
    rh.style.gridColumn = "1";
    G.append(rh);
    row.subs.forEach((sub, k) => {
      const cls = (k === 0 ? top : "");
      if (lab) G.append(el("div", { class: "sl" + cls, style: `grid-row:${line + k};grid-column:2;left:190px`,
        text: [sub.run ? letter(sub.run) : "", pname(sub.preset), "s" + sub.seed].filter(Boolean).join(" · ") }));
      COLS.forEach((c, ci) => {
        const col = (lab ? 3 : 2) + ci, pos = `grid-row:${line + k};grid-column:${col}`;
        if (c.sep) { G.append(el("div", { class: "sep" + cls, style: pos })); return; }
        const r = c.run || sub.run, st = stem(row.p.name, sub.seed, sub.preset);
        if (!TAGS[r].has(c.tag) || !hasImg(r, c.tag, st)) { G.append(el("div", { class: "cell missing" + cls, style: pos, text: "—" })); return; }
        const d = { run: r, prompt: row.p.name, tag: c.tag };
        G.append(el("div", { class: "cell" + cls, style: pos, data: d, onmouseenter: () => showCaption(row.p.name) },
          el("img", { loading: "lazy", src: src(r, c.tag, st), alt: `${r} ${tlabel(c.tag)} ${st}`, title: `${letter(r)} ${r} · ${tlabel(c.tag)} · ${pname(sub.preset)} · seed ${sub.seed}` }),
          el("span", { class: "badges" }),
          el("span", { class: "tools" },
            el("button", { text: "★", title: "Best checkpoint for this prompt (B)", data: { act: "best" } }),
            el("button", { text: "OB", title: "Overbaked (O)", data: { act: "overbaked" } }),
            el("button", { text: "NS", title: "No style (N)", data: { act: "no_style" } }))));
      });
    });
    line += n;
  }
  marks();
}
// decorations only: cheap, no image reloads
function marks() {
  for (const c of document.querySelectorAll("#grid .cell[data-run]")) {
    const { run, prompt, tag } = c.dataset, b = best(run, prompt) === tag, o = flag(run, prompt, tag, "overbaked"), n = flag(run, prompt, tag, "no_style");
    c.classList.toggle("best", b); c.classList.toggle("ob", o); c.classList.toggle("ns", n);
    c.classList.toggle("runbest", R.runBest[run] === tag);
    c.querySelector(".badges").replaceChildren(...[b && el("b", { class: "bb", text: "★" }), o && el("b", { class: "bo", text: "OB" }), n && el("b", { class: "bn", text: "NS" })].filter(Boolean));
    for (const btn of c.querySelectorAll(".tools button")) btn.classList.toggle("on", btn.dataset.act === "best" ? b : flag(run, prompt, tag, btn.dataset.act));
  }
  for (const h of document.querySelectorAll("#grid .ch[data-tag]")) {
    const runs = h.dataset.run ? [h.dataset.run] : shownRuns();
    h.querySelector(".rb").textContent = runs.filter(r => R.runBest[r] === h.dataset.tag).map(r => (runs.length > 1 ? " ★" + letter(r) : " ★")).join("");
  }
  for (const h of document.querySelectorAll("#grid .rh")) {
    const p = h.dataset.prompt;
    h.querySelector(".bests").textContent = shownRuns().map(r => best(r, p) ? `${V.b ? letter(r) + " " : ""}★ ${tlabel(best(r, p))}` : "").filter(Boolean).join("  ");
  }
  for (const s of document.querySelectorAll("#strips select.runbest")) s.value = R.runBest[s.dataset.run] || "";
  if ($("lb").classList.contains("show")) lightbox();
}
function act(run, prompt, tag, what) {
  if (what === "best") { R.best[run] = R.best[run] || dict(); if (R.best[run][prompt] === tag) delete R.best[run][prompt]; else R.best[run][prompt] = tag; }
  else if (FLAGS.includes(what)) setFlag(R, run, prompt, tag, what, !flag(run, prompt, tag, what));
  save(); marks();
}
$("grid").addEventListener("click", e => {
  const c = e.target.closest(".cell[data-run]"); if (!c) return;
  const b = e.target.closest("button[data-act]");
  if (b) { e.stopPropagation(); act(c.dataset.run, c.dataset.prompt, c.dataset.tag, b.dataset.act); return; }
  openLb(c.dataset.prompt, c.dataset.tag);
});

// ---- captions (built as DOM text)
function capOf(run, prompt) { const p = RUN[run] && RUN[run].prompts[prompt]; return p ? p.caption : null; }
function captionText(run, prompt) {
  const c = capOf(run, prompt); if (!c || typeof c !== "object") return prompt;
  const sd = c.style_description || {}, cd = c.compositional_deconstruction || {};
  return [c.high_level_description, sd.art_style && "art style: " + sd.art_style, sd.aesthetics && "aesthetics: " + sd.aesthetics].filter(Boolean).join("\n");
}
function capDom(c) {
  if (!c || typeof c !== "object") return el("div", { class: "muted", text: "no caption" });
  const sd = (c.style_description && typeof c.style_description === "object") ? c.style_description : {};
  const cd = (c.compositional_deconstruction && typeof c.compositional_deconstruction === "object") ? c.compositional_deconstruction : {};
  const row = (k, v) => (v === undefined || v === null || v === "") ? null : el("dl", {}, el("dt", { text: k }), el("dd", {}, v));
  const pal = Array.isArray(sd.color_palette) ? sd.color_palette.filter(x => typeof x === "string" && /^#[0-9a-fA-F]{3,8}$/.test(x)) : [];
  const els = Array.isArray(cd.elements) ? cd.elements : [];
  return el("div", { class: "cap" },
    row("High-level description", typeof c.high_level_description === "string" ? c.high_level_description : null),
    row("Art style", sd.art_style ?? (sd.photo !== undefined ? "photo: " + sd.photo : null)),
    row("Aesthetics", sd.aesthetics), row("Medium", sd.medium), row("Lighting", sd.lighting),
    pal.length ? row("Palette", pal.map(h => el("span", { class: "sw", title: h, style: "background:" + h }))) : null,
    row("Background", cd.background),
    els.length ? row("Elements", els.map((e, k) => el("div", { text: `${k + 1}. ${e && typeof e === "object" ? (e.type === "text" ? `[text: ${e.text}] ` : "") + (e.desc ?? "") : ""}` }))) : null);
}
let pinned = "";
function showCaption(prompt, pin) {
  if (pin) pinned = pinned === prompt ? "" : prompt;
  const p = pinned || prompt; if (!p) return;
  if (p === hoverPrompt && !pin) return;
  hoverPrompt = p;
  for (const h of document.querySelectorAll("#grid .rh")) h.classList.toggle("cur", h.dataset.prompt === p);
  const S = $("side"), m = PMETA[p];
  const runs = shownRuns(), caps = runs.map(r => capOf(r, p));
  const same = runs.length > 1 && JSON.stringify(caps[0]) === JSON.stringify(caps[1]);
  S.replaceChildren(el("div", {}, el("h2", { text: p }),
    el("div", { class: "chips" }, el("span", { class: "chip k-" + m.kind, text: m.kind }), el("span", { class: "chip v-" + m.variant, text: m.variant }),
      el("span", { class: "muted", text: pinned ? " pinned (click the prompt again to unpin)" : " click a prompt name to pin" })),
    runs.map((r, k) => (k === 1 && same) ? el("div", { class: "muted", text: "B: same caption" }) :
      [runs.length > 1 ? el("div", { class: "rnm", text: `${letter(r)}: ${r}` }) : null, capDom(caps[k])])));
}

// ---- lightbox: one prompt x checkpoint, every shown run x preset x seed
let LB = { prompt: "", tag: "" };
function lbTags() { return tagsFor(shownRuns()); }
function openLb(prompt, tag) { LB = { prompt, tag }; $("lb").classList.add("show"); lightbox(); }
function closeLb() { $("lb").classList.remove("show"); }
function lightbox() {
  const { prompt, tag } = LB, tags = lbTags(), ti = tags.indexOf(tag), ps = visiblePrompts(), pi = ps.findIndex(p => p.name === prompt);
  $("lbhead").replaceChildren(
    el("button", { id: "lbprev", text: "◀", title: "Previous checkpoint (←)", onclick: () => lbMove(-1, 0) }),
    el("span", { class: "tag", id: "lbtag", text: tlabel(tag) }),
    el("button", { id: "lbnext", text: "▶", title: "Next checkpoint (→)", onclick: () => lbMove(1, 0) }),
    el("h2", { id: "lbprompt", text: prompt }),
    el("span", { class: "muted", text: `checkpoint ${ti + 1}/${tags.length} · prompt ${pi + 1}/${ps.length} · ←/→ checkpoint · ↑/↓ prompt · B best · O overbaked · N no style${V.b ? " (Shift = run B)" : ""} · Esc` }),
    el("span", { class: "gap" }), el("button", { text: "Close", onclick: closeLb }));
  const box = $("lbimgs"); box.replaceChildren();
  for (const r of shownRuns()) for (const pr of presets()) for (const s of seeds()) {
    const st = stem(prompt, s, pr), ok = TAGS[r].has(tag) && hasImg(r, tag, st);
    const b = best(r, prompt) === tag;
    box.append(el("div", { class: "lbi" + (b ? " best" : ""), data: { run: r } },
      el("div", { class: "lab", text: `${V.b ? letter(r) + " " + r + " · " : ""}${pname(pr)} · seed ${s}` }),
      el("div", { class: "imw" }, ok ? el("img", { src: src(r, tag, st), alt: st }) : el("div", { class: "missing", text: "not rendered" })),
      el("div", { class: "rbtns" },
        el("button", { class: b ? "on" : "", text: "★ best", onclick: () => act(r, prompt, tag, "best") }),
        el("button", { class: flag(r, prompt, tag, "overbaked") ? "on" : "", text: "Overbaked", onclick: () => act(r, prompt, tag, "overbaked") }),
        el("button", { class: flag(r, prompt, tag, "no_style") ? "on" : "", text: "No style", onclick: () => act(r, prompt, tag, "no_style") }))));
  }
  const runs = shownRuns();
  $("lbcap").replaceChildren(...runs.map(r => el("div", {}, runs.length > 1 ? el("b", { text: letter(r) + ": " }) : null, captionText(r, prompt))));
}
function lbMove(dt, dp) {
  const tags = lbTags(), ps = visiblePrompts();
  if (dt) { const i = tags.indexOf(LB.tag); LB.tag = tags[Math.max(0, Math.min(tags.length - 1, i + dt))]; }
  if (dp && ps.length) { const i = ps.findIndex(p => p.name === LB.prompt); LB.prompt = ps[(i + dp + ps.length) % ps.length].name; }
  lightbox();
}

// ---- results, export, import
function showResults() {
  const P = $("panel"); P.replaceChildren();
  P.append(el("h2", { text: "Results" }), el("div", { class: "muted", text:
    "Per checkpoint: how many prompts you starred as best, and how many cells you flagged overbaked or no style. ★ = best for the run overall." }));
  for (const r of RUNS) {
    const t = tally(r), tags = RUN[r].tags, np = DATA.prompts.length, s = RUN[r].summary || {};
    const starred = DATA.prompts.filter(p => best(r, p.name)).length;
    P.append(el("div", {}, el("h3", { text: `${r}${R.runBest[r] ? "  · best overall ★ " + tlabel(R.runBest[r]) : ""}` }),
      el("div", { class: "muted", text: `${starred}/${np} prompts starred${s.final_loss != null ? " · final loss " + s.final_loss : s.loss != null ? " · loss " + s.loss : ""}` }),
      el("table", { class: "res" },
        el("tr", {}, el("th", { text: "" }), tags.map(tag => el("th", { text: tlabel(tag) + (R.runBest[r] === tag ? " ★" : "") }))),
        [["best_votes", "best for prompt", "heat"], ["overbaked", "overbaked", "heatr"], ["no_style", "no style", "heatr"]].map(([k, l, h]) =>
          el("tr", {}, el("td", { text: l }), tags.map(tag => el("td", { class: h, style: `--a:${(t[tag][k] / Math.max(1, np) * 0.9).toFixed(2)}`, text: String(t[tag][k] || "") }))))),
      R.notes[r] ? el("div", {}, el("b", { text: "Notes: " }), R.notes[r]) : null,
      (s.events || []).length ? el("ul", { class: "ev" }, s.events.map(e => el("li", { text: e }))) : null));
  }
  const io = el("textarea", { id: "io", spellcheck: false, placeholder: "Paste an export here and press Load pasted" });
  const msg = el("span", { class: "msg", id: "iomsg" });
  const file = el("input", { type: "file", id: "file", accept: ".json,application/json", style: "display:none" });
  const load = text => {
    let o; try { o = JSON.parse(text); } catch (err) { msg.textContent = "Not JSON."; return; }
    if (!o || o.kind !== "lora-grid-ratings/v1") { msg.textContent = "Not a lora-grid-ratings/v1 export."; return; }
    R = sanitize(o); save(); update(); showResults(); $("iomsg").textContent = "Imported.";
  };
  file.onchange = async e => load(await e.target.files[0].text());
  P.append(el("div", { class: "rowbtns" },
    el("button", { id: "copy", text: "Copy ratings (JSON)", onclick: async ev => {
      const text = JSON.stringify(exportObj());
      try { await navigator.clipboard.writeText(text); ev.target.textContent = "Copied ✓"; }
      catch (err) { io.value = text; io.select(); try { document.execCommand("copy"); } catch (e2) {} ev.target.textContent = "Selected below — copy it"; }
    } }),
    el("button", { id: "dl", text: "Save ratings (.json)", onclick: () => {
      const a = el("a", { href: URL.createObjectURL(new Blob([JSON.stringify(exportObj(), null, 1)], { type: "application/json" })),
        download: `lora-grid-ratings-${new Date().toISOString().slice(0, 16).replace(/[:T]/g, "")}.json` });
      a.click();
    } }),
    el("button", { id: "imp", text: "Import file…", onclick: () => file.click() }),
    el("button", { id: "paste", text: "Load pasted", onclick: () => load(io.value) }),
    el("button", { id: "clr", text: "Clear all", onclick: () => { if (confirm("Clear every star, flag and note on this page?")) { R = blank(); save(); update(); showResults(); } } }),
    el("span", { class: "gap" }), msg, el("button", { id: "close", text: "Close (Esc)", onclick: hideResults })), io, file);
  $("overlay").classList.add("show");
}
const hideResults = () => $("overlay").classList.remove("show");
$("overlay").addEventListener("click", e => { if (e.target.id === "overlay") hideResults(); });

// ---- keys
function cycle(cur, opts) { return opts[(opts.indexOf(cur) + 1) % opts.length]; }
document.addEventListener("keydown", e => {
  if (["INPUT", "TEXTAREA", "SELECT"].includes(e.target.tagName)) { if (e.key === "Escape") e.target.blur(); return; }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (e.key === "Escape") { if ($("overlay").classList.contains("show")) hideResults(); else closeLb(); e.preventDefault(); return; }
  if ($("overlay").classList.contains("show")) return;
  if ($("lb").classList.contains("show")) {
    const run = e.shiftKey && V.b ? V.b : V.a;
    if (e.key === "ArrowRight") lbMove(1, 0);
    else if (e.key === "ArrowLeft") lbMove(-1, 0);
    else if (e.key === "ArrowDown") lbMove(0, 1);
    else if (e.key === "ArrowUp") lbMove(0, -1);
    else if (k === "b") act(run, LB.prompt, LB.tag, "best");
    else if (k === "o") act(run, LB.prompt, LB.tag, "overbaked");
    else if (k === "n") act(run, LB.prompt, LB.tag, "no_style");
    else return;
    e.preventDefault(); return;
  }
  if (k === "p") { V.preset = cycle(V.preset, [...DATA.presets, "both"]); update(); }
  else if (k === "s") { V.seed = cycle(V.seed, [...DATA.seeds.map(String), "both"]); update(); }
  else if (k === "c") { V.side = !V.side; update(); }
  else if (k === "r") showResults();
  else return;
  e.preventDefault();
});

// ---- draggable divider between matrix and caption panel; width remembered
const side = $("side"), split = $("split");
const setSide = px => { side.style.flexBasis = Math.max(200, Math.min(px, window.innerWidth - 500)) + "px"; };
const savedW = +localStorage.getItem("loraGridSidePx"); if (savedW) setSide(savedW);
split.addEventListener("pointerdown", e => {
  e.preventDefault(); split.setPointerCapture(e.pointerId);
  const x0 = e.clientX, w0 = side.getBoundingClientRect().width;
  split.classList.add("drag"); document.body.classList.add("dragging");
  const move = ev => setSide(w0 - (ev.clientX - x0));
  const up = () => {
    split.removeEventListener("pointermove", move); split.removeEventListener("pointerup", up);
    split.classList.remove("drag"); document.body.classList.remove("dragging");
    localStorage.setItem("loraGridSidePx", Math.round(side.getBoundingClientRect().width));
  };
  split.addEventListener("pointermove", move); split.addEventListener("pointerup", up);
});
split.addEventListener("dblclick", () => { side.style.flexBasis = ""; localStorage.removeItem("loraGridSidePx"); });

function update() {
  saveView();
  document.body.classList.toggle("noside", !V.side);
  header(); strips(); matrix();
  const first = visiblePrompts()[0];
  hoverPrompt = ""; showCaption(pinned && visiblePrompts().some(p => p.name === pinned) ? pinned : (first ? first.name : ""));
  if ($("lb").classList.contains("show")) lightbox();
}
update();
</script></body></html>
"""

if __name__ == "__main__":
    main()
