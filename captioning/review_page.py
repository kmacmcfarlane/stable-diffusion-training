#!/usr/bin/env python3
"""Build a static review page for a caption prompt revision: old vs new caption per image,
the reviewer's notes, and prompt-vocabulary counts.

  review_page.py --images IMAGES_DIR --notes notes.json --terms TERMS.txt --out review.html \
      --old NAME=RUN_DIR --new NAME=RUN_DIR [--ref NAME=RUN_DIR ...] [--sizes sizes.json]

notes.json (plain text everywhere; the page escapes it):
  {"title": str,
   "headline": [str, ...],                      # the few things to look at first
   "sections": [{"heading": str, "items": [str, ...]}, ...],   # e.g. decision, plan recap
   "images": {stem: {"flag": "ok"|"look"|"problem", "note": str, "uncertain": str}}}

Listed terms (vocab_leak.py's term file) are highlighted in both captions. --ref runs appear only
in the vocabulary table. Images are referenced relatively from the page. Standard library only.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vocab_leak  # noqa: E402

ROWS = [
    ("hld", "High-level description"),
    ("aesthetics", "Aesthetics"),
    ("lighting", "Lighting"),
    ("medium", "Medium"),
    ("art_style", "Art style / photo"),
    ("background", "Background"),
    ("color_palette", "Colour palette"),
    ("elements", "Elements"),
]

CSS = """
*{box-sizing:border-box}
body{margin:0;background:#141418;color:#e6e6ea;font:14px/1.55 system-ui,sans-serif}
main{max-width:1500px;margin:0 auto;padding:18px 22px 60px}
h1{font-size:20px;margin:0 0 4px}
h2{font-size:16px;margin:26px 0 8px;color:#9ab4ff}
.box{background:#1c1c22;border:1px solid #2c2c34;border-radius:10px;padding:12px 18px;margin:10px 0}
.box.key{border-color:#b08a2a;background:#221f14}
.box ul{margin:4px 0;padding-left:20px} .box li{margin:4px 0}
nav{display:flex;flex-wrap:wrap;gap:6px;margin:10px 0}
nav a{display:inline-block;padding:3px 9px;border-radius:5px;background:#24242c;color:#cfd6ff;text-decoration:none;font-size:12px;border:1px solid #33333d}
nav a.look{border-color:#d0a030} nav a.problem{border-color:#e05050} nav a.ok{border-color:#3f9f63}
table{border-collapse:collapse}
table.voc td,table.voc th{border:1px solid #33333d;padding:3px 10px;text-align:right;font-size:13px}
table.voc th{background:#23232b;color:#9ab4ff} table.voc td:first-child,table.voc th:first-child{text-align:left}
table.voc td.down{color:#5fd38b} table.voc td.up{color:#ff8a7a}
.card{display:grid;grid-template-columns:minmax(280px,34%) 1fr;gap:16px;background:#1a1a20;border:1px solid #2c2c34;border-left:5px solid #444;border-radius:10px;padding:14px;margin:16px 0}
.card.ok{border-left-color:#3f9f63} .card.look{border-left-color:#d0a030} .card.problem{border-left-color:#e05050}
.card img{width:100%;max-height:70vh;object-fit:contain;border-radius:6px;background:#0e0e11;cursor:zoom-in}
.card h3{margin:0 0 6px;font-size:14px;word-break:break-all}
.note{background:#22222a;border-radius:6px;padding:8px 10px;margin:8px 0;white-space:pre-wrap}
.note b{color:#ffd34d}
.unc{color:#b9b9c4;font-size:13px;white-space:pre-wrap}
table.cap{width:100%;table-layout:fixed}
table.cap td,table.cap th{border:1px solid #2c2c36;padding:6px 8px;vertical-align:top;text-align:left}
table.cap th{background:#1d1d24;color:#9ab4ff;font-size:13px}
table.cap td.k{width:130px;color:#9ab4ff;font-weight:600;background:#17171c;font-size:13px}
table.cap td .wc{color:#8a8a96;font-size:11px;margin-left:6px}
mark{background:#5a3a10;color:#ffd9a0;border-radius:3px;padding:0 2px}
.sw{display:inline-block;width:20px;height:20px;border-radius:3px;border:1px solid #0008;margin:0 2px 2px 0;vertical-align:middle}
.muted{color:#8a8a96}
#zoom{position:fixed;inset:0;background:#000e;display:none;align-items:center;justify-content:center;z-index:5;cursor:zoom-out}
#zoom.show{display:flex} #zoom img{max-width:98vw;max-height:98vh}
"""

JS = """
const z=document.getElementById('zoom'),zi=z.querySelector('img');
document.querySelectorAll('.card img').forEach(im=>im.addEventListener('click',()=>{zi.src=im.src;z.classList.add('show')}));
z.addEventListener('click',()=>z.classList.remove('show'));
document.addEventListener('keydown',e=>{if(e.key==='Escape')z.classList.remove('show')});
"""


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def mark(text: str, terms) -> str:
    """Escape text and wrap listed-term matches in <mark>."""
    spans = []
    for _, rx in terms:
        spans += [(m.start(), m.end()) for m in rx.finditer(text)]
    spans.sort()
    out, pos = [], 0
    for s, e in spans:
        if s < pos:
            continue
        out.append(esc(text[pos:s]) + "<mark>" + esc(text[s:e]) + "</mark>")
        pos = e
    out.append(esc(text[pos:]))
    return "".join(out)


def value(c: dict | None, key: str):
    if c is None:
        return None
    sd = c.get("style_description", {})
    cd = c.get("compositional_deconstruction", {})
    if key == "hld":
        return c.get("high_level_description", "")
    if key == "art_style":
        return sd.get("art_style", sd.get("photo", ""))
    if key in ("aesthetics", "lighting", "medium", "color_palette"):
        return sd.get(key, "")
    if key == "background":
        return cd.get("background", "")
    if key == "elements":
        return cd.get("elements", [])
    return ""


def cell(v, key: str, terms) -> str:
    if v is None:
        return '<td class="muted">missing</td>'
    if key == "color_palette":
        sw = "".join(f'<span class="sw" style="background:{esc(h)}" title="{esc(h)}"></span>'
                     for h in v if isinstance(h, str) and re.fullmatch(r"#[0-9A-Fa-f]{6}", h))
        return f"<td>{sw}<span class='wc'>{len(v)}</span></td>"
    if key == "elements":
        if not v:
            return '<td class="muted">[] (none)</td>'
        items = "".join(f"<li>{mark(e.get('desc', ''), terms)}</li>" for e in v if isinstance(e, dict))
        return f"<td><span class='wc'>{len(v)} elements</span><ol>{items}</ol></td>"
    s = str(v)
    return f"<td>{mark(s, terms)}<span class='wc'>{len(s.split())} w</span></td>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--notes", required=True)
    ap.add_argument("--terms", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--old", required=True, help="NAME=RUN_DIR")
    ap.add_argument("--new", required=True, help="NAME=RUN_DIR")
    ap.add_argument("--ref", action="append", default=[], help="NAME=RUN_DIR, vocabulary table only")
    a = ap.parse_args()

    out = Path(a.out)
    notes = json.loads(Path(a.notes).read_text(encoding="utf-8"))
    terms = vocab_leak.load_terms(Path(a.terms))
    (on, od), (nn, nd) = (x.split("=", 1) for x in (a.old, a.new))
    old, new = vocab_leak.load_run(Path(od)), vocab_leak.load_run(Path(nd))
    runs = [(on, old), (nn, new)] + [(r.split("=", 1)[0], vocab_leak.load_run(Path(r.split("=", 1)[1]))) for r in a.ref]
    stats = {n: vocab_leak.analyse(c, terms, 0.4) for n, c in runs}
    imgnotes = notes.get("images", {})

    p = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{esc(notes.get('title', 'Caption review'))}</title>",
         f"<style>{CSS}</style></head><body><main>",
         f"<h1>{esc(notes.get('title', 'Caption review'))}</h1>",
         f"<div class='muted'>{esc(on)} vs {esc(nn)} on {len(new)} images. Highlighted words are prompt or genre vocabulary from the term list. Click an image to enlarge it.</div>"]
    if notes.get("headline"):
        p.append("<h2>Look at these first</h2><div class='box key'><ul>")
        p += [f"<li>{esc(h)}</li>" for h in notes["headline"]]
        p.append("</ul></div>")
    for sec in notes.get("sections", []):
        p.append(f"<h2>{esc(sec.get('heading', ''))}</h2><div class='box'><ul>")
        p += [f"<li>{esc(x)}</li>" for x in sec.get("items", [])]
        p.append("</ul></div>")

    # vocabulary table
    p.append("<h2>Prompt vocabulary in captions (captions containing the term, any field)</h2><div class='box'><table class='voc'><tr><th>term</th>")
    p += [f"<th>{esc(n)}</th>" for n, _ in runs]
    p.append("</tr>")
    for t, _ in terms:
        row = [stats[n]["terms"][t]["any"] for n, _ in runs]
        if not any(row):
            continue
        p.append(f"<tr><td>{esc(t)}</td>")
        for k, (n, _) in enumerate(runs):
            cls = ""
            if k == 1:
                cls = "down" if row[1] < row[0] else "up" if row[1] > row[0] else ""
            p.append(f"<td class='{cls}'>{row[k]}/{stats[n]['captions']}</td>")
        p.append("</tr>")
    for label, key in (("median words, high-level description", "hld_words_median"), ("median words, background", "background_words_median")):
        p.append(f"<tr><td>{label}</td>" + "".join(f"<td>{stats[n][key]}</td>" for n, _ in runs) + "</tr>")
    p.append("</table>")
    for n, _ in runs:
        sw = ", ".join(f"{w} {k}" for w, k in stats[n]["stock_words"]) or "none"
        p.append(f"<p><b>{esc(n)}</b> style words in ≥40% of captions: <span class='muted'>{esc(sw)}</span></p>")
    p.append("</div>")

    stems = sorted(new) or sorted(old)
    p.append("<h2>Images</h2><nav>")
    for k, s in enumerate(stems, 1):
        fl = imgnotes.get(s, {}).get("flag", "")
        p.append(f"<a class='{esc(fl)}' href='#i{k}'>{k}</a>")
    p.append("</nav>")
    for k, s in enumerate(stems, 1):
        n = imgnotes.get(s, {})
        img = Path(a.images) / f"{s}.jpg"
        p.append(f"<section class='card {esc(n.get('flag', ''))}' id='i{k}'><div>"
                 f"<img loading='lazy' src='{esc(os.path.relpath(img, out.parent))}' alt=''>"
                 f"<h3>{k}. {esc(s)}</h3>")
        if n.get("note"):
            p.append(f"<div class='note'><b>Claude's review:</b> {esc(n['note'])}</div>")
        if n.get("uncertain"):
            p.append(f"<div class='unc'>Captioner said it was unsure of: {esc(n['uncertain'])}</div>")
        p.append(f"</div><div><table class='cap'><tr><th style='width:130px'>Field</th><th>{esc(on)}</th><th>{esc(nn)}</th></tr>")
        for key, label in ROWS:
            p.append(f"<tr><td class='k'>{label}</td>{cell(value(old.get(s), key), key, terms)}{cell(value(new.get(s), key), key, terms)}</tr>")
        p.append("</table></div></section>")
    p.append(f"</main><div id='zoom'><img alt=''></div><script>{JS}</script></body></html>")
    out.write_text("".join(p), encoding="utf-8")
    print(f"wrote {out} ({len(stems)} images)")


if __name__ == "__main__":
    main()
