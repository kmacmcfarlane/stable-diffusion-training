#!/usr/bin/env python3
"""Build a self-contained HTML page comparing captioners side by side.

For each image: the image once per captioner with that captioner's bboxes drawn over it,
plus its caption fields, palette swatches, token count and verifier warnings (from the
check.json that `ideogram4_caption.py check` writes).

  compare_page.py --images IMAGES_DIR --out page.html NAME=RUN_DIR [NAME=RUN_DIR ...]

IMAGES_DIR holds <stem>.jpg previews; they are referenced relatively, so keep the page next
to (or above) that directory. Every bbox in the run directories is Ideogram order
[ymin,xmin,ymax,xmax] on 0-1000.
"""
from __future__ import annotations

import argparse
import html
import json
import os
from pathlib import Path

COLORS = ["#ff3b30", "#34c759", "#0a84ff", "#ffd60a", "#bf5af2", "#ff9f0a", "#64d2ff", "#ff375f", "#30d158", "#5e5ce6"]

CSS = """
body{font:13px/1.45 system-ui,sans-serif;background:#16161a;color:#e8e8ea;margin:0;padding:16px}
h1{font-size:18px} h2{font-size:15px;margin:28px 0 8px;border-top:1px solid #333;padding-top:16px}
.row{display:grid;grid-template-columns:repeat(var(--n),minmax(0,1fr));gap:12px;align-items:start}
.cell{background:#1f1f24;border-radius:6px;padding:8px}
.cell h3{margin:0 0 6px;font-size:13px}
.fig{position:relative;width:100%} .fig img{width:100%;display:block}
.box{position:absolute;border:2px solid;box-sizing:border-box}
.box span{position:absolute;top:0;left:0;font:bold 11px system-ui;padding:0 3px;color:#000}
.meta{color:#aaa;margin:6px 0} .warn{color:#ff6b6b}
.f{margin:4px 0} .f b{color:#9ad}
.sw{display:inline-block;width:14px;height:14px;border:1px solid #0006;vertical-align:middle;margin-right:1px}
ol{padding-left:18px;margin:4px 0} li{margin:3px 0}
details summary{cursor:pointer;color:#9ad}
.missing{color:#888;font-style:italic}
"""


def swatches(p):
    return "".join(f'<span class="sw" style="background:{html.escape(c)}" title="{html.escape(c)}"></span>' for c in p or [])


def cell(name, stem, img_src, run_dir: Path, checks, open_details=False):
    f = run_dir / f"{stem}.json"
    if not f.exists():
        return f'<div class="cell"><h3>{html.escape(name)}</h3><div class="missing">no caption (unparseable or missing)</div></div>'
    cap = json.loads(f.read_text(encoding="utf-8"))
    sd = cap.get("style_description", {})
    cd = cap.get("compositional_deconstruction", {})
    els = cd.get("elements", [])
    boxes = []
    for i, e in enumerate(els):
        b = e.get("bbox")
        if not b:
            continue
        y1, x1, y2, x2 = b
        c = COLORS[i % len(COLORS)]
        boxes.append(
            f'<div class="box" style="border-color:{c};left:{x1/10}%;top:{y1/10}%;width:{(x2-x1)/10}%;height:{(y2-y1)/10}%">'
            f'<span style="background:{c}">{i+1}</span></div>'
        )
    chk = checks.get(stem, {})
    warns = chk.get("warnings", [])
    meta = f'{chk.get("tokens","?")} tokens · {len(els)} elements · {sum("bbox" in e for e in els)} boxes'
    warn_html = f'<div class="warn">{len(warns)} verifier warnings: {html.escape("; ".join(warns[:3]))}</div>' if warns else ""
    items = "".join(
        f'<li><b style="color:{COLORS[i % len(COLORS)]}">{i+1}</b> {"[text: " + html.escape(e.get("text","")) + "] " if e.get("type")=="text" else ""}'
        f'{html.escape(e.get("desc",""))} {swatches(e.get("color_palette"))}</li>'
        for i, e in enumerate(els)
    )
    render_key = "art_style" if "art_style" in sd else "photo"
    return f"""<div class="cell"><h3>{html.escape(name)}</h3>
<div class="fig"><img src="{html.escape(img_src)}" loading="lazy">{''.join(boxes)}</div>
<div class="meta">{meta}</div>{warn_html}
<div class="f"><b>high_level_description</b> {html.escape(cap.get("high_level_description",""))}</div>
<div class="f"><b>medium</b> {html.escape(str(sd.get("medium","")))} · <b>aesthetics</b> {html.escape(sd.get("aesthetics",""))}</div>
<div class="f"><b>{render_key}</b> {html.escape(sd.get(render_key,""))}</div>
<div class="f"><b>lighting</b> {html.escape(sd.get("lighting",""))}</div>
<div class="f"><b>palette</b> {swatches(sd.get("color_palette"))}</div>
<details{" open" if open_details else ""}><summary>background + elements</summary>
<div class="f"><b>background</b> {html.escape(cd.get("background",""))}</div><ol>{items}</ol></details>
</div>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="Ideogram 4 caption comparison")
    ap.add_argument("--open", action="store_true", help="expand background + elements by default")
    ap.add_argument("runs", nargs="+", help="NAME=RUN_DIR")
    a = ap.parse_args()
    runs = [(n, Path(d)) for n, d in (r.split("=", 1) for r in a.runs)]
    out = Path(a.out)
    imgs = sorted(Path(a.images).glob("*.jpg"))
    checks = {}
    for n, d in runs:
        cj = d / "check.json"
        checks[n] = {r["stem"]: r for r in json.loads(cj.read_text())} if cj.exists() else {}
    summary = []
    for n, _ in runs:
        rows = list(checks[n].values())
        if rows:
            toks = sorted(r["tokens"] for r in rows)
            summary.append(
                f"<li><b>{html.escape(n)}</b>: {len(rows)}/{len(imgs)} captions, {sum(not r['warnings'] for r in rows)} pass verifier, "
                f"tokens median {toks[len(toks)//2]} (max {toks[-1]})</li>"
            )
    parts = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(a.title)}</title><style>{CSS}</style></head><body>",
             f"<h1>{html.escape(a.title)}</h1><ul>{''.join(summary)}</ul>",
             "<p>Boxes are drawn from each caption's bbox ([ymin,xmin,ymax,xmax] on 0–1000); numbers match the element list.</p>"]
    for img in imgs:
        src = os.path.relpath(img, out.parent)
        parts.append(f'<h2>{html.escape(img.stem)}</h2><div class="row" style="--n:{len(runs)}">')
        parts += [cell(n, img.stem, src, d, checks[n], a.open) for n, d in runs]
        parts.append("</div>")
    parts.append("</body></html>")
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {out} ({len(imgs)} images x {len(runs)} captioners)")


if __name__ == "__main__":
    main()
