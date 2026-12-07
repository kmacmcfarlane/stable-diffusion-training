#!/usr/bin/env python3
"""Assemble per-recipe training captions from stored full Ideogram 4 JSON captions.

  assemble_training_captions.py --captions CAPTIONS_DIR --images IMAGES_DIR --out OUT_DIR \
      --recipe phrase --trigger TRIGGER --aesthetics "..." --art-style "..."

Captions are stored whole (one <stem>.json per image, from captioning/ideogram4_caption.py);
each training recipe derives its own caption from them, so changing recipe never means
recaptioning. OUT_DIR gets <stem>.txt (minified JSON, the musubi caption) and a symlink to
each image, ready to be a musubi `image_directory`.

Recipes:
  full    caption unchanged, trigger prepended to high_level_description ("<trigger>. ...")
  phrase  trigger prepended to high_level_description; `aesthetics` and `art_style` replaced by
          the fixed strings given (the same in every caption); lighting, medium, palette,
          background kept per image
  phrase+ as phrase, but art_style = "<fixed art style>; <per-image art_style>" (arm A)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

EXTS = (".jpg", ".jpeg", ".png", ".webp")


def assemble(cap: dict, recipe: str, trigger: str, aesthetics: str, art_style: str) -> dict:
    c = json.loads(json.dumps(cap))  # deep copy, key order kept
    hld = c["high_level_description"]
    if trigger:
        c["high_level_description"] = f"{trigger}. {hld}"
    sd = c["style_description"]
    if "art_style" not in sd:
        raise ValueError("caption has no art_style (photograph medium?)")
    if recipe in ("phrase", "phrase+"):
        sd["aesthetics"] = aesthetics
        sd["art_style"] = art_style if recipe == "phrase" else f"{art_style}; {sd['art_style']}"
    elif recipe != "full":
        raise ValueError(recipe)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--captions", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--recipe", choices=["full", "phrase", "phrase+"], required=True)
    ap.add_argument("--trigger", default="")
    ap.add_argument("--aesthetics", default="")
    ap.add_argument("--art-style", default="")
    a = ap.parse_args()
    if a.recipe != "full" and not (a.aesthetics and a.art_style):
        ap.error("phrase recipes need --aesthetics and --art-style")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    imgs = {p.stem: p for p in Path(a.images).iterdir() if p.suffix.lower() in EXTS}
    n = 0
    for cp in sorted(Path(a.captions).glob("*.json")):
        if cp.name == "check.json":
            continue
        img = imgs.get(cp.stem)
        if img is None:
            raise SystemExit(f"no image for caption {cp.name}")
        c = assemble(json.loads(cp.read_text(encoding="utf-8")), a.recipe, a.trigger, a.aesthetics, a.art_style)
        (out / f"{cp.stem}.txt").write_text(json.dumps(c, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
        link = out / img.name
        if link.is_symlink() or link.exists():
            link.unlink()
        os.symlink(img.resolve(), link)
        n += 1
    (out / "recipe.json").write_text(json.dumps(vars(a), indent=1), encoding="utf-8")
    print(f"wrote {n} captions + image links to {out}")


if __name__ == "__main__":
    main()
