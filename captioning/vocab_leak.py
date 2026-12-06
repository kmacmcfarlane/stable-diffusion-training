#!/usr/bin/env python3
"""Measure prompt vocabulary leaking into captions, run against run.

  vocab_leak.py --terms leak_terms/psyart_v2_prompt.txt [--json out.json] NAME=RUN_DIR ...

Two measures, per run (a run is a folder of normalised <stem>.json captions):

1. Listed terms: for each term in --terms (words the prompt or dataset text put in front of
   the captioner), how many captions contain it, per field group. Run two prompts over the same
   images with the same captioner and the prompt is the only variable, so the difference in a
   term's count is what the prompt contributed. A term that is really in the pictures keeps
   roughly its count under a prompt that does not mention it.
2. Stock words: words in the style fields (aesthetics, lighting, art_style/photo) that appear
   in at least --stock share of a run's captions. These are found without a list, so they catch
   vocabulary a captioner brings by itself. A word in nearly every caption describes the
   dataset, not the image, and trains like an extra trigger word.

Also prints median word counts of the high-level description and the background. Standard
library only.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path

STYLE = ("aesthetics", "lighting", "art_style", "photo")
STOP = set("""a an the and or of in on at to with from by for as into onto over under its it is are
this that these those each every both one two three across through throughout toward towards
around between within against along out up down off than then very more most less few some
all any no not only also while where which who whose without upon near far s""".split())


def load_terms(path: Path) -> list[tuple[str, re.Pattern]]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        t = line.strip()
        if not t or t.startswith("#"):
            continue
        if t.endswith("*"):
            pat = r"\b" + re.escape(t[:-1]) + r"\w*"
        else:
            pat = r"\b" + re.escape(t) + r"\b"
        out.append((t, re.compile(pat, re.I)))
    return out


def fields(c: dict) -> dict[str, str]:
    sd = c.get("style_description", {})
    cd = c.get("compositional_deconstruction", {})
    els = " ".join(e.get("desc", "") for e in cd.get("elements", []) if isinstance(e, dict))
    return {
        "hld": c.get("high_level_description", ""),
        "style": " ".join(str(sd.get(k, "")) for k in STYLE),
        "background": cd.get("background", ""),
        "elements": els,
    }


def load_run(d: Path) -> dict[str, dict]:
    out = {}
    for p in sorted(d.glob("*.json")):
        if p.name == "check.json":
            continue
        try:
            out[p.stem] = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
    return out


def words(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-z][a-z'-]+", s.lower()) if w not in STOP]


def analyse(caps: dict[str, dict], terms, stock_share: float) -> dict:
    n = len(caps)
    term_counts = {}
    for t, rx in terms:
        per = Counter()
        anyf = 0
        for c in caps.values():
            f = fields(c)
            hit = False
            for k, v in f.items():
                if rx.search(v):
                    per[k] += 1
                    hit = True
            anyf += hit
        term_counts[t] = {"any": anyf, **{k: per[k] for k in ("hld", "style", "background", "elements")}}
    df = Counter()
    for c in caps.values():
        df.update(set(words(fields(c)["style"])))
    stock = sorted(((w, k) for w, k in df.items() if n and k / n >= stock_share), key=lambda x: (-x[1], x[0]))
    hld = [len(fields(c)["hld"].split()) for c in caps.values()]
    bg = [len(fields(c)["background"].split()) for c in caps.values()]
    return {
        "captions": n,
        "terms": term_counts,
        "stock_words": stock,
        "hld_words_median": statistics.median(hld) if hld else 0,
        "background_words_median": statistics.median(bg) if bg else 0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--terms", required=True)
    ap.add_argument("--stock", type=float, default=0.4, help="share of captions for a stock word (0.4)")
    ap.add_argument("--json", help="write the results here")
    ap.add_argument("runs", nargs="+", help="NAME=RUN_DIR")
    a = ap.parse_args()
    terms = load_terms(Path(a.terms))
    res = {}
    for spec in a.runs:
        name, _, d = spec.partition("=")
        res[name] = analyse(load_run(Path(d)), terms, a.stock)
    names = list(res)
    print("Captions containing each listed term (any field):")
    print("term".ljust(22) + "".join(n[:16].rjust(17) for n in names))
    for t, _ in terms:
        row = [res[n]["terms"][t]["any"] for n in names]
        if any(row):
            print(t.ljust(22) + "".join(f"{v}/{res[n]['captions']}".rjust(17) for v, n in zip(row, names)))
    for n in names:
        r = res[n]
        print(f"\n{n}: median words HLD {r['hld_words_median']}, background {r['background_words_median']}")
        print("  stock style words: " + (", ".join(f"{w} {k}" for w, k in r["stock_words"]) or "none"))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
