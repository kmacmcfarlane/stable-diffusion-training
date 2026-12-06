#!/usr/bin/env python3
"""Summarise a ratings export from the caption comparison viewer (compare_viewer.py).

  ratings_summary.py ratings.json [--md]

Prints, per field and per captioner: score (usable x1 + strong x2), usable and strong counts,
"none usable" marks per field, the per-field winner, the overall ranking, and the operator's
notes per image. Only the standard library is used.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export")
    ap.add_argument("--md", action="store_true", help="markdown tables")
    a = ap.parse_args()
    o = json.loads(Path(a.export).read_text(encoding="utf-8"))
    runs, fields, images = o["runs"], o["fields"], o["images"]
    score = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))  # field -> run -> [score, usable, strong]
    reviewed = defaultdict(set)  # image -> fields with any rating or none mark
    for stem, field, run, v in o.get("ratings", []):
        if v not in (1, 2) or run not in runs or field not in fields:
            continue
        s = score[field][run]
        s[0] += v
        s[1 if v == 1 else 2] += 1
        reviewed[stem].add(field)
    none = defaultdict(int)
    for stem, field in o.get("none_usable", []):
        none[field] += 1
        reviewed[stem].add(field)

    done = sum(len(v) for v in reviewed.values())
    print(f"{o.get('title', '')}  saved {o.get('saved', '?')}")
    print(f"reviewed {done}/{len(images) * len(fields)} image-fields; "
          f"{sum(len(reviewed[s]) == len(fields) for s in images)}/{len(images)} images complete\n")

    sep = " | " if a.md else "  "
    w = max(len(f) for f in fields + ["Field"])
    head = ["Field".ljust(w)] + [r[:14].rjust(14) for r in runs] + ["none".rjust(5), "winner"]
    print((("| " + sep.join(head) + " |") if a.md else sep.join(head)))
    if a.md:
        print("|" + "|".join("---" for _ in head) + "|")
    totals = defaultdict(int)
    for f in fields:
        row = [f.ljust(w)]
        best = max(runs, key=lambda r: score[f][r][0])
        for r in runs:
            s = score[f][r]
            totals[r] += s[0]
            row.append(f"{s[0]} ({s[1]}✓{s[2]}★)".rjust(14))
        row += [str(none[f]).rjust(5), best if score[f][best][0] else "-"]
        print(("| " + sep.join(row) + " |") if a.md else sep.join(row))
    tot = ["Total".ljust(w)] + [str(totals[r]).rjust(14) for r in runs] + [str(sum(none.values())).rjust(5), ""]
    print(("| " + sep.join(tot) + " |") if a.md else sep.join(tot))

    print("\nRanking:")
    for k, r in enumerate(sorted(runs, key=lambda r: -totals[r]), 1):
        print(f"  {k}. {r}: {totals[r]}")
    notes = o.get("notes") or {}
    if notes:
        print("\nNotes:")
        for stem in images:
            if stem in notes:
                print(f"  {stem}: {notes[stem]}")


if __name__ == "__main__":
    main()
