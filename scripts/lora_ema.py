#!/usr/bin/env python3
"""Post-hoc EMA over a run's saved LoRA checkpoints (approximates an in-training EMA).

musubi-tuner has no in-training EMA, and its lora_post_hoc_ema.py counts each file as one EMA
step (see kb/notes/models/ideogram-4.md). This script takes the per-step decay you would use in
training (e.g. 0.99) and the spacing between saves (e.g. 50 steps), so each save gets the weight an
in-training EMA would have given that stretch of steps:

  weight(save k steps before the last) ∝ decay ** (k)        (k in steps, multiples of the spacing)

Parameters are averaged elementwise (LoRA up and down separately), like an in-training EMA of the
LoRA parameters; only meaningful within one run. Checkpoints are ordered by the step number in
their file name (…-stepNNNNNNNN.safetensors), never by mtime.

  python3 lora_ema.py --decay 0.99 --until 1650 --out <file> <run_lora_dir>
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

STEP = re.compile(r"-step(\d+)\.safetensors$")


def pick(run_dir: Path, until: int, since: int):
    files = []
    for f in run_dir.glob("*-step*.safetensors"):
        m = STEP.search(f.name)
        if m and since <= int(m.group(1)) <= until:
            files.append((int(m.group(1)), f))
    return sorted(files)


def weights(steps, decay: float):
    last = steps[-1]
    w = [decay ** (last - s) for s in steps]
    tot = sum(w)
    return [x / tot for x in w]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--decay", type=float, default=0.99, help="per-step EMA decay (default 0.99)")
    ap.add_argument("--until", type=int, required=True, help="last step to include (the EMA's 'now')")
    ap.add_argument("--since", type=int, default=0, help="first step to include")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true", help="print the weights only")
    a = ap.parse_args(argv)
    files = pick(a.run_dir, a.until, a.since)
    if not files:
        sys.exit(f"no checkpoints between {a.since} and {a.until} in {a.run_dir}")
    if files[-1][0] != a.until:
        sys.exit(f"no checkpoint at step {a.until} (latest found {files[-1][0]})")
    steps = [s for s, _ in files]
    w = weights(steps, a.decay)
    for s, x in zip(steps, w):
        if x >= 1e-4:
            print(f"step {s:6d}  weight {x:.4f}")
    if a.dry_run:
        return
    import torch
    from safetensors.torch import load_file, save_file
    from safetensors import safe_open
    acc = None
    for (s, f), x in zip(files, w):
        if x < 1e-6:
            continue
        sd = load_file(str(f))
        if acc is None:
            acc = {k: v.float() * x for k, v in sd.items()}
            dtypes = {k: v.dtype for k, v in sd.items()}
        else:
            if sd.keys() != acc.keys():
                sys.exit(f"key mismatch at {f.name}")
            for k, v in sd.items():
                acc[k] += v.float() * x
    with safe_open(str(files[-1][1]), "pt") as h:
        meta = dict(h.metadata() or {})
    meta["ss_post_hoc_ema"] = json.dumps({"decay_per_step": a.decay, "until": a.until, "since": a.since,
                                          "steps": steps, "weights": [round(x, 6) for x in w]})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.to(dtypes[k]).contiguous() for k, v in acc.items()}, str(a.out), metadata=meta)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
