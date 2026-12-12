#!/usr/bin/env python3
"""Measure how far LoRA checkpoint samples skew toward individual training images.

A style LoRA should move samples toward the training set's *style* without reproducing any
one training image. This tool embeds the training images and every sample with a
self-supervised image model (DINOv2 by default; add SigLIP/CLIP as a second view), then for
each sample finds its nearest training image (NN-sim = cosine similarity, plus which image).
Per checkpoint and prompt group (e.g. "transfer" vs "anchor" prompts) it reports:

  mean_nn / max_nn        NN-sim of the samples
  mean_excess / max_excess NN-sim minus the base model's NN-sim for the same prompt and seed
                          (the LoRA's pull toward the dataset; needs base samples)
  distinct_nn             how many different training images are nearest neighbours
  top1_share              the share of samples whose NN is the single most common one
  near_copy               samples whose NN-sim exceeds the near-copy threshold

The near-copy threshold is calibrated on the training set itself: for each training image,
the similarity to its nearest *other* training image; the threshold is the --copy-pct
percentile of those (default 99), i.e. "as close as the closest sibling pairs in the data".

Sample layout: every image under each --samples DIR is matched against --path-regex (searched
in the path relative to DIR, '/'-separated). The regex must define named groups
`checkpoint`, `prompt`, `seed`, and may define `strength`. The default fits the
checkpoint-sampler layout `<checkpoint>.safetensors/cfg=..&prompt=<p>&..&seed=<s>&..
&strength_model=<x>.png`; its thumbnails/ subfolders do not match. A sample is a base-model
sample when it comes from a --base DIR or its strength parses as 0. The checkpoint name is
split into run and step with --checkpoint-regex (groups `run`, `step`).

Embeddings are cached under --cache-dir per model (training set and samples, keyed by path,
size and mtime), so re-running after new checkpoints only embeds the new images.

Outputs in --out-dir: samples.csv (one row per sample and model), checkpoints.csv (one row
per model x run x checkpoint x group, base included as run "base"), summary.json
(thresholds, calibration stats, arguments), and pairs/*.jpg side-by-sides (sample | its
nearest training image) for the top --pairs samples by NN-sim and by excess (first model).

  skew_metric.py --train-dir TRAIN --samples STUDY1 --samples STUDY2 --base BASE_STUDY \\
      --cache-dir CACHE --out-dir OUT [--model facebook/dinov2-large] [--model ...]

Needs torch, transformers and Pillow; runs on one GPU (well under 10 GB VRAM).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

IMG_EXT = {".png", ".jpg", ".jpeg", ".webp"}
DEFAULT_PATH_RE = (
    r"^(?P<checkpoint>[^/]+?)(?:\.safetensors)?/"
    r"(?=[^/]*\bprompt=(?P<prompt>[^&/]+))"
    r"(?=[^/]*\bseed=(?P<seed>\d+))"
    r"(?:(?=[^/]*\bstrength_model=(?P<strength>\d+(?:\.\d+)?)))?"
    r"[^/]*\.(?:png|jpe?g|webp)$"
)
DEFAULT_CKPT_RE = r"^(?P<run>.+?)[-_]step(?P<step>\d+)$"


def list_images(d: Path) -> list[Path]:
    return sorted(p for p in d.rglob("*") if p.suffix.lower() in IMG_EXT and p.is_file())


def file_key(p: Path) -> str:
    st = p.stat()
    return f"{p.resolve()}|{st.st_size}|{int(st.st_mtime)}"


def slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model)


def square_view(im: Image.Image, view: str) -> Image.Image:
    """Make an image square before the processor's own resize/crop."""
    w, h = im.size
    if view == "center":
        s = min(w, h)
        return im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    if view == "pad":
        s = max(w, h)
        mean = tuple(int(v) for v in np.asarray(im).reshape(-1, 3).mean(0))
        out = Image.new("RGB", (s, s), mean)
        out.paste(im, ((s - w) // 2, (s - h) // 2))
        return out
    raise ValueError(view)


class Embedder:
    def __init__(self, model: str, device: str, batch: int):
        import torch
        from transformers import AutoImageProcessor, AutoModel

        self.torch = torch
        self.proc = AutoImageProcessor.from_pretrained(model)
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.model = AutoModel.from_pretrained(model, dtype=dtype).to(device).eval()
        self.dtype, self.device, self.batch = dtype, device, batch

    def __call__(self, images: list[Image.Image]) -> np.ndarray:
        torch = self.torch
        out = []
        for i in range(0, len(images), self.batch):
            px = self.proc(images=images[i:i + self.batch], return_tensors="pt")["pixel_values"]
            px = px.to(self.device, self.dtype)
            with torch.no_grad():
                if hasattr(self.model, "get_image_features"):  # CLIP / SigLIP: projected embedding
                    o = self.model.get_image_features(pixel_values=px)
                else:  # DINOv2 and other vision backbones: pooled CLS token
                    o = self.model(pixel_values=px)
                if not isinstance(o, torch.Tensor):
                    o = o.pooler_output
            o = torch.nn.functional.normalize(o.float(), dim=-1)
            out.append(o.cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 1), np.float32)


class Cache:
    """Per-model embedding cache: {key: vector} in one npz, saved after each update."""

    def __init__(self, path: Path):
        self.path = path
        self.d: dict[str, np.ndarray] = {}
        if path.is_file():
            z = np.load(path, allow_pickle=False)
            self.d = dict(zip(z["keys"].tolist(), z["emb"]))

    def get_or_embed(self, keys: list[str], loaders, embed) -> np.ndarray:
        missing = [i for i, k in enumerate(keys) if k not in self.d]
        if missing:
            print(f"  embedding {len(missing)} new images ({len(keys) - len(missing)} cached)",
                  file=sys.stderr)
            chunk = 64
            for s in range(0, len(missing), chunk):
                idx = missing[s:s + chunk]
                vecs = embed([loaders[i]() for i in idx])
                for i, v in zip(idx, vecs):
                    self.d[keys[i]] = v
            self.save()
        return np.stack([self.d[k] for k in keys])

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        ks = list(self.d)
        tmp = self.path.with_suffix(".tmp.npz")
        np.savez(tmp, keys=np.array(ks), emb=np.stack([self.d[k] for k in ks]))
        os.replace(tmp, self.path)


def parse_samples(args) -> list[dict]:
    path_re = re.compile(args.path_regex)
    ckpt_re = re.compile(args.checkpoint_regex)
    groups = []
    for g in args.group:
        name, _, rx = g.partition("=")
        groups.append((name, re.compile(rx)))
    rows, skipped = [], 0
    sources = [(Path(d).expanduser(), False) for d in args.samples] + \
              [(Path(d).expanduser(), True) for d in args.base]
    for root, is_base_dir in sources:
        for p in list_images(root):
            m = path_re.search(p.relative_to(root).as_posix())
            if not m:
                skipped += 1
                continue
            g = m.groupdict()
            strength = g.get("strength")
            is_base = is_base_dir or (strength is not None and float(strength) == 0.0)
            cm = ckpt_re.search(g["checkpoint"])
            run = cm.group("run") if cm else g["checkpoint"]
            step = int(cm.group("step")) if cm else -1
            grp = next((n for n, rx in groups if rx.search(g["prompt"])), None)
            if grp is None:
                skipped += 1
                continue
            rows.append(dict(path=p, run="base" if is_base else run,
                             checkpoint="base" if is_base else g["checkpoint"],
                             step=-1 if is_base else step, prompt=g["prompt"],
                             seed=int(g["seed"]), group=grp, is_base=is_base))
    if skipped:
        print(f"skipped {skipped} images that did not match --path-regex/--group", file=sys.stderr)
    return rows


def side_by_side(sample: Path, train: Path, label: str, size: int, out: Path):
    ims = []
    for p in (sample, train):
        im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        im.thumbnail((size, size))
        ims.append(im)
    pad, cap = 6, 18
    w = sum(i.width for i in ims) + pad * 3
    h = max(i.height for i in ims) + pad * 2 + cap
    canvas = Image.new("RGB", (w, h), (20, 20, 20))
    x = pad
    for im in ims:
        canvas.paste(im, (x, pad + cap))
        x += im.width + pad
    ImageDraw.Draw(canvas).text((pad, 3), label, fill=(235, 235, 235))
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, "JPEG", quality=85)


def summarise(vals: list[dict], thr: float) -> dict:
    nn = np.array([v["nn_sim"] for v in vals])
    ex = np.array([v["excess"] for v in vals if v["excess"] is not None])
    cnt = Counter(v["nn_train"] for v in vals)
    top, topn = cnt.most_common(1)[0]
    return dict(
        n=len(vals), mean_nn=round(float(nn.mean()), 4), max_nn=round(float(nn.max()), 4),
        n_paired=len(ex),
        mean_excess=round(float(ex.mean()), 4) if len(ex) else "",
        max_excess=round(float(ex.max()), 4) if len(ex) else "",
        distinct_nn=len(cnt), top1_train=top, top1_share=round(topn / len(vals), 3),
        near_copy=int((nn > thr).sum()),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-dir", required=True, help="training images (searched recursively)")
    ap.add_argument("--samples", action="append", default=[], help="sample root (repeatable)")
    ap.add_argument("--base", action="append", default=[], help="base-model sample root (repeatable)")
    ap.add_argument("--cache-dir", required=True, help="embedding cache directory")
    ap.add_argument("--out-dir", required=True, help="where CSV/JSON/pairs are written")
    ap.add_argument("--model", action="append", default=[],
                    help="HF image model (repeatable; first is primary). Default facebook/dinov2-large")
    ap.add_argument("--path-regex", default=DEFAULT_PATH_RE,
                    help="regex with groups checkpoint, prompt, seed[, strength] over the relative path")
    ap.add_argument("--checkpoint-regex", default=DEFAULT_CKPT_RE,
                    help="regex with groups run, step over the checkpoint name")
    ap.add_argument("--group", action="append", default=[],
                    help="NAME=REGEX on the prompt name, first match wins "
                         "(default: anchor=^anchor- transfer=.)")
    ap.add_argument("--train-views", default="center,pad",
                    help="square views of each training image; a sample's NN-sim is the max over views")
    ap.add_argument("--copy-pct", type=float, default=99.0,
                    help="percentile of train-train NN-sim used as the near-copy threshold")
    ap.add_argument("--pairs", type=int, default=3, help="side-by-sides per ranking (0 = none)")
    ap.add_argument("--pair-size", type=int, default=384)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    args.model = args.model or ["facebook/dinov2-large"]
    args.group = args.group or ["anchor=^anchor-", "transfer=."]
    views = [v for v in args.train_views.split(",") if v]

    train = list_images(Path(args.train_dir).expanduser())
    samples = parse_samples(args)
    if not train or not samples:
        sys.exit(f"nothing to do: {len(train)} training images, {len(samples)} samples")
    print(f"{len(train)} training images, {len(samples)} samples "
          f"({sum(s['is_base'] for s in samples)} base)", file=sys.stderr)
    base_ix = {}
    for i, s in enumerate(samples):
        if s["is_base"]:
            base_ix.setdefault((s["prompt"], s["seed"]), i)

    out = Path(args.out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    sample_rows, ckpt_rows, summary = [], [], {"args": vars(args), "models": {}}

    for mi, model in enumerate(args.model):
        print(f"[{model}]", file=sys.stderr)
        emb = Embedder(model, args.device, args.batch)
        cache = Cache(Path(args.cache_dir).expanduser() / slug(model) / "embeddings.npz")

        def loader(p, view=None):
            def f():
                im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
                return square_view(im, view or "center")
            return f

        tv = {}
        for v in views:
            keys = [f"{file_key(p)}|{v}" for p in train]
            tv[v] = cache.get_or_embed(keys, [loader(p, v) for p in train], emb)
        skeys = [f"{file_key(s['path'])}|center" for s in samples]
        S = cache.get_or_embed(skeys, [loader(s["path"]) for s in samples], emb)
        del emb
        if args.device.startswith("cuda"):
            import torch
            torch.cuda.empty_cache()

        # calibration: nearest *other* training image, center views
        T = tv[views[0]]
        tt = T @ T.T
        np.fill_diagonal(tt, -1.0)
        tt_nn = tt.max(1)
        thr = float(np.percentile(tt_nn, args.copy_pct))
        order = np.argsort(-tt_nn)
        top_pairs = []
        for i in order[:10]:
            j = int(tt[i].argmax())
            top_pairs.append([train[i].name, train[j].name, round(float(tt_nn[i]), 4)])

        sims = np.max(np.stack([S @ tv[v].T for v in views]), axis=0)  # samples x train
        nn_ix = sims.argmax(1)
        nn_sim = sims[np.arange(len(samples)), nn_ix]
        base_nn = nn_sim[[s["is_base"] for s in samples]]
        summary["models"][model] = dict(
            near_copy_threshold=round(thr, 4),
            train_train_nn=dict(p50=round(float(np.median(tt_nn)), 4),
                                p95=round(float(np.percentile(tt_nn, 95)), 4),
                                p99=round(float(np.percentile(tt_nn, 99)), 4),
                                max=round(float(tt_nn.max()), 4)),
            train_train_top_pairs=top_pairs,
            base_sample_nn=dict(mean=round(float(base_nn.mean()), 4) if len(base_nn) else None,
                                max=round(float(base_nn.max()), 4) if len(base_nn) else None),
        )
        print(f"  near-copy threshold (p{args.copy_pct:g} train-train NN): {thr:.4f}", file=sys.stderr)

        recs = []
        for i, s in enumerate(samples):
            b = base_ix.get((s["prompt"], s["seed"]))
            ex = None if (s["is_base"] or b is None) else float(nn_sim[i] - nn_sim[b])
            r = dict(model=model, run=s["run"], checkpoint=s["checkpoint"], step=s["step"],
                     group=s["group"], prompt=s["prompt"], seed=s["seed"],
                     nn_sim=round(float(nn_sim[i]), 4), nn_index=int(nn_ix[i]),
                     nn_train=train[nn_ix[i]].name,
                     excess=None if ex is None else round(ex, 4),
                     near_copy=int(nn_sim[i] > thr), sample=str(s["path"]))
            recs.append(r)
        sample_rows += recs

        agg = defaultdict(list)
        for r in recs:
            agg[(r["run"], r["step"], r["checkpoint"], r["group"])].append(r)
        for (run, step, ck, grp), vals in sorted(agg.items(), key=lambda kv: (kv[0][0] != "base", kv[0])):
            ckpt_rows.append(dict(model=model, run=run, step=step, checkpoint=ck, group=grp,
                                  **summarise(vals, thr)))

        if mi == 0 and args.pairs > 0:
            lora = [r for r in recs if r["run"] != "base"]
            rankings = {"nn": sorted(lora, key=lambda r: -r["nn_sim"]),
                        "excess": sorted([r for r in lora if r["excess"] is not None],
                                         key=lambda r: -r["excess"])}
            made = []
            for name, ranked in rankings.items():
                for k, r in enumerate(ranked[:args.pairs], 1):
                    label = (f"{name}#{k} sim {r['nn_sim']:.3f} excess {r['excess']} | "
                             f"{r['checkpoint']} {r['prompt']} s{r['seed']} | train {r['nn_train']}")
                    dest = out / "pairs" / f"top-{name}-{k}.jpg"
                    side_by_side(Path(r["sample"]), train[r["nn_index"]], label, args.pair_size, dest)
                    made.append(dict(file=str(dest), **{x: r[x] for x in
                                ("checkpoint", "prompt", "seed", "nn_sim", "excess", "nn_train")}))
            summary["pairs"] = made

    for name, rows in (("samples.csv", sample_rows), ("checkpoints.csv", ckpt_rows)):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    summary["train_count"] = len(train)
    summary["sample_count"] = len(samples)
    summary["train_set_hash"] = hashlib.md5("\n".join(p.name for p in train).encode()).hexdigest()[:12]
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"wrote {out}/checkpoints.csv, samples.csv, summary.json", file=sys.stderr)


if __name__ == "__main__":
    main()
