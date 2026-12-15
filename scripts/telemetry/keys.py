"""Render keys: parse checkpoint-sampler paths and sidecar JSON into one key per render.

Layout read (checkpoint-sampler):
  <renders_root>/<model>_<run>_<run>/<study>/<model_dir>/<checkpoint>.safetensors/<query>.png
with a sidecar <query>.json beside each PNG. The query is '&'-joined key=value pairs
(cfg, prompt, seed, steps, strength_model, ...). The sidecar is authoritative for the fields it
carries (checkpoint, prompt_name, seed, cfg, steps, width, height); strength_model is taken from
the sidecar when present, else from the file name (the sampler's sidecar omits it today).
A render is a base render when its checkpoint is the base marker or its strength is 0.
"""
from __future__ import annotations

import re

BASE_MARKERS = ("__base__",)
STEP_RE = re.compile(r"[-_]step0*(\d+)(?:\.safetensors)?$")


def parse_query(stem: str) -> dict:
    """'cfg=1.0&prompt=a-b&seed=4' -> {'cfg': '1.0', 'prompt': 'a-b', 'seed': '4'}."""
    out = {}
    for part in stem.split("&"):
        k, sep, v = part.partition("=")
        if sep:
            out[k] = v
    return out


def run_from_folder(folder: str, prefix: str = "ideogram4_") -> str:
    """'ideogram4_r14-x_r14-x' -> 'r14-x' (the sampler doubles the run name)."""
    name = folder[len(prefix):] if folder.startswith(prefix) else folder
    n = len(name)
    if n % 2 == 1 and name[n // 2] == "_" and name[: n // 2] == name[n // 2 + 1:]:
        return name[: n // 2]
    return name


def checkpoint_step(checkpoint: str):
    """Checkpoint file/dir name -> 'base' or int step (None when no step is found)."""
    if any(checkpoint.startswith(m) for m in BASE_MARKERS):
        return "base"
    m = STEP_RE.search(checkpoint)
    return int(m.group(1)) if m else None


def _f(x, default=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def render_key(sidecar: dict, filename_stem: str, checkpoint_dir: str) -> dict:
    """One render's key from its sidecar (authoritative) and its file name (fallback)."""
    q = parse_query(filename_stem)
    ckpt = sidecar.get("checkpoint") or checkpoint_dir
    step = checkpoint_step(ckpt)
    strength = _f(sidecar.get("strength_model"), None)
    if strength is None:
        strength = _f(q.get("strength_model"), None)
    is_base = step == "base" or (strength is not None and strength == 0.0)
    if is_base:
        step, strength = "base", 0.0
    return dict(
        checkpoint=ckpt,
        step=step,
        strength=strength,
        cfg=_f(sidecar.get("cfg"), _f(q.get("cfg"))),
        prompt=sidecar.get("prompt_name") or q.get("prompt"),
        seed=int(sidecar.get("seed", q.get("seed", -1))),
        steps=int(sidecar.get("steps", q.get("steps", -1))),
        width=int(sidecar.get("width", -1)),
        height=int(sidecar.get("height", -1)),
        is_base=is_base,
    )


def base_pair_key(k: dict) -> tuple:
    """Renders pair with the base render that shares prompt, seed, cfg, steps and size."""
    return (k["prompt"], k["seed"], float(k["cfg"]), k["steps"], k["width"], k["height"])


def cell_key(k: dict) -> tuple:
    """A seed-diversity cell: every seed of one prompt at one checkpoint, strength and cfg."""
    return (str(k["step"]), float(k["strength"]), float(k["cfg"]), k["prompt"], k["steps"])


def step_sort_value(step) -> int:
    return -1 if step == "base" else int(step)
