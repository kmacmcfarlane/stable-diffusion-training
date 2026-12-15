"""Training-side LoRA statistics per save, computed from the rank-r factors (CPU, no merge).

For one module, delta = s * B @ A with A = lora_down (r x in), B = lora_up (out x r),
s = alpha / r. Without forming the out x in matrix:

  ||delta||_F^2     = s^2 * trace((B^T B)(A A^T))
  <d1, d2>_F        = s1 s2 * trace((B1^T B2)(A2 A1^T))
  singular values   = s * svd(R1 R2^T), with B = Q1 R1 and A^T = Q2 R2 (thin QR)

Per save we report: total delta Frobenius norm, the norm per block (layer third x attention or
MLP), the top-1 and top-5 singular energy share (sigma_1^2 / sum sigma^2, energy-weighted mean
over modules), the effective rank (exp of the entropy of sigma / sum sigma; Roy & Vetterli 2007;
energy-weighted mean over modules) and the cosine between this save's full delta and the
previous save's (all modules flattened together).

  python -m telemetry.lora_stats --lora-dir <lora_root>/<run> --out <data_root>/training/<run>.parquet
"""
from __future__ import annotations

import re
from collections import defaultdict

import numpy as np

LAYER_RE = re.compile(r"layers?_(\d+)_")


def frob_sq(B: np.ndarray, A: np.ndarray, s: float = 1.0) -> float:
    B, A = B.astype(np.float64), A.astype(np.float64)
    return float(s * s * np.trace((B.T @ B) @ (A @ A.T)))


def inner(B1, A1, s1, B2, A2, s2) -> float:
    B1, A1, B2, A2 = (x.astype(np.float64) for x in (B1, A1, B2, A2))
    return float(s1 * s2 * np.trace((B1.T @ B2) @ (A2 @ A1.T)))


def singular_values(B: np.ndarray, A: np.ndarray, s: float = 1.0) -> np.ndarray:
    _, R1 = np.linalg.qr(B.astype(np.float64))
    _, R2 = np.linalg.qr(A.T.astype(np.float64))
    return abs(s) * np.linalg.svd(R1 @ R2.T, compute_uv=False)


def effective_rank(sv: np.ndarray) -> float:
    sv = np.asarray(sv, np.float64)
    tot = sv.sum()
    if tot <= 0:
        return 0.0
    p = sv[sv > 0] / tot
    return float(np.exp(-(p * np.log(p)).sum()))


def top_share(sv: np.ndarray, k: int) -> float:
    e = np.sort(np.asarray(sv, np.float64) ** 2)[::-1]
    tot = e.sum()
    return float(e[:k].sum() / tot) if tot > 0 else 0.0


def group_modules(state: dict) -> dict:
    """{module: (B, A, s)} from a kohya/musubi-style state dict (lora_up/lora_down/alpha)."""
    mods = defaultdict(dict)
    for k, v in state.items():
        if k.endswith(".lora_down.weight"):
            mods[k[: -len(".lora_down.weight")]]["A"] = v
        elif k.endswith(".lora_up.weight"):
            mods[k[: -len(".lora_up.weight")]]["B"] = v
        elif k.endswith(".alpha"):
            mods[k[: -len(".alpha")]]["alpha"] = v
    out = {}
    for name, d in mods.items():
        if "A" not in d or "B" not in d:
            continue
        A = np.asarray(d["A"], np.float64).reshape(d["A"].shape[0], -1)
        B = np.asarray(d["B"], np.float64).reshape(d["B"].shape[0], -1)
        r = A.shape[0]
        alpha = float(np.asarray(d.get("alpha", r)))
        out[name] = (B, A, alpha / r)
    return out


def block_of(name: str, n_layers: int) -> str:
    """'early|mid|late' third of the layer stack x 'attn|mlp|other'."""
    m = LAYER_RE.search(name)
    kind = "attn" if "attention" in name or "attn" in name else (
        "mlp" if ("feed_forward" in name or "mlp" in name or "ff" in name) else "other")
    if not m or n_layers <= 0:
        return f"other_{kind}"
    i = int(m.group(1))
    third = "early" if i < n_layers / 3 else ("mid" if i < 2 * n_layers / 3 else "late")
    return f"{third}_{kind}"


def save_stats(mods: dict, prev: dict | None = None) -> dict:
    layers = [int(m.group(1)) for n in mods if (m := LAYER_RE.search(n))]
    n_layers = max(layers) + 1 if layers else 0
    tot_sq, blocks = 0.0, defaultdict(float)
    w_top1 = w_top5 = w_er = 0.0
    for name, (B, A, s) in mods.items():
        e = frob_sq(B, A, s)
        tot_sq += e
        blocks[block_of(name, n_layers)] += e
        sv = singular_values(B, A, s)
        w_top1 += e * top_share(sv, 1)
        w_top5 += e * top_share(sv, 5)
        w_er += e * effective_rank(sv)
    out = {
        "delta_norm": float(np.sqrt(tot_sq)),
        "top1_share": w_top1 / tot_sq if tot_sq else 0.0,
        "top5_share": w_top5 / tot_sq if tot_sq else 0.0,
        "effective_rank": w_er / tot_sq if tot_sq else 0.0,
        "n_modules": len(mods),
    }
    for b, e in sorted(blocks.items()):
        out[f"norm_{b}"] = float(np.sqrt(e))
    out["cos_prev"] = float("nan")
    if prev:
        dot = p_sq = 0.0
        for name, (B, A, s) in mods.items():
            if name in prev:
                B2, A2, s2 = prev[name]
                dot += inner(B, A, s, B2, A2, s2)
        p_sq = sum(frob_sq(B2, A2, s2) for B2, A2, s2 in prev.values())
        if tot_sq > 0 and p_sq > 0:
            out["cos_prev"] = dot / np.sqrt(tot_sq * p_sq)
    return out


def main(argv=None):
    import argparse
    from pathlib import Path

    import pandas as pd
    from safetensors.numpy import load_file

    from telemetry.keys import STEP_RE

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lora-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    files = []
    for f in a.lora_dir.glob("*-step*.safetensors"):
        m = STEP_RE.search(f.name)
        if m:
            files.append((int(m.group(1)), f))
    files.sort()
    if a.out.is_file() and files:
        old = pd.read_parquet(a.out)
        if sorted(old["step"]) == [st for st, _ in files]:
            print(f"{a.lora_dir.name}: {len(files)} saves already in {a.out}, skipping")
            return
    rows, prev = [], None
    run = a.lora_dir.name
    for step, f in files:
        mods = group_modules(load_file(str(f)))
        st = save_stats(mods, prev)
        rows.append({"run": run, "step": step, "file": f.name, **st})
        prev = mods
        print(f"{run} step {step}: norm {st['delta_norm']:.3f} cos_prev {st['cos_prev']:.4f}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(a.out, index=False)
    print(f"wrote {a.out} ({len(rows)} saves)")


if __name__ == "__main__":
    main()
