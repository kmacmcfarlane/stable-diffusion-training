"""Pairing renders with their base render and the delta / similarity maths (pure numpy).

Every metric is read as a paired delta: value(render) - value(base render with the same prompt,
seed, cfg, steps and size, in the same run folder and study). Embeddings are L2-normalised rows.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from telemetry.keys import base_pair_key, cell_key


def base_index(keys: list[dict]) -> list:
    """For each render key, the index of its base render (None for base renders / no base)."""
    bases = {}
    for i, k in enumerate(keys):
        if k["is_base"]:
            bases.setdefault(base_pair_key(k), i)
    return [None if k["is_base"] else bases.get(base_pair_key(k)) for k in keys]


def paired_delta(values, base_ix) -> np.ndarray:
    v = np.asarray(values, np.float64)
    out = np.full(len(v), np.nan)
    for i, b in enumerate(base_ix):
        if b is not None:
            out[i] = v[i] - v[b]
    return out


def normalise_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def cos_to_base(emb: np.ndarray, base_ix) -> np.ndarray:
    E = normalise_rows(emb)
    out = np.full(len(E), np.nan)
    for i, b in enumerate(base_ix):
        if b is not None:
            out[i] = float(E[i] @ E[b])
    return out


def centroid_cos(emb: np.ndarray, ref: np.ndarray) -> np.ndarray:
    c = normalise_rows(normalise_rows(ref).mean(0, keepdims=True))[0]
    return normalise_rows(emb) @ c


def knn_mean(emb: np.ndarray, ref: np.ndarray, k: int = 5) -> np.ndarray:
    S = normalise_rows(emb) @ normalise_rows(ref).T
    k = min(k, S.shape[1])
    return np.sort(S, axis=1)[:, -k:].mean(1)


def nn_max(emb: np.ndarray, ref_views: list[np.ndarray]):
    """Max cosine to any training image over its views -> (sim, index)."""
    S = np.max(np.stack([normalise_rows(emb) @ normalise_rows(r).T for r in ref_views]), axis=0)
    ix = S.argmax(1)
    return S[np.arange(len(S)), ix], ix


def mean_pairwise_distance(emb: np.ndarray) -> float:
    """Mean (1 - cosine) over distinct pairs; nan with fewer than two rows."""
    E = normalise_rows(emb)
    n = len(E)
    if n < 2:
        return float("nan")
    S = E @ E.T
    iu = np.triu_indices(n, 1)
    return float((1.0 - S[iu]).mean())


def cell_diversity(keys: list[dict], emb: np.ndarray) -> dict:
    """{cell_key: (mean pairwise distance across seeds, n seeds)} for every cell, base included."""
    cells = defaultdict(list)
    for i, k in enumerate(keys):
        cells[cell_key(k)].append(i)
    return {c: (mean_pairwise_distance(emb[ix]), len(ix)) for c, ix in cells.items()}


def diversity_ratio(keys: list[dict], emb: np.ndarray) -> np.ndarray:
    """Per render: its cell's seed diversity / the matching base cell's (same prompt, cfg, steps)."""
    div = cell_diversity(keys, emb)
    out = np.full(len(keys), np.nan)
    for i, k in enumerate(keys):
        if k["is_base"]:
            continue
        c = cell_key(k)
        b = ("base", 0.0, c[2], c[3], c[4])
        d, n = div[c]
        if b in div and n >= 2 and div[b][1] >= 2 and div[b][0] > 0:
            out[i] = d / div[b][0]
    return out
