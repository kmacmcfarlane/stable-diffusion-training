"""Timestep sampling shared by backends: Ideogram 4's resolution-aware logit-normal ("ideogram4_shift").

musubi-tuner's `--timestep_sampling ideogram4_shift` (src/musubi_tuner/training/timesteps.py,
compute_ideogram4_shift_timestep; the Ideogram 4 trainer's default) draws, per sample,

    t = sigmoid(mean + std · z),  z ~ N(0, 1),  mean = 0.5 · ln(pixels / 512²),  std = 1.5

where t is the noise level (t = 1 pure noise) and pixels the image area implied by the latent token grid
(16 image pixels per token side), then clamps t to [1 - t_max, 1 - t_min] with t_min = 1/(1 + e^9) and
t_max = 1/(1 + e^-7.5). At 1456² the mean is ln(1456/512) ≈ 1.045: about 76% of draws have t > 0.5 and about
5% have t < 0.2.

Self-contained (math and statistics only, torch optional), so the ai-toolkit entry script can import it on the
training host. ai-toolkit uses timesteps on a 0-1000 scale: timestep = 1000 · t.
"""
from __future__ import annotations

import math
from statistics import NormalDist

STD = 1.5
BASE_MEAN = 0.0
REF_PIXELS = 512 * 512
EPS = 1e-7
T_MIN = 1.0 / (1 + math.exp(0.5 * 18.0))
T_MAX = 1.0 / (1 + math.exp(0.5 * -15.0))
LO, HI = 1.0 - T_MAX, 1.0 - T_MIN   # clamp range of t
TOKEN_PX = 16   # Ideogram 4 / 4.6: VAE downsample 8 × patch 2 (ai-toolkit ideogram4.py get_bucket_divisibility)


def mean_for_pixels(pixels: float) -> float:
    return BASE_MEAN + 0.5 * math.log(pixels / REF_PIXELS)


def pixels_for_grid(grid_h: int, grid_w: int, token_px: int = TOKEN_PX) -> int:
    return grid_h * token_px * grid_w * token_px


def t_from_uniform(u: float, pixels: float) -> float:
    """One draw: the noise level t in (0, 1) for a uniform sample u (musubi's mapping, scalar form)."""
    u = min(max(u, EPS), 1.0 - EPS)
    x = mean_for_pixels(pixels) + STD * NormalDist().inv_cdf(u)
    t = 1.0 / (1.0 + math.exp(-x))
    return min(max(t, LO), HI)


def share(pixels: float, above: float | None = None, below: float | None = None) -> float:
    """Exact probability that t > above (or t < below) before the clamp (which only moves the far tails)."""
    nd = NormalDist(mean_for_pixels(pixels), STD)
    if above is not None:
        return 1.0 - nd.cdf(math.log(above / (1.0 - above)))
    return nd.cdf(math.log(below / (1.0 - below)))


def torch_t(u, pixels: float):
    """Vectorised musubi mapping on a torch tensor of uniform samples (float64 inside, as musubi)."""
    import torch

    x = torch.clamp(u.to(torch.float64), EPS, 1.0 - EPS)
    t = torch.special.expit(mean_for_pixels(pixels) + STD * torch.special.ndtri(x))
    return t.clamp(LO, HI).to(dtype=u.dtype)
