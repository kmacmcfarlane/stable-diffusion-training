"""Timestep sampling shared by backends: resolution-aware logit-normal distributions for Ideogram 4 / 4.6.

Both draw, per sample, the noise level t (t = 1 pure noise, the flow-matching sigma) as

    t = sigmoid(mean + std · z),  z ~ N(0, 1),  mean = base_mean + 0.5 · ln(pixels / 512²)

with pixels the image area implied by the latent token grid (16 image pixels per token side). They differ in
base_mean, std and clamping:

- `ideogram4_shift`: musubi-tuner's `--timestep_sampling ideogram4_shift` (src/musubi_tuner/training/
  timesteps.py, compute_ideogram4_shift_timestep; the Ideogram 4 trainer's default): base_mean 0, std 1.5, t
  clamped to [1 - t_max, 1 - t_min] with t_min = 1/(1 + e^9), t_max = 1/(1 + e^-7.5). At 1456² about 76% of
  draws have t > 0.5 and about 5% have t < 0.2.
- `ideogram46_official`: Ideogram 4.6's own LoRA recipe (ideogram-oss/ideogram4.6 examples/lora_training/
  train_lora.sh: --logit_mean=1.0 --logit_std=1.0 with the default --weighting_scheme logit_normal) as the
  diffusers trainer it wraps draws it (examples/dreambooth/train_dreambooth_lora_ideogram4_6.py:
  compute_density_for_timestep_sampling with logit_mean = _resolution_aware_mu(h, w, base_mu=logit_mean,
  alpha=0.5), base resolution 512², the output used directly as sigma, no clamp, uniform loss weighting):
  base_mean 1.0, std 1.0. At 1456² about 98% of draws have t > 0.5 and 0.03% have t < 0.2.

Self-contained (math and statistics only, torch optional), so the ai-toolkit entry script can import it on the
training host. ai-toolkit uses timesteps on a 0-1000 scale: timestep = 1000 · t.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

REF_PIXELS = 512 * 512
EPS = 1e-7
TOKEN_PX = 16   # Ideogram 4 / 4.6: VAE downsample 8 × patch 2 (ai-toolkit ideogram4.py get_bucket_divisibility)


@dataclass(frozen=True)
class Dist:
    name: str
    base_mean: float
    std: float
    lo: float = 0.0   # clamp range of t (0, 1: no clamp)
    hi: float = 1.0

    def mean(self, pixels: float) -> float:
        return self.base_mean + 0.5 * math.log(pixels / REF_PIXELS)

    def t_from_uniform(self, u: float, pixels: float) -> float:
        """One draw: t in (0, 1) for a uniform sample u (inverse-CDF form of sigmoid(N(mean, std)))."""
        u = min(max(u, EPS), 1.0 - EPS)
        x = self.mean(pixels) + self.std * NormalDist().inv_cdf(u)
        return min(max(1.0 / (1.0 + math.exp(-x)), self.lo), self.hi)

    def share(self, pixels: float, above: float | None = None, below: float | None = None) -> float:
        """Exact probability that t > above (or t < below) before any clamp (which only moves far tails)."""
        nd = NormalDist(self.mean(pixels), self.std)
        if above is not None:
            return 1.0 - nd.cdf(math.log(above / (1.0 - above)))
        return nd.cdf(math.log(below / (1.0 - below)))

    def torch_t(self, u, pixels: float):
        """Vectorised draw on a torch tensor of uniform samples (float64 inside, as musubi)."""
        import torch

        x = torch.clamp(u.to(torch.float64), EPS, 1.0 - EPS)
        t = torch.special.expit(self.mean(pixels) + self.std * torch.special.ndtri(x))
        return t.clamp(self.lo, self.hi).to(dtype=u.dtype)


T_MIN = 1.0 / (1 + math.exp(0.5 * 18.0))
T_MAX = 1.0 / (1 + math.exp(0.5 * -15.0))
IDEOGRAM4_SHIFT = Dist("ideogram4_shift", base_mean=0.0, std=1.5, lo=1.0 - T_MAX, hi=1.0 - T_MIN)
IDEOGRAM46_OFFICIAL = Dist("ideogram46_official", base_mean=1.0, std=1.0)
DISTS = {d.name: d for d in (IDEOGRAM4_SHIFT, IDEOGRAM46_OFFICIAL)}

# musubi parity names (the default distribution), kept for callers of the single-distribution API.
STD = IDEOGRAM4_SHIFT.std
BASE_MEAN = IDEOGRAM4_SHIFT.base_mean
LO, HI = IDEOGRAM4_SHIFT.lo, IDEOGRAM4_SHIFT.hi


def pixels_for_grid(grid_h: int, grid_w: int, token_px: int = TOKEN_PX) -> int:
    return grid_h * token_px * grid_w * token_px


def mean_for_pixels(pixels: float) -> float:
    return IDEOGRAM4_SHIFT.mean(pixels)


def t_from_uniform(u: float, pixels: float) -> float:
    return IDEOGRAM4_SHIFT.t_from_uniform(u, pixels)


def share(pixels: float, above: float | None = None, below: float | None = None) -> float:
    return IDEOGRAM4_SHIFT.share(pixels, above, below)


def torch_t(u, pixels: float):
    return IDEOGRAM4_SHIFT.torch_t(u, pixels)
