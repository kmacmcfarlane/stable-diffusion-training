"""Low-level image statistics on the full-resolution RGB array (uint8, H x W x 3).

  sat_mean, sat_p95   HSV saturation (max-min)/max per pixel, 0 where max is 0
  clip_lo, clip_hi    share of channel values <= 1 or >= 254
  rms_contrast        std of Rec.709 luma (sRGB values in [0, 1], no linearisation)
  colourfulness       Hasler & Suesstrunk (2003) M on 0-255 values
  spectral_slope      slope of log power vs log radial frequency on the grey image, centre square
                      resized to 512, fitted between 1/64 and 1/4 cycles per pixel
                      (natural images ~ -2; flatter = more fine detail/noise)
  png_bpp             PNG file bytes per pixel (computed by the caller from the file size)
"""
from __future__ import annotations

import numpy as np


def saturation(rgb: np.ndarray) -> np.ndarray:
    x = rgb.astype(np.float32)
    mx, mn = x.max(-1), x.min(-1)
    return np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)


def luma(rgb: np.ndarray) -> np.ndarray:
    x = rgb.astype(np.float32) / 255.0
    return 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]


def colourfulness(rgb: np.ndarray) -> float:
    x = rgb.astype(np.float32)
    rg = x[..., 0] - x[..., 1]
    yb = 0.5 * (x[..., 0] + x[..., 1]) - x[..., 2]
    return float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))


def radial_power(grey: np.ndarray):
    """Radially averaged power spectrum of a square grey image -> (freq cycles/px, power)."""
    n = grey.shape[0]
    g = grey - grey.mean()
    win = np.outer(np.hanning(n), np.hanning(n))
    P = np.abs(np.fft.fftshift(np.fft.fft2(g * win))) ** 2
    yy, xx = np.indices(P.shape)
    r = np.hypot(yy - n // 2, xx - n // 2).astype(int)
    tot = np.bincount(r.ravel(), P.ravel())
    cnt = np.bincount(r.ravel())
    radii = np.arange(1, n // 2)
    return radii / n, tot[1:n // 2] / np.maximum(cnt[1:n // 2], 1)


def spectral_slope(grey: np.ndarray, fmin: float = 1 / 64, fmax: float = 1 / 4) -> float:
    f, p = radial_power(grey)
    sel = (f >= fmin) & (f <= fmax) & (p > 0)
    if sel.sum() < 3:
        return float("nan")
    slope, _ = np.polyfit(np.log(f[sel]), np.log(p[sel]), 1)
    return float(slope)


def centre_square_grey(rgb: np.ndarray, size: int = 512) -> np.ndarray:
    from PIL import Image
    h, w = rgb.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    im = Image.fromarray(rgb[y0:y0 + s, x0:x0 + s]).convert("L").resize((size, size), Image.BICUBIC)
    return np.asarray(im, np.float32) / 255.0


def stats(rgb: np.ndarray) -> dict:
    sat = saturation(rgb)
    return dict(
        sat_mean=float(sat.mean()),
        sat_p95=float(np.percentile(sat, 95)),
        clip_lo=float((rgb <= 1).mean()),
        clip_hi=float((rgb >= 254).mean()),
        rms_contrast=float(luma(rgb).std()),
        colourfulness=colourfulness(rgb),
        spectral_slope=spectral_slope(centre_square_grey(rgb)),
    )
