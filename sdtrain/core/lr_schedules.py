"""Custom LR schedules for musubi-tuner (`--lr_scheduler_type lr_schedules.<Class>`) and ai-toolkit
(through sdtrain/backends/ai_toolkit_entry.py).

This file is self-contained on purpose (no package imports): the training host may use a copy of it
named `lr_schedules.py` on PYTHONPATH. `scripts/lr_schedules.py` is the in-repo shim of that name.

musubi's built-in `cosine_with_restarts` (transformers' hard restarts) always decays to 0 and has
no floor, and `cosine_with_min_lr` has a floor but no restarts. This module adds both together.

Use (the module must be importable, e.g. PYTHONPATH pointing at its directory):

  --lr_scheduler_type lr_schedules.CosineRestartsWarmupMinLR
  --lr_scheduler_args warmup_steps=50 total_steps=1650 num_cycles=4 min_lr_ratio=0.01

Semantics match transformers' get_cosine_with_hard_restarts_schedule_with_warmup (linear warm-up,
then `num_cycles` equal cosine cycles over the remaining steps), except each cycle decays to
`min_lr_ratio` x peak instead of 0. musubi steps the scheduler after each optimizer step, so the
checkpoint saved at step N was trained up to the multiplier at index N-1 (the cycle minimum when N
is a cycle end).

`step_offset` (default 0) delays the whole schedule by that many scheduler steps, holding the LR at 0
meanwhile. ai-toolkit saves its step-N checkpoint after N+1 updates (indices 0..N), so it runs with
step_offset=1 and one extra step: its step-N file then holds exactly musubi's first N updates plus one
zero-LR update, and the LR minima land on the same files.
"""
from __future__ import annotations

import math

try:  # the pure function needs no torch; the scheduler class does
    from torch.optim.lr_scheduler import LambdaLR
except ImportError:  # pragma: no cover - exercised where torch is absent
    LambdaLR = None


def cosine_restarts_warmup_min_lr(step: int, warmup_steps: int, total_steps: int, num_cycles: int,
                                  min_lr_ratio: float) -> float:
    """LR multiplier at scheduler index `step`."""
    if step < warmup_steps:
        return float(step) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    if progress >= 1.0:
        return min_lr_ratio
    phase = (float(num_cycles) * progress) % 1.0
    return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * phase))


def offset_multiplier(step: int, step_offset: int, fn) -> float:
    """fn(step - step_offset), or 0 while step < step_offset."""
    return 0.0 if step < step_offset else fn(step - step_offset)


class CosineRestartsWarmupMinLR(LambdaLR if LambdaLR is not None else object):  # type: ignore[misc]
    def __init__(self, optimizer, warmup_steps: int, total_steps: int, num_cycles: int,
                 min_lr_ratio: float = 0.01, last_epoch: int = -1, step_offset: int = 0):
        for name, v in (("warmup_steps", warmup_steps), ("total_steps", total_steps), ("num_cycles", num_cycles),
                        ("step_offset", step_offset)):
            if not isinstance(v, int) or v < 0:
                raise ValueError(f"{name} must be a non-negative int, got {v!r}")
        if total_steps <= warmup_steps or num_cycles < 1:
            raise ValueError("need total_steps > warmup_steps and num_cycles >= 1")
        if LambdaLR is None:
            raise ImportError("torch is required for CosineRestartsWarmupMinLR")
        if not 0.0 <= float(min_lr_ratio) <= 1.0:
            raise ValueError(f"min_lr_ratio must be in [0, 1] (1.0 = constant after warm-up), got {min_lr_ratio!r}")
        self.params = dict(warmup_steps=warmup_steps, total_steps=total_steps, num_cycles=num_cycles,
                           min_lr_ratio=float(min_lr_ratio))
        self.step_offset = step_offset
        super().__init__(optimizer, lambda s: offset_multiplier(
            s, self.step_offset, lambda t: cosine_restarts_warmup_min_lr(t, **self.params)), last_epoch)


class ConstantOffsetLR(LambdaLR if LambdaLR is not None else object):  # type: ignore[misc]
    """Constant LR, after `step_offset` zero-LR steps (ai-toolkit's save-grid alignment; see the module doc)."""

    def __init__(self, optimizer, step_offset: int = 0, last_epoch: int = -1):
        if not isinstance(step_offset, int) or step_offset < 0:
            raise ValueError(f"step_offset must be a non-negative int, got {step_offset!r}")
        if LambdaLR is None:
            raise ImportError("torch is required for ConstantOffsetLR")
        self.step_offset = step_offset
        super().__init__(optimizer, lambda s: offset_multiplier(s, self.step_offset, lambda t: 1.0), last_epoch)


if __name__ == "__main__":  # self-check: python3 lr_schedules.py
    p = dict(warmup_steps=50, total_steps=1650, num_cycles=4, min_lr_ratio=0.01)
    f = lambda s: cosine_restarts_warmup_min_lr(s, **p)  # noqa: E731
    assert f(0) == 0.0 and abs(f(50) - 1.0) < 1e-9
    for end in (450, 850, 1250, 1650):  # index end-1 is the near-minimum update behind the save at `end`
        assert f(end - 1) < 0.0105, (end, f(end - 1))
        assert f(end - 1) >= 0.01
    for start in (450, 850, 1250):  # restart back to peak
        assert abs(f(start) - 1.0) < 1e-9, (start, f(start))
    mean = sum(f(s) for s in range(1650)) / 1650
    print(f"ok; minima {[round(f(e - 1), 5) for e in (450, 850, 1250, 1650)]}; mean multiplier {mean:.4f}")
