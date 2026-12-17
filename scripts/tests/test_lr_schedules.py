"""Unit tests for scripts/lr_schedules.py (stdlib unittest; torch/transformers tests skip when absent).

Run: python3 -m unittest discover -s scripts/tests -v
(on the training host, with musubi's venv python, the torch and transformers cases run too)
"""
import ast
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import lr_schedules as L  # noqa: E402

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False
try:
    from transformers.optimization import get_cosine_with_hard_restarts_schedule_with_warmup
    HAVE_TF = HAVE_TORCH
except Exception:
    HAVE_TF = False

P = dict(warmup_steps=50, total_steps=1650, num_cycles=4, min_lr_ratio=0.01)


def f(step, **kw):
    return L.cosine_restarts_warmup_min_lr(step, **{**P, **kw})


def hf_hard_restarts(step, warmup_steps, total_steps, num_cycles):
    """transformers' hard-restarts lambda, re-stated (floor 0)."""
    if step < warmup_steps:
        return float(step) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    if progress >= 1.0:
        return 0.0
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * ((float(num_cycles) * progress) % 1.0))))


class TestMultiplier(unittest.TestCase):
    def test_warmup_is_linear_from_zero_to_peak(self):
        self.assertEqual(f(0), 0.0)
        self.assertAlmostEqual(f(25), 0.5)
        self.assertAlmostEqual(f(50), 1.0)

    def test_cycle_ends_are_near_floor_and_never_below(self):
        for end in (450, 850, 1250, 1650):
            self.assertGreaterEqual(f(end - 1), 0.01)
            self.assertLess(f(end - 1), 0.0105)

    def test_restarts_return_to_peak(self):
        for start in (50, 450, 850, 1250):
            self.assertAlmostEqual(f(start), 1.0)

    def test_monotonic_decay_within_each_cycle(self):
        for start in (50, 450, 850, 1250):
            vals = [f(s) for s in range(start, start + 400)]
            self.assertTrue(all(a >= b for a, b in zip(vals, vals[1:])))

    def test_floor_everywhere_after_warmup(self):
        self.assertTrue(all(f(s) >= 0.01 - 1e-12 for s in range(50, 1700)))
        self.assertEqual(f(1650), 0.01)
        self.assertEqual(f(5000), 0.01)

    def test_zero_floor_matches_transformers_formula(self):
        for s in range(0, 1660, 7):
            self.assertAlmostEqual(f(s, min_lr_ratio=0.0), hf_hard_restarts(s, 50, 1650, 4), places=12)

    def test_mean_multiplier_matches_closed_form(self):
        # mean over the cycles of floor + (1-floor)*0.5*(1+cos) is floor + (1-floor)/2
        # (discrete: each 400-step cycle includes its peak but not its end, a +0.5/400 bias)
        mean = sum(f(s) for s in range(50, 1650)) / 1600
        self.assertAlmostEqual(mean, 0.01 + 0.99 / 2 + 0.99 * 0.5 / 400, places=4)

    def test_floor_scales_with_ratio(self):
        self.assertAlmostEqual(f(449, min_lr_ratio=0.1), 0.1 + 0.9 * f(449, min_lr_ratio=0.0), places=12)


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class TestScheduler(unittest.TestCase):
    def _lrs(self, peak=1.2e-4, n=1650, **kw):
        import torch
        p = torch.nn.Parameter(torch.zeros(1))
        opt = torch.optim.SGD([p], lr=peak)
        sch = L.CosineRestartsWarmupMinLR(opt, **{**P, **kw})
        out = []
        for _ in range(n):
            out.append(opt.param_groups[0]["lr"])
            opt.step()
            sch.step()
        return out, sch

    def test_lr_sequence_matches_multiplier(self):
        lrs, _ = self._lrs()
        for s in (0, 10, 50, 449, 450, 849, 1649):
            self.assertAlmostEqual(lrs[s], 1.2e-4 * f(s), places=15)

    def test_total_lr(self):
        lrs, _ = self._lrs()
        self.assertAlmostEqual(sum(lrs), 0.1001, places=3)

    def test_get_last_lr_tracks_schedule(self):
        lrs, sch = self._lrs(n=450)
        self.assertAlmostEqual(sch.get_last_lr()[0], 1.2e-4 * f(450), places=15)

    def test_musubi_style_kwargs(self):
        # musubi parses --lr_scheduler_args with ast.literal_eval
        kw = {k: ast.literal_eval(v) for k, v in (a.split("=") for a in
              "warmup_steps=50 total_steps=1650 num_cycles=4 min_lr_ratio=0.01".split())}
        import torch
        opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1e-4)
        L.CosineRestartsWarmupMinLR(opt, **kw)

    def test_rejects_bad_arguments(self):
        import torch
        opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1e-4)
        for bad in (dict(total_steps=50), dict(num_cycles=0), dict(min_lr_ratio=1.01),
                    dict(min_lr_ratio=-0.1), dict(warmup_steps=50.0)):
            with self.assertRaises(ValueError, msg=str(bad)):
                L.CosineRestartsWarmupMinLR(opt, **{**P, **bad})

    @unittest.skipUnless(HAVE_TF, "transformers not installed")
    def test_zero_floor_matches_transformers_scheduler(self):
        import torch
        o1 = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=2e-4)
        o2 = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=2e-4)
        a = L.CosineRestartsWarmupMinLR(o1, warmup_steps=50, total_steps=1650, num_cycles=4, min_lr_ratio=0.0)
        b = get_cosine_with_hard_restarts_schedule_with_warmup(o2, 50, 1650, 4)
        for _ in range(1650):
            self.assertAlmostEqual(o1.param_groups[0]["lr"], o2.param_groups[0]["lr"], places=15)
            o1.step(); o2.step(); a.step(); b.step()


if __name__ == "__main__":
    unittest.main()
