"""Unit tests for the pure parts of scripts/telemetry (stdlib unittest + numpy).

Run: python3 -m unittest discover -s scripts/tests -v
"""
import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from telemetry import keys as K  # noqa: E402
from telemetry import lora_stats as L  # noqa: E402
from telemetry import lowlevel as LL  # noqa: E402
from telemetry import pairing as P  # noqa: E402
from telemetry import textmetrics as T  # noqa: E402


def key(step="850", strength=1.0, cfg=7.0, prompt="p", seed=1, base=False):
    return dict(step="base" if base else step, strength=0.0 if base else strength, cfg=cfg, prompt=prompt,
                seed=seed, steps=20, width=1456, height=1456, is_base=base)


class TestKeys(unittest.TestCase):
    def test_parse_query(self):
        q = K.parse_query("cfg=1.0&prompt=animal-voice&seed=42&steps=20&strength_clip=0.00&strength_model=0.75")
        self.assertEqual(q["prompt"], "animal-voice")
        self.assertEqual(q["strength_model"], "0.75")

    def test_run_from_folder(self):
        self.assertEqual(K.run_from_folder("ideogram4_r14-a-1.2e-4_r14-a-1.2e-4"), "r14-a-1.2e-4")
        self.assertEqual(K.run_from_folder("ideogram4_odd"), "odd")

    def test_checkpoint_step(self):
        self.assertEqual(K.checkpoint_step("__base__.safetensors"), "base")
        self.assertEqual(K.checkpoint_step("r14-x-step00000850.safetensors"), 850)
        self.assertIsNone(K.checkpoint_step("r14-x.safetensors"))

    def test_render_key_strength_from_filename(self):
        side = {"checkpoint": "r1-step00000450.safetensors", "prompt_name": "p", "seed": 4, "cfg": 7,
                "steps": 20, "width": 2000, "height": 768}
        k = K.render_key(side, "cfg=7.0&prompt=p&seed=4&strength_model=1.25", "ignored")
        self.assertEqual((k["step"], k["strength"], k["cfg"], k["is_base"]), (450, 1.25, 7.0, False))

    def test_render_key_base(self):
        k = K.render_key({"checkpoint": "__base__.safetensors", "prompt_name": "p", "seed": 4, "cfg": 1},
                         "cfg=1.0&prompt=p&seed=4", "__base__.safetensors")
        self.assertTrue(k["is_base"])
        self.assertEqual((k["step"], k["strength"]), ("base", 0.0))
        k0 = K.render_key({"checkpoint": "r-step00000050.safetensors"}, "cfg=1&prompt=p&seed=1&strength_model=0.00", "")
        self.assertTrue(k0["is_base"])

    def test_pair_keys(self):
        a, b = key(seed=1), key(base=True, seed=1)
        self.assertEqual(K.base_pair_key(a), K.base_pair_key(b))
        self.assertNotEqual(K.base_pair_key(a), K.base_pair_key(key(base=True, seed=2)))
        self.assertNotEqual(K.base_pair_key(a), K.base_pair_key(key(base=True, cfg=1.0)))
        self.assertEqual(K.cell_key(key(seed=1)), K.cell_key(key(seed=2)))


class TestText(unittest.TestCase):
    def test_normalise(self):
        self.assertEqual(T.normalise("  Hello,  WORLD!! "), "hello world")

    def test_levenshtein(self):
        self.assertEqual(T.levenshtein("kitten", "sitting"), 3)
        self.assertEqual(T.levenshtein("", "abc"), 3)

    def test_cer_ned(self):
        self.assertEqual(T.cer("abcd", "abcd"), 0.0)
        self.assertAlmostEqual(T.cer("abxd", "abcd"), 0.25)
        self.assertAlmostEqual(T.cer("", "abcd"), 1.0)
        self.assertAlmostEqual(T.ned("ab", "abcd"), 0.5)
        self.assertEqual(T.ned("", ""), 0.0)
        self.assertTrue(math.isnan(T.cer("x", "")))

    def test_substring(self):
        self.assertEqual(T.substring_distance("title", "small text title more"), 0)
        self.assertEqual(T.substring_distance("title", "tltle"), 1)
        self.assertAlmostEqual(T.substring_cer("Big Title", "tiny words BIG TITLE"), 0.0)

    def test_targets(self):
        cap = {"compositional_deconstruction": {"elements": [
            {"type": "text", "bbox": [300, 100, 700, 900], "text": "Main"},
            {"type": "text", "bbox": [100, 300, 200, 700], "text": "Top"},
            {"type": "obj", "bbox": [0, 0, 1, 1]}]}}
        self.assertEqual(T.text_targets(cap), ["Top", "Main"])
        self.assertEqual(T.main_target(cap), "Main")


class TestLoraStats(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.B = rng.normal(size=(40, 4))
        self.A = rng.normal(size=(4, 30))
        self.s = 0.5
        self.D = self.s * self.B @ self.A

    def test_frob(self):
        self.assertAlmostEqual(L.frob_sq(self.B, self.A, self.s), float((self.D ** 2).sum()), places=8)

    def test_singular_values(self):
        sv = L.singular_values(self.B, self.A, self.s)
        ref = np.linalg.svd(self.D, compute_uv=False)[:4]
        np.testing.assert_allclose(np.sort(sv)[::-1], ref, rtol=1e-9)

    def test_inner(self):
        rng = np.random.default_rng(1)
        B2, A2 = rng.normal(size=(40, 4)), rng.normal(size=(4, 30))
        D2 = 2.0 * B2 @ A2
        self.assertAlmostEqual(L.inner(self.B, self.A, self.s, B2, A2, 2.0), float((self.D * D2).sum()), places=8)

    def test_rank_and_share(self):
        self.assertAlmostEqual(L.effective_rank(np.ones(4)), 4.0)
        self.assertAlmostEqual(L.effective_rank(np.array([1.0, 0, 0])), 1.0)
        self.assertAlmostEqual(L.top_share(np.array([2.0, 1.0, 1.0]), 1), 4 / 6)
        self.assertAlmostEqual(L.top_share(np.array([2.0, 1.0]), 5), 1.0)

    def test_group_and_save_stats(self):
        state = {"lora_unet_layers_0_attention_o.lora_down.weight": self.A.astype(np.float32),
                 "lora_unet_layers_0_attention_o.lora_up.weight": self.B.astype(np.float32),
                 "lora_unet_layers_0_attention_o.alpha": np.array(2.0, np.float32)}
        mods = L.group_modules(state)
        (B, A, s), = mods.values()
        self.assertAlmostEqual(s, 0.5)
        st = L.save_stats(mods)
        self.assertAlmostEqual(st["delta_norm"], float(np.linalg.norm(self.D)), places=4)
        self.assertTrue(math.isnan(st["cos_prev"]))
        st2 = L.save_stats(mods, prev=mods)
        self.assertAlmostEqual(st2["cos_prev"], 1.0, places=6)
        self.assertIn("norm_early_attn", st)

    def test_block_of(self):
        self.assertEqual(L.block_of("lora_unet_layers_0_attention_qkv", 30), "early_attn")
        self.assertEqual(L.block_of("lora_unet_layers_29_feed_forward_w2", 30), "late_mlp")
        self.assertEqual(L.block_of("lora_unet_layers_15_feed_forward_w1", 30), "mid_mlp")


class TestPairing(unittest.TestCase):
    def test_base_index_and_delta(self):
        ks = [key(base=True, seed=1), key(seed=1), key(seed=2), key(base=True, seed=2), key(seed=3)]
        bix = P.base_index(ks)
        self.assertEqual(bix, [None, 0, 3, None, None])
        d = P.paired_delta([1.0, 3.0, 5.0, 2.0, 9.0], bix)
        np.testing.assert_allclose(d[[1, 2]], [2.0, 3.0])
        self.assertTrue(np.isnan(d[[0, 3, 4]]).all())

    def test_cos_and_centroid(self):
        e = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
        c = P.cos_to_base(e, [None, 0, 0])
        np.testing.assert_allclose(c[1:], [0.0, 1 / np.sqrt(2)])
        ref = np.array([[1.0, 0.0], [0.0, 1.0]])
        np.testing.assert_allclose(P.centroid_cos(np.array([[1.0, 1.0]]), ref), [1.0])
        np.testing.assert_allclose(P.knn_mean(np.array([[1.0, 0.0]]), ref, k=1), [1.0])
        sim, ix = P.nn_max(np.array([[0.0, 1.0]]), [ref])
        self.assertEqual(ix[0], 1)

    def test_diversity(self):
        self.assertAlmostEqual(P.mean_pairwise_distance(np.array([[1.0, 0], [0, 1.0]])), 1.0)
        self.assertTrue(math.isnan(P.mean_pairwise_distance(np.array([[1.0, 0]]))))
        ks = [key(base=True, seed=1), key(base=True, seed=2), key(seed=1), key(seed=2)]
        e = np.array([[1.0, 0], [0, 1.0], [1.0, 0], [1.0, 0.1]])
        r = P.diversity_ratio(ks, e)
        self.assertTrue(np.isnan(r[:2]).all())
        self.assertAlmostEqual(r[2], (1 - 1 / np.sqrt(1.01)) / 1.0)


class TestLowLevel(unittest.TestCase):
    def test_saturation_and_clip(self):
        img = np.zeros((4, 4, 3), np.uint8)
        img[..., 0] = 255
        st = LL.stats(np.pad(img, ((0, 60), (0, 60), (0, 0))))
        self.assertGreater(st["sat_mean"], 0)
        grey = np.full((64, 64, 3), 128, np.uint8)
        g = LL.stats(grey)
        self.assertEqual(g["sat_mean"], 0.0)
        self.assertEqual(g["clip_hi"], 0.0)
        self.assertAlmostEqual(g["rms_contrast"], 0.0, places=6)
        self.assertAlmostEqual(g["colourfulness"], 0.0, places=6)

    def test_spectral_slope(self):
        n = 256
        rng = np.random.default_rng(0)
        fy, fx = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing="ij")
        f = np.hypot(fy, fx)
        f[0, 0] = 1
        amp = f ** -1.0  # power ~ f^-2
        noise = np.fft.ifft2(amp * np.exp(2j * np.pi * rng.random((n, n)))).real
        slope = LL.spectral_slope(noise)
        self.assertAlmostEqual(slope, -2.0, delta=0.3)
        white = rng.normal(size=(n, n))
        self.assertAlmostEqual(LL.spectral_slope(white), 0.0, delta=0.3)


if __name__ == "__main__":
    unittest.main()
