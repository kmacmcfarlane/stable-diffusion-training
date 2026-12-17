"""Unit tests for sdtrain (stdlib unittest + PyYAML): layered merge, naming, schedule validation, supported-key
refusals, the ai-toolkit render of r17/r18 (snapshot with placeholders), the launch gate for an ai-toolkit
card, and the ai-toolkit entry script's bookkeeping. The musubi goldens (r14/r16) are in
scripts/tests/test_render_run.py.

Run: python3 -m unittest discover -s sdtrain/tests -v
(on the training host with ai-toolkit's venv python, the torch cases run too)
"""
import copy
import math
import os
import random
import subprocess
import sys
import tempfile
import types
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from sdtrain.backends import ai_toolkit_entry as E  # noqa: E402
from sdtrain.core import lr_schedules as L  # noqa: E402
from sdtrain.core import timesteps as T  # noqa: E402
from sdtrain.core.card import CardError, card_layers, deep_merge, load_card, unsupported_keys  # noqa: E402
from sdtrain.core.diff import diff  # noqa: E402
from sdtrain.core.render import artifacts, launch_command, params_table, validate  # noqa: E402
from sdtrain.core.schedules import schedule_minima  # noqa: E402

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

PROJECT = os.path.join(REPO, "configs", "projects", "psyart")
SERIES46 = os.path.join(PROJECT, "ideogram46", "2026-12-16-ideogram46-first-run")
CARDS = {"r14": os.path.join(PROJECT, "ideogram4", "2026-12-14-cos4-floor-lr-dial", "r14.yaml"),
         "r16": os.path.join(PROJECT, "ideogram4", "2026-12-15-keeper-reseed-r16", "r16.yaml"),
         "r17": os.path.join(SERIES46, "r17.yaml"), "r18": os.path.join(SERIES46, "r18.yaml"),
         "r19": os.path.join(PROJECT, "ideogram46", "2026-12-17-ideogram46-lr-timesteps", "withdrawn-r19.yaml"),
         "r19arc": os.path.join(PROJECT, "ideogram46", "2026-12-17-ideogram46-arc", "r19.yaml")}
R18 = "r18-i46-cos4f-lr1e-4-seed7-1456-adapter-ds-v0.3"
R19 = "r19-i46-cos4f-lr2e-4-seed7-1456-tsoff-adapter-ds-v0.3"
R17 = "r17-i46-smoke-cos1f-lr1e-4-seed7-1456-adapter-ds-v0.3"

R18_CMD = (
    "systemd-run --user --unit=i46-r18 --collect --working-directory=<ai_toolkit> --setenv=PYTHONUNBUFFERED=1 "
    "--setenv=WANDB_BASE_URL=<wandb_base_url> --setenv=SEED=7 <ai_toolkit>/venv/bin/python "
    "<sdtrain_repo>/sdtrain/backends/ai_toolkit_entry.py --run-dir <i46_runs>/" + R18 + " --refuse-if-active "
    "<gpu_guard_unit> <i46_runs>/" + R18 + "/job.yaml"
)

R18_JOB = """\
# ai-toolkit job rendered by sdtrain from card psyart/ideogram46/2026-12-16-ideogram46-first-run/r18; do not edit, re-render.
# Run through sdtrain/backends/ai_toolkit_entry.py (registers sdtrain_cosine_restarts_warmup_min_lr and sdtrain_ideogram4_shift, logs grad/*);
# stock run.py refuses these names on purpose.
job: extension
config:
  name: r18-i46-cos4f-lr1e-4-seed7-1456-adapter-ds-v0.3
  process:
  - type: sd_trainer
    training_folder: <i46_loras>
    device: cuda:0
    training_seed: 7
    network:
      type: lora
      linear: 32
      linear_alpha: 32
      network_kwargs:
        ignore_if_contains:
        - adaln_modulation
    save:
      dtype: bf16
      save_every: 50
      max_step_saves_to_keep: 1000
    datasets:
    - folder_path: <i46_dataset>
      caption_ext: txt
      caption_dropout_rate: 0.0
      cache_latents_to_disk: true
      resolution:
      - 1456
      scale: 3.0
    train:
      batch_size: 1
      steps: 1651
      gradient_accumulation: 1
      train_unet: true
      train_text_encoder: false
      gradient_checkpointing: true
      noise_scheduler: flowmatch
      timestep_type: sdtrain_ideogram4_shift
      content_or_style: balanced
      optimizer: adamw8bit
      lr: 0.0001
      lr_scheduler: sdtrain_cosine_restarts_warmup_min_lr
      lr_scheduler_params:
        warmup_steps: 50
        total_steps: 1650
        num_cycles: 4
        min_lr_ratio: 0.01
        step_offset: 1
      max_grad_norm: 1.0
      dtype: bf16
      cache_text_embeddings: true
      disable_sampling: true
      skip_first_sample: true
    model:
      name_or_path: <i46_model>
      arch: ideogram4.6
      quantize: false
      quantize_te: false
      assistant_lora_path: ostris/ideogram_4_training_adapter/ideogram46_training_adapter_v1.safetensors
    logging:
      log_every: 1
      use_wandb: true
      project_name: ideogram4-psyart
      run_name: r18-i46-cos4f-lr1e-4-seed7-1456-adapter-ds-v0.3
meta:
  name: r18-i46-cos4f-lr1e-4-seed7-1456-adapter-ds-v0.3
  sdtrain_card: psyart/ideogram46/2026-12-16-ideogram46-first-run/r18
"""

# r17 = r18 with these lines changed (smoke: 40 steps, save every 20, warm-up 20 + one cycle of 20).
R17_JOB = R18_JOB.replace(R18, R17).replace("first-run/r18", "first-run/r17").replace(
    "save_every: 50", "save_every: 20").replace("steps: 1651", "steps: 41").replace(
    "warmup_steps: 50", "warmup_steps: 20").replace("total_steps: 1650", "total_steps: 40").replace(
    "num_cycles: 4", "num_cycles: 1")

MAPPING = {"ai_toolkit": "/srv/ai-toolkit", "sdtrain_repo": "/srv/sdtrain", "i46_model": "/srv/models/i46",
           "i46_dataset": "/srv/data/set", "i46_loras": "/srv/loras", "i46_runs": "/srv/runs46",
           "wandb_base_url": "http://localhost:8888", "gpu_guard_unit": "gpu-service", "dataset": "example-set"}


def card(run, **over):
    return deep_merge(load_card(CARDS[run]), over)


class MergeTests(unittest.TestCase):
    def test_layers_in_order(self):
        layers, place = card_layers(CARDS["r18"])
        rel = [os.path.relpath(p, REPO) for p in layers]
        self.assertEqual(rel, ["configs/families/ideogram46.yaml", "configs/projects/psyart/project.yaml",
                               "configs/projects/psyart/ideogram46/base.yaml",
                               "configs/projects/psyart/ideogram46/2026-12-16-ideogram46-first-run/r18.yaml"])
        self.assertEqual(place, {"project": "psyart", "family": "ideogram46",
                                 "series": "2026-12-16-ideogram46-first-run"})

    def test_each_layer_contributes_and_later_wins(self):
        c = load_card(CARDS["r18"])
        self.assertEqual(c["rank"], 32)                                  # family
        self.assertEqual(c["wandb"]["project"], "ideogram4-psyart")      # project
        self.assertEqual(c["dataset"]["folder"], "<i46_dataset>")        # project/family base
        self.assertEqual(c["dataset"]["version"], "v0.3")                # project, merged key by key
        self.assertEqual(c["ai_toolkit"]["refuse_if_active"], ["<gpu_guard_unit>"])  # base replaces the list
        self.assertEqual(c["ai_toolkit"]["arch"], "ideogram4.6")         # family, merged under the base
        self.assertEqual(c["res"], 1456)                                 # run over family 1024
        self.assertEqual((c["family"], c["series"]), ("ideogram46", "2026-12-16-ideogram46-first-run"))

    def test_card_outside_projects_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "a", "b", "r01.yaml")
            os.makedirs(os.path.dirname(path))
            open(path, "w").close()
            with self.assertRaisesRegex(CardError, "configs/projects/<project>/<family>/<series>"):
                load_card(path)

    def test_family_folder_must_match_declared_family(self):
        with tempfile.TemporaryDirectory() as tmp:
            for rel, text in (("families/ideogram46.yaml", "family: ideogram46\n"),
                              ("projects/p/project.yaml", "family: ideogram4\n"),
                              ("projects/p/ideogram46/s/r01.yaml", "name: r01\n")):
                os.makedirs(os.path.dirname(os.path.join(tmp, rel)), exist_ok=True)
                with open(os.path.join(tmp, rel), "w") as fh:
                    fh.write(text)
            with self.assertRaisesRegex(CardError, "differs from its folder"):
                load_card(os.path.join(tmp, "projects/p/ideogram46/s/r01.yaml"))

    def test_merge_does_not_mutate(self):
        base = {"a": {"b": 1}, "l": [1]}
        before = copy.deepcopy(base)
        self.assertEqual(deep_merge(base, {"a": {"c": 2}, "l": [2]}), {"a": {"b": 1, "c": 2}, "l": [2]})
        self.assertEqual(base, before)

    def test_unsupported_keys_spec(self):
        spec = {"a": None, "b": {"x", "y"}, "c": {"d": {"e"}}}
        self.assertEqual(unsupported_keys({"a": {"z": 1}, "b": {"x": 1, "q": 2}, "c": {"d": {"f": 1}}, "z": 0},
                                          spec), ["b.q", "c.d.f", "z"])


class NamingAndScheduleTests(unittest.TestCase):
    def test_cards_validate(self):
        for run in CARDS:
            with self.subTest(run=run):
                validate(card(run))

    def test_minima_on_the_save_grid(self):
        self.assertEqual(schedule_minima(card("r18")), [450, 850, 1250, 1650])
        self.assertEqual(schedule_minima(card("r17")), [40])
        with self.assertRaisesRegex(CardError, "off the save grid"):
            validate(card("r18", save_every=100))
        with self.assertRaisesRegex(CardError, r"steps 1600 != warm-up 50 \+ 4 cycles x 400 = 1650"):
            validate(card("r18", steps=1600))

    def test_i46_names(self):
        for bad, why in ((R18.replace("-i46-", "-phrase1-"), "model tag 'i46'"),
                         (R18.replace("-adapter", ""), "-adapter"),
                         (R18.replace("-ds-v0.3", ""), "-ds-v0.3"),
                         (R18.replace("cos4f", "cos4"), "-cos4f-"),
                         (R18.replace("-1456", ""), "-1456")):
            with self.subTest(bad=bad), self.assertRaisesRegex(CardError, why):
                validate(card("r18", name=bad))
        off = card("r18", adapter=False)
        with self.assertRaisesRegex(CardError, "-noadapter"):
            validate(off)
        validate(card("r18", adapter=False, name=R18.replace("-adapter", "-noadapter")))

    def test_timestep_tag(self):
        """ideogram46_official needs -tsoff; the default (ideogram4_shift) must not carry it."""
        with self.assertRaisesRegex(CardError, "does not carry -tsoff"):
            validate(card("r19", name=R19.replace("-tsoff", "")))
        with self.assertRaisesRegex(CardError, "carries -tsoff but timesteps is ideogram4_shift"):
            validate(card("r19", timesteps="ideogram4_shift"))
        validate(card("r19", timesteps="ideogram4_shift", name=R19.replace("-tsoff", "")))


class RefusalTests(unittest.TestCase):
    def assertRefused(self, c, why):
        with self.assertRaisesRegex(CardError, why):
            validate(c)

    def test_keys_another_backend_owns_are_refused(self):
        self.assertRefused(card("r18", trainer_grids={"grid_every": 1}), "not supported by family ideogram46.*"
                                                                          "trainer_grids")
        self.assertRefused(card("r18", logging=["--log_grad_metrics"]), "logging")
        self.assertRefused(card("r18", extra_args=["--foo"]), "extra_args")
        self.assertRefused(card("r16", adapter=True), "not supported by family ideogram4.*adapter")
        self.assertRefused(card("r16", dataset={"folder": "x"}), "dataset.folder")
        self.assertRefused(card("r18", ai_toolkit={"sample_every": 5}), "ai_toolkit.sample_every")

    def test_values_ai_toolkit_cannot_express(self):
        self.assertRefused(card("r18", alpha=16), "forces alpha = rank")
        self.assertRefused(card("r18", timesteps="default"), "not an ai-toolkit timestep_type")
        self.assertRefused(card("r18", timestep_bias="painterly"), "timestep_bias")
        self.assertRefused(card("r18", base_precision="fp8"), "base_precision")
        self.assertRefused(card("r18", caption_dropout=0.1, cache_text_embeddings=True), "skips caption dropout")
        self.assertRefused(card("r18", grad_clip=0), "grad_clip must be > 0")
        self.assertRefused(card("r18", optimizer="lion"), "not wired for ai-toolkit")
        self.assertRefused(card("r18", adapter="yes"), "adapter must be true or false")

    def test_caption_dropout_without_cache_is_fine(self):
        validate(card("r18", caption_dropout=0.05, cache_text_embeddings=False))

    def test_parity_settings_refusals(self):
        self.assertRefused(card("r18", timestep_bias="style"), "ideogram4_shift draws t itself")
        self.assertRefused(card("r18", ai_toolkit={"arch": "flux"}), "defined for Ideogram 4 latents")
        self.assertRefused(card("r18", dataset={"scale": 0}), "dataset.scale must be a number > 0")
        self.assertRefused(card("r18", exclude_layers="adaln_modulation"), "exclude_layers must be a list")
        self.assertRefused(card("r16", exclude_layers=["x"]), "not supported by family ideogram4.*exclude_layers")
        validate(card("r18", timesteps="linear", timestep_bias="style"))  # ai-toolkit's own stay selectable


class AiToolkitRenderTests(unittest.TestCase):
    def test_r18_job_snapshot(self):
        self.assertEqual(artifacts(card("r18"))["job"], R18_JOB)

    def test_r17_job_snapshot(self):
        self.assertEqual(artifacts(card("r17"))["job"], R17_JOB)

    def test_r19_is_r18_with_lr_and_timesteps(self):
        want = R18_JOB.replace(R18, R19).replace("2026-12-16-ideogram46-first-run/r18",
                                                 "2026-12-17-ideogram46-lr-timesteps/r19").replace(
            "sdtrain_ideogram4_shift", "sdtrain_ideogram46_official").replace("lr: 0.0001\n", "lr: 0.0002\n")
        self.assertEqual(artifacts(card("r19"))["job"], want)
        self.assertIn("| **Timestep sampling** | ideogram46_official (Ideogram 4.6 official recipe), balanced |",
                      params_table(card("r19")))
        self.assertIn("| **LR (peak)** | 2e-4 |", params_table(card("r19")))

    def test_r18_launch_command(self):
        self.assertEqual(launch_command(card("r18")), R18_CMD)

    def test_resolved_job_and_command(self):
        job = artifacts(card("r18"), MAPPING)["job"]
        self.assertIn("folder_path: /srv/data/set\n", job)
        self.assertIn("name_or_path: /srv/models/i46\n", job)
        self.assertNotIn("<", job.split("\n", 3)[3])
        cmd = launch_command(card("r18"), MAPPING)
        self.assertTrue(cmd.startswith("systemd-run --user --unit=i46-r18 --collect "
                                       "--working-directory=/srv/ai-toolkit "), cmd)
        self.assertIn(" /srv/ai-toolkit/venv/bin/python /srv/sdtrain/sdtrain/backends/ai_toolkit_entry.py ", cmd)

    def test_adapter_off_and_constant_schedule(self):
        c = card("r18", adapter=False, name=R18.replace("-adapter", "-noadapter").replace("cos4f-", ""),
                 schedule={"type": "constant"}, warmup=0)
        job = artifacts(c)["job"]
        self.assertNotIn("assistant_lora_path", job)
        self.assertIn("lr_scheduler: sdtrain_constant\n      lr_scheduler_params:\n        step_offset: 1\n", job)
        self.assertIn("| **Training adapter** | off |", params_table(c))

    def test_parity_defaults_render(self):
        """musubi parity on 4.6: bucket upscaling, adaln_modulation excluded, ideogram4_shift, cached text."""
        table = params_table(card("r18"))
        for row in ("| Timestep sampling | ideogram4_shift (musubi parity), balanced |",
                    "| Resolution scale | 3 |",
                    "| LoRA layers | all linear layers of the DiT blocks except adaln_modulation |",
                    "| Text embeddings | cached |",
                    "Unchanged from r14-phrase1-cos4f-lr1.2e-4-seed7-1456: grad clip 1.0, bf16 LoRA weights."):
            self.assertIn(row, table)
        plain = card("r18", timesteps="linear", exclude_layers=[], cache_text_embeddings=False,
                     dataset={"scale": 1.0})
        job, table = artifacts(plain)["job"], params_table(plain)
        self.assertIn("timestep_type: linear\n", job)
        self.assertNotIn("network_kwargs", job)
        self.assertIn("scale: 1.0\n", job)
        self.assertIn("registers sdtrain_cosine_restarts_warmup_min_lr, logs", job)
        self.assertIn("| Timestep sampling | linear, balanced |", table)
        self.assertIn("| LoRA layers | all linear layers of the DiT blocks |", table)
        self.assertIn("| Text embeddings | live encoder |", table)

    def test_convrot8_precision(self):
        job = artifacts(card("r18", base_precision="convrot8"))["job"]
        self.assertIn("quantize: true\n      qtype: convrot8\n      quantize_te: true\n      qtype_te: convrot8\n",
                      job)


class AiToolkitDiffTests(unittest.TestCase):
    def frozen(self, c, mapping):
        table = params_table(c, mapping)
        return (f"**Training card — `{c['name']}` · run 1 of 1 · proposed**\n\n{table}\n\n"
                f"Launch: `{launch_command(c, mapping)}`\n")

    def test_matching_card_passes_and_adapter_change_blocks(self):
        c = card("r18")
        text = self.frozen(c, MAPPING)
        self.assertEqual(diff(c, text, MAPPING)[0], [])
        flipped = text.replace("| **Training adapter** | on |", "| **Training adapter** | off |")
        self.assertNotEqual(flipped, text)
        diffs, _ = diff(c, flipped, MAPPING)
        self.assertTrue(any(d.startswith("Training adapter: adapter card off != rendered on") for d in diffs), diffs)

    def test_r19_card_matches_and_timestep_change_blocks(self):
        c = card("r19")
        text = self.frozen(c, MAPPING)
        self.assertEqual(diff(c, text, MAPPING)[0], [])
        swapped = text.replace("ideogram46_official (Ideogram 4.6 official recipe)", "ideogram4_shift (musubi parity)")
        self.assertNotEqual(swapped, text)
        self.assertTrue(any("Timestep sampling" in d for d in diff(c, swapped, MAPPING)[0]))

    def test_parity_rows_are_checked(self):
        c = card("r18")
        text = self.frozen(c, MAPPING)
        for old, new, want in (("| Resolution scale | 3 |", "| Resolution scale | 1 |", "Resolution scale"),
                               ("except adaln_modulation |", "|", "LoRA layers"),
                               ("| Text embeddings | cached |", "| Text embeddings | live encoder |",
                                "Text embeddings"),
                               ("ideogram4_shift (musubi parity), balanced", "linear, balanced",
                                "Timestep sampling")):
            changed = text.replace(old, new)
            self.assertNotEqual(changed, text, old)
            diffs, _ = diff(c, changed, MAPPING)
            self.assertTrue(any(d.startswith(want) for d in diffs), (want, diffs))

    def test_launch_line_change_blocks(self):
        c = card("r18")
        text = self.frozen(c, MAPPING).replace("--setenv=SEED=7", "--setenv=SEED=8")
        diffs, _ = diff(c, text, MAPPING)
        self.assertEqual(len(diffs), 1, diffs)
        self.assertIn("launch command differs", diffs[0])


class ScheduleOffsetTests(unittest.TestCase):
    P = dict(warmup_steps=50, total_steps=1650, num_cycles=4, min_lr_ratio=0.01)

    def f(self, s):
        return L.cosine_restarts_warmup_min_lr(s, **self.P)

    def test_offset_delays_the_schedule(self):
        g = lambda s: L.offset_multiplier(s, 1, self.f)  # noqa: E731
        self.assertEqual(g(0), 0.0)
        for s in (1, 2, 51, 450, 451, 1650):
            self.assertEqual(g(s), self.f(s - 1))

    def test_ai_toolkit_save_n_holds_musubis_first_n_updates(self):
        # ai-toolkit trains index 0..N before its step-N save; musubi trains index 0..N-1 before its step-N save.
        g = lambda s: L.offset_multiplier(s, 1, self.f)  # noqa: E731
        for n in (50, 450, 850, 1250, 1650):
            ai = [g(s) for s in range(n + 1)]
            mu = [self.f(s) for s in range(n)]
            self.assertEqual(ai, [0.0] + mu)
            self.assertLess(ai[-1], 0.0105 if n in (450, 850, 1250, 1650) else 2)  # minima saves end at the floor

    @unittest.skipUnless(HAVE_TORCH, "torch not installed")
    def test_scheduler_classes_with_offset(self):
        import torch
        opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1e-4)
        sch = L.CosineRestartsWarmupMinLR(opt, step_offset=1, **self.P)
        lrs = []
        for _ in range(452):
            lrs.append(opt.param_groups[0]["lr"])
            opt.step()
            sch.step()
        self.assertEqual(lrs[0], 0.0)
        self.assertAlmostEqual(lrs[450], 1e-4 * self.f(449), places=15)
        self.assertAlmostEqual(lrs[451], 1e-4, places=15)
        opt2 = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1e-4)
        c = L.ConstantOffsetLR(opt2, step_offset=1)
        self.assertEqual(opt2.param_groups[0]["lr"], 0.0)
        opt2.step()
        c.step()
        self.assertEqual(opt2.param_groups[0]["lr"], 1e-4)


class TimestepTests(unittest.TestCase):
    """musubi's ideogram4_shift (training/timesteps.py): logit(t) ~ N(0.5·ln(pixels/512²), 1.5²)."""
    PX_1456 = T.pixels_for_grid(91, 91)  # a 1456² image = 91×91 tokens of 16 px

    def test_exact_shares_at_1456(self):
        self.assertEqual(self.PX_1456, 1456 * 1456)
        self.assertAlmostEqual(T.mean_for_pixels(self.PX_1456), math.log(1456 / 512), places=12)
        self.assertAlmostEqual(T.share(self.PX_1456, above=0.5), 0.757, delta=0.002)
        self.assertAlmostEqual(T.share(self.PX_1456, below=0.2), 0.0525, delta=0.002)
        self.assertAlmostEqual(T.share(512 * 512, above=0.5), 0.5, places=12)  # 512² is the centre

    def test_sampled_shares_at_1456(self):
        rng = random.Random(7)
        ts = [T.t_from_uniform(rng.random(), self.PX_1456) for _ in range(200_000)]
        self.assertAlmostEqual(sum(t > 0.5 for t in ts) / len(ts), 0.76, delta=0.01)
        self.assertAlmostEqual(sum(t < 0.2 for t in ts) / len(ts), 0.05, delta=0.005)
        self.assertGreaterEqual(min(ts), T.LO)
        self.assertLessEqual(max(ts), T.HI)

    def test_musubi_reference_values(self):
        # musubi tests/test_ideogram4_timesteps.py: u = 0.5 at a 32×32 grid gives sigmoid(0) = 0.5; at 64×64
        # sigmoid(ln 2) = 2/3; clamp bounds from t_min / t_max.
        self.assertAlmostEqual(T.t_from_uniform(0.5, T.pixels_for_grid(32, 32)), 0.5, places=9)
        self.assertAlmostEqual(T.t_from_uniform(0.5, T.pixels_for_grid(64, 64)), 2 / 3, places=9)
        self.assertAlmostEqual(T.t_from_uniform(0.0, T.pixels_for_grid(32, 32)), T.LO, places=12)
        self.assertAlmostEqual(T.t_from_uniform(1.0, T.pixels_for_grid(256, 256)), T.HI, places=12)
        self.assertGreater(T.t_from_uniform(0.0, self.PX_1456), T.LO)  # u is clamped to 1e-7 first

    @unittest.skipUnless(HAVE_TORCH, "needs torch (run on the training host with ai-toolkit's venv)")
    def test_torch_matches_scalar(self):
        import torch

        u = torch.rand(1000, dtype=torch.float64)
        got = T.torch_t(u, self.PX_1456)
        want = torch.tensor([T.t_from_uniform(x, self.PX_1456) for x in u.tolist()], dtype=torch.float64)
        self.assertTrue(torch.allclose(got, want, atol=1e-9))


class OfficialTimestepTests(unittest.TestCase):
    """Ideogram 4.6's official LoRA recipe (examples/lora_training/train_lora.sh --logit_mean 1.0 --logit_std 1.0;
    diffusers train_dreambooth_lora_ideogram4_6.py: sigma = sigmoid(N(1.0 + 0.5·ln(pixels/512²), 1.0)), no clamp)."""
    D = T.DISTS["ideogram46_official"]
    PX_1456 = T.pixels_for_grid(91, 91)

    def test_exact_shares(self):
        self.assertAlmostEqual(self.D.mean(self.PX_1456), 1.0 + math.log(1456 / 512), places=12)
        self.assertAlmostEqual(self.D.share(self.PX_1456, above=0.5), 0.9796, delta=0.0005)
        self.assertAlmostEqual(self.D.share(self.PX_1456, below=0.2), 0.0003, delta=0.0001)
        # 1024²: the kb's ~95% / ~0.1% (kb/notes/models/ideogram-4-6.md § Timestep weighting)
        self.assertAlmostEqual(self.D.share(1024 * 1024, above=0.5), 0.9548, delta=0.0005)
        self.assertAlmostEqual(self.D.share(1024 * 1024, below=0.2), 0.0010, delta=0.0001)
        self.assertAlmostEqual(self.D.share(512 * 512, above=sigmoid(1.0)), 0.5, places=12)  # median at 512²

    def test_sampled_shares_at_1456(self):
        rng = random.Random(7)
        ts = [self.D.t_from_uniform(rng.random(), self.PX_1456) for _ in range(200_000)]
        self.assertAlmostEqual(sum(t > 0.5 for t in ts) / len(ts), 0.98, delta=0.003)
        self.assertLess(sum(t < 0.2 for t in ts) / len(ts), 0.001)
        self.assertTrue(all(0.0 < t < 1.0 for t in ts))

    def test_no_clamp_and_musubi_unchanged(self):
        self.assertEqual((self.D.lo, self.D.hi), (0.0, 1.0))
        self.assertIs(T.DISTS["ideogram4_shift"], T.IDEOGRAM4_SHIFT)
        self.assertEqual((T.IDEOGRAM4_SHIFT.base_mean, T.IDEOGRAM4_SHIFT.std), (0.0, 1.5))
        self.assertAlmostEqual(self.D.t_from_uniform(0.5, 512 * 512), sigmoid(1.0), places=9)

    def test_entry_registers_every_dist(self):
        self.assertEqual(set(E.TIMESTEP_TYPES), {f"sdtrain_{k}" for k in T.DISTS})

    @unittest.skipUnless(HAVE_TORCH, "needs torch (run on the training host with ai-toolkit's venv)")
    def test_torch_matches_scalar(self):
        import torch

        u = torch.rand(1000, dtype=torch.float64)
        got = self.D.torch_t(u, self.PX_1456)
        want = torch.tensor([self.D.t_from_uniform(x, self.PX_1456) for x in u.tolist()], dtype=torch.float64)
        self.assertTrue(torch.allclose(got, want, atol=1e-9))


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


class EntryTests(unittest.TestCase):
    def test_scheduler_registration_delegates_other_names(self):
        calls = []
        fake = types.ModuleType("toolkit.scheduler")
        fake.get_lr_scheduler = lambda name, optimizer, **kw: calls.append((name, kw)) or "theirs"
        pkg = types.ModuleType("toolkit")
        pkg.scheduler = fake
        proc = types.ModuleType("jobs.process.BaseSDTrainProcess")
        saved = {k: sys.modules.get(k) for k in ("toolkit", "toolkit.scheduler", "jobs.process.BaseSDTrainProcess")}
        sys.modules.update({"toolkit": pkg, "toolkit.scheduler": fake, "jobs.process.BaseSDTrainProcess": proc})
        try:
            E.register_schedulers()
            self.assertIs(proc.get_lr_scheduler, fake.get_lr_scheduler)
            self.assertEqual(fake.get_lr_scheduler("cosine", None, total_iters=5), "theirs")
            self.assertEqual(calls, [("cosine", {"total_iters": 5})])
            if not HAVE_TORCH:
                with self.assertRaises(ImportError):  # our name reaches our class (which needs torch)
                    fake.get_lr_scheduler("sdtrain_constant", None, step_offset=1, total_iters=5)
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    def _run_entry(self, tmp, run_dir_name, env_extra=None):
        jobs = os.path.join(tmp, "runs", run_dir_name)
        os.makedirs(jobs)
        job = os.path.join(jobs, "job.yaml")
        with open(job, "w") as fh:
            fh.write(R18_JOB.replace("<i46_loras>", os.path.join(tmp, "loras")))
        env = {k: v for k, v in os.environ.items() if not k.startswith("WANDB_")}
        env.update(HOME=tmp, **(env_extra or {}))
        rc = subprocess.run([sys.executable, os.path.join(REPO, "sdtrain", "backends", "ai_toolkit_entry.py"),
                             "--run-dir", jobs, job], cwd=tmp, env=env, capture_output=True, text=True).returncode
        with open(os.path.join(jobs, "run.log")) as fh:
            return rc, fh.read(), jobs

    def test_run_dir_must_match_job_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc, log, jobs = self._run_entry(tmp, "r18-something-else")
            self.assertEqual(rc, 2)
            self.assertIn("is not named after the job", log)
            self.assertIn("FAILED", log)
            self.assertTrue(os.path.exists(os.path.join(jobs, "FAILED")))

    def test_no_wandb_credential_fails_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc, log, jobs = self._run_entry(tmp, R18, {"WANDB_BASE_URL": "http://localhost:8888"})
            self.assertEqual(rc, 7)
            self.assertIn("=== ", log)
            self.assertIn(f"start {R18}", log)
            self.assertIn("no W&B credential", log)
            self.assertTrue(os.path.exists(os.path.join(jobs, "FAILED")))
            self.assertFalse(os.path.exists(os.path.join(jobs, "DONE")))

    FAKE_TOOLKIT = {
        "toolkit/__init__.py": "",
        "toolkit/scheduler.py": "def get_lr_scheduler(name, optimizer, **kw):\n    return name\n",
        "toolkit/samplers/__init__.py": "",
        "toolkit/samplers/custom_flowmatch_sampler.py": (
            "class CustomFlowMatchEulerDiscreteScheduler:\n"
            "    def set_train_timesteps(self, num_timesteps, device, timestep_type='linear', latents=None,\n"
            "                            patch_size=1):\n"
            "        return 'theirs'\n"),
        "accelerate.py": "class Accelerator:\n    def clip_grad_norm_(self, parameters, max_norm, norm_type=2):\n"
                         "        return 0.0\n",
        "torch.py": "class Tensor:\n    pass\n",
        # run.py stands in for ai-toolkit's: reports whether our timestep patch is in place, writes the final LoRA
        "run.py": (
            "import os, sys, yaml\n"
            "import toolkit.samplers.custom_flowmatch_sampler as cfs\n"
            "S = cfs.CustomFlowMatchEulerDiscreteScheduler\n"
            "print('PATCHED', getattr(S.set_train_timesteps, 'sdtrain', False), S().set_train_timesteps(5, 'cpu'))\n"
            "job = yaml.safe_load(open(sys.argv[1]))\n"
            "name = job['config']['name']\n"
            "root = os.path.join(job['config']['process'][0]['training_folder'], name)\n"
            "os.makedirs(root, exist_ok=True)\n"
            "open(os.path.join(root, name + '.safetensors'), 'w').close()\n"),
    }

    def test_timestep_patch_is_applied_before_training_starts(self):
        with tempfile.TemporaryDirectory() as tmp:
            aitk = os.path.join(tmp, "ai-toolkit")
            for rel, text in self.FAKE_TOOLKIT.items():
                os.makedirs(os.path.dirname(os.path.join(aitk, rel)), exist_ok=True)
                with open(os.path.join(aitk, rel), "w") as fh:
                    fh.write(text)
            jobs = os.path.join(tmp, "runs", R18)
            os.makedirs(jobs)
            job = os.path.join(jobs, "job.yaml")
            with open(job, "w") as fh:
                fh.write(R18_JOB.replace("<i46_loras>", os.path.join(tmp, "loras")))
            env = {k: v for k, v in os.environ.items() if not k.startswith("WANDB_")}
            env.update(HOME=tmp, WANDB_API_KEY="x")
            rc = subprocess.run([sys.executable, os.path.join(REPO, "sdtrain", "backends", "ai_toolkit_entry.py"),
                                 "--run-dir", jobs, job], cwd=aitk, env=env, capture_output=True, text=True)
            with open(os.path.join(jobs, "run.log")) as fh:
                log = fh.read()
            self.assertEqual(rc.returncode, 0, log)
            self.assertIn("timestep_type sdtrain_ideogram4_shift: sdtrain sampling", log)
            self.assertIn("PATCHED True theirs\n", log)  # patched, and other types still reach ai-toolkit
            self.assertLess(log.index(f"train {R18}"), log.index("PATCHED"))
            self.assertTrue(os.path.exists(os.path.join(jobs, "DONE")))

    def test_wandb_key_from_netrc(self):
        with tempfile.TemporaryDirectory() as tmp:
            netrc = os.path.join(tmp, ".netrc")
            with open(netrc, "w") as fh:
                fh.write("machine localhost:8888 login user password k3y\n")
            os.chmod(netrc, 0o600)
            saved = {k: os.environ.get(k) for k in ("HOME", "WANDB_API_KEY", "WANDB_BASE_URL")}
            try:
                os.environ.pop("WANDB_API_KEY", None)
                os.environ.update(HOME=tmp, WANDB_BASE_URL="http://localhost:8888")
                self.assertTrue(E.wandb_key_from_netrc())
                self.assertEqual(os.environ["WANDB_API_KEY"], "k3y")
            finally:
                for k, v in saved.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v


if __name__ == "__main__":
    unittest.main()


class ConstantWarmupTests(unittest.TestCase):
    def test_constant_with_warmup_renders_as_flat_floor_schedule(self):
        from sdtrain.backends import ai_toolkit
        c = {"schedule": {"type": "constant"}, "warmup": 50, "steps": 3000}
        name, params = ai_toolkit.lr_scheduler(c)
        self.assertEqual(name, "sdtrain_cosine_restarts_warmup_min_lr")
        self.assertEqual(params["min_lr_ratio"], 1.0)
        self.assertEqual(params["num_cycles"], 1)
        from sdtrain.core.lr_schedules import cosine_restarts_warmup_min_lr as f
        self.assertAlmostEqual(f(25, 50, 3000, 1, 1.0), 0.5)
        for step in (50, 1000, 2999):
            self.assertAlmostEqual(f(step, 50, 3000, 1, 1.0), 1.0)


class ConstantWarmupClassTests(unittest.TestCase):
    def test_scheduler_class_accepts_floor_one(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        from sdtrain.core.lr_schedules import CosineRestartsWarmupMinLR
        opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1e-4)
        s = CosineRestartsWarmupMinLR(opt, warmup_steps=50, total_steps=3000, num_cycles=1, min_lr_ratio=1.0,
                                      step_offset=1)
        lrs = []
        for _ in range(3001):
            lrs.append(opt.param_groups[0]["lr"]); opt.step(); s.step()
        self.assertEqual(lrs[0], 0.0)
        self.assertAlmostEqual(lrs[60], 1e-4)
        self.assertAlmostEqual(lrs[3000], 1e-4)
