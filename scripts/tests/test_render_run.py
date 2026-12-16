"""Unit tests for scripts/render_run.py, the shim over sdtrain (stdlib unittest + PyYAML).
These are the musubi goldens: r14/r16 must render exactly as their plans launched them.

Run: python3 -m unittest discover -s scripts/tests -v

The r14 and r16 launch commands are copied from their plans, with the runs directory and the
private caption-recipe strings replaced by placeholders.
"""
import contextlib
import copy
import io
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import render_run as R  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CARDS = os.path.join(REPO, "configs", "projects", "psyart", "ideogram4")
RUNS = {"r14": os.path.join(CARDS, "2026-12-14-cos4-floor-lr-dial", "r14.yaml"),
        "r16": os.path.join(CARDS, "2026-12-15-keeper-reseed-r16", "r16.yaml")}

R14_CMD = (
    "systemd-run --user --unit=i4-r14 --collect --working-directory=<runs> --setenv=RES=1456 "
    "--setenv=SAVE_EVERY=50 --setenv=GRID_EVERY=100000000 \"--setenv=SEEDS=1 2 3\" "
    "--setenv=SEEDARGS=--per-prompt-seeds /bin/bash <runs>/run.sh r14-phrase1-cos4f-lr1.2e-4-seed7-1456 "
    "1.2e-4 1650 <aesthetics> <art_style> phrase --lr_scheduler_type lr_schedules.CosineRestartsWarmupMinLR "
    "--lr_scheduler_args warmup_steps=50 total_steps=1650 num_cycles=4 min_lr_ratio=0.01 --seed 7"
)
R16_CMD = (
    "systemd-run --user --unit=i4-r16 --collect --working-directory=<runs> --setenv=RES=1456 "
    "--setenv=SAVE_EVERY=50 --setenv=GRID_EVERY=100000000 \"--setenv=SEEDS=1 2 3\" "
    "--setenv=SEEDARGS=--per-prompt-seeds /bin/bash <runs>/run.sh r16-phrase1-cos4f-lr1.2e-4-seed42-1456-ds-v0.3 "
    "1.2e-4 1650 <aesthetics> <art_style> phrase --lr_scheduler_type lr_schedules.CosineRestartsWarmupMinLR "
    "--lr_scheduler_args warmup_steps=50 total_steps=1650 num_cycles=4 min_lr_ratio=0.01 --seed 42 "
    "--log_grad_metrics"
)

# Invented placeholder values (a stand-in for configs/local.yaml).
MAPPING = {"runs": "/srv/runs", "dataset": "example-set", "aesthetics": "soft light",
           "art_style": "ink wash, bold lines"}

# A frozen r16 card in the plan's shape (values as in the real plan; dataset and prompt strings invented).
R16_CARD = """\
# Plan: keeper recipe, second seed

**Training card — `r16-phrase1-cos4f-lr1.2e-4-seed42-1456-ds-v0.3` · run 1 of 1 · proposed**

- **Question:** does the keeper recipe give a usable final minimum again on a second seed?

| Param | Value | Notes |
|---|---|---|
| LR (peak) | 1.2e-4 | as r14 |
| Schedule | cosine with hard restarts, 4 cycles, floor 1% | `lr_schedules.CosineRestartsWarmupMinLR` |
| Warm-up | 50 steps | |
| Steps / epochs | 1650 / 7.3 | minima 450 / 850 / 1250 / 1650 |
| Captions | phrase, v3.2, 225 img (dataset example-set v0.3) | |
| Timestep sampling | trainer default | |
| Caption dropout | 0 | |
| Resolution | 1456 | |
| Batch (effective) | 1 | |
| Optimizer | AdamW 8-bit | |
| Rank / alpha | 32 / 32 | |
| **Seed** | **42** | **was 7** |
| Save cadence | every 50 | |
| **Logging** | **`--log_grad_metrics`** | **logging only** |

Unchanged from r14: all linear targets, bf16, grad clip 1.0, model file, trainer commit.

Launch: `systemd-run --user --unit=i4-r16 --collect --working-directory=<runs> --setenv=RES=1456 \
--setenv=SAVE_EVERY=50 --setenv=GRID_EVERY=100000000 "--setenv=SEEDS=1 2 3" --setenv=SEEDARGS=--per-prompt-seeds \
/bin/bash <runs>/run.sh r16-phrase1-cos4f-lr1.2e-4-seed42-1456-ds-v0.3 1.2e-4 1650 "soft light" \
"ink wash, bold lines" phrase --lr_scheduler_type lr_schedules.CosineRestartsWarmupMinLR --lr_scheduler_args \
warmup_steps=50 total_steps=1650 num_cycles=4 min_lr_ratio=0.01 --seed 42 --log_grad_metrics`.
""".replace("\\\n", "")


def card(run="r16", **over):
    c = R.load_card(RUNS[run])
    return R.deep_merge(c, over)


class RenderTests(unittest.TestCase):
    def test_r14_launch_command_matches_plan(self):
        self.assertEqual(R.launch_command(card("r14")), R14_CMD)

    def test_r16_launch_command_matches_plan(self):
        self.assertEqual(R.launch_command(card("r16")), R16_CMD)

    def test_resolved_command_quotes_text_with_spaces(self):
        cmd = R.launch_command(card("r16"), MAPPING)
        self.assertIn('--working-directory=/srv/runs ', cmd)
        self.assertIn('/srv/runs/run.sh ', cmd)
        self.assertIn(' "soft light" "ink wash, bold lines" phrase ', cmd)

    def test_dataset_toml_line(self):
        self.assertEqual(R.dataset_toml_line(card("r16")), "resolution = [1456, 1456]")

    def test_params_table_fixed_order(self):
        labels = [label for _, label, _, _ in R.params_rows(card("r16"))]
        self.assertEqual(labels, [lab for _, lab in R.ROWS])
        labels14 = [label for _, label, _, _ in R.params_rows(card("r14"))]
        self.assertNotIn("Logging", labels14)  # only when a run sets logging flags
        table = R.params_table(card("r16"))
        self.assertIn("| **Seed** | 42 | was 7 |", table)
        self.assertIn("| Steps / epochs | 1650 / 7.3 | LR minima 450 / 850 / 1250 / 1650 |", table)

    def test_overrides_for_hardcoded_launcher_values(self):
        cmd = R.launch_command(card("r16", rank=16, alpha=8, optimizer="adamw"))
        self.assertTrue(cmd.endswith("--seed 42 --network_dim 16 --network_alpha 8 --optimizer_type adamw "
                                     "--log_grad_metrics"), cmd)


class ValidationTests(unittest.TestCase):
    def test_misaligned_schedule_fails(self):
        # warm-up 30 puts every minimum (430, 830, ...) off the every-50 save grid
        with self.assertRaisesRegex(R.CardError, "off the save grid"):
            R.validate(card("r16", warmup=30, steps=1630))

    def test_steps_must_equal_warmup_plus_cycles(self):
        with self.assertRaisesRegex(R.CardError, r"steps 1600 != warm-up 50 \+ 4 cycles x 400 = 1650"):
            R.validate(card("r16", steps=1600))

    def test_missing_required_field(self):
        c = card("r16")
        del c["seed"]
        with self.assertRaisesRegex(R.CardError, "missing required field: seed"):
            R.validate(c)

    def test_name_needs_dataset_version_from_r16(self):
        with self.assertRaisesRegex(R.CardError, "must end with -ds-v0.3"):
            R.validate(card("r16", name="r16-phrase1-cos4f-lr1.2e-4-seed42-1456"))
        R.validate(card("r14"))  # r01-r15 predate the rule

    def test_name_must_match_seed_lr_schedule_res(self):
        for bad, why in (("r16-phrase1-cos4f-lr1.2e-4-seed7-1456-ds-v0.3", "seed42"),
                         ("r16-phrase1-cos4f-lr2e-4-seed42-1456-ds-v0.3", "lr1.2e-4"),
                         ("r16-phrase1-cos3f-lr1.2e-4-seed42-1456-ds-v0.3", "cos4f"),
                         ("r16-phrase1-cos4f-lr1.2e-4-seed42-ds-v0.3", "-1456")):
            with self.subTest(bad=bad), self.assertRaisesRegex(R.CardError, why):
                R.validate(card("r16", name=bad))

    def test_launcher_cannot_express(self):
        with self.assertRaisesRegex(R.CardError, "batch 2 .* needs a launcher change"):
            R.validate(card("r16", batch=2))
        with self.assertRaisesRegex(R.CardError, "one word"):
            R.validate(card("r16", extra_args=["--foo bar"]))
        with self.assertRaisesRegex(R.CardError, "set from the card's own fields"):
            R.validate(card("r16", extra_args=["--seed=3"]))

    def test_lr_must_be_a_string(self):
        with self.assertRaisesRegex(R.CardError, "quoted string"):
            R.validate(card("r16", lr=1.2e-4))


class DiffTests(unittest.TestCase):
    def test_matching_card_passes(self):
        diffs, _ = R.diff(card("r16"), R16_CARD, MAPPING)
        self.assertEqual(diffs, [])

    def test_changed_seed_is_caught(self):
        frozen = R16_CARD.replace("| **Seed** | **42** |", "| **Seed** | **7** |")
        diffs, _ = R.diff(card("r16"), frozen, MAPPING)
        self.assertTrue(any(d.startswith("Seed: seed card [7] != rendered [42]") for d in diffs), diffs)

    def test_changed_seed_in_launch_line_is_caught(self):
        frozen = R16_CARD.replace("--seed 42 --log", "--seed 7 --log")
        diffs, _ = R.diff(card("r16"), frozen, MAPPING)
        self.assertEqual(len(diffs), 1, diffs)
        self.assertIn("launch command differs", diffs[0])

    def test_row_and_card_presence(self):
        no_logging = "\n".join(ln for ln in R16_CARD.splitlines() if "Logging" not in ln)
        diffs, _ = R.diff(card("r16"), no_logging, MAPPING)
        self.assertTrue(any("Logging" in d and "no such row" in d for d in diffs), diffs)
        with self.assertRaisesRegex(R.CardError, "no training card naming"):
            R.diff(card("r14"), R16_CARD, MAPPING)

    def test_cli_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            local = os.path.join(tmp, "local.yaml")
            with open(local, "w") as fh:
                fh.write("".join(f"{k}: \"{v}\"\n" for k, v in MAPPING.items()))
            good, bad = os.path.join(tmp, "good.md"), os.path.join(tmp, "bad.md")
            with open(good, "w") as fh:
                fh.write(R16_CARD)
            with open(bad, "w") as fh:
                fh.write(R16_CARD.replace("| **Seed** | **42** |", "| **Seed** | **7** |"))
            run = RUNS["r16"]
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(R.main([run, "--local", local, "--diff", good]), 0)
                self.assertEqual(R.main([run, "--local", local, "--diff", bad]), 1)
                self.assertEqual(R.main([run, "--local", os.path.join(tmp, "absent.yaml")]), 2)
                self.assertEqual(R.main([run, "--placeholders", "--only", "command"]), 0)

    def test_base_is_not_mutated_by_merge(self):
        base = {"a": {"b": 1}, "l": [1]}
        before = copy.deepcopy(base)
        R.deep_merge(base, {"a": {"c": 2}, "l": [2]})
        self.assertEqual(base, before)


if __name__ == "__main__":
    unittest.main()
