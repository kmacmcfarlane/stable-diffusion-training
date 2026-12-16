"""musubi-tuner backend, through the host launcher run.sh:

  run.sh NAME LR STEPS AESTHETICS ART_STYLE [RECIPE] [EXTRA...]   env RES, SAVE_EVERY, GRID_EVERY, SEEDS, SEEDARGS

started as a `systemd-run --user` unit. run.sh fixes batch, caption version, timestep sampling, caption
dropout and the W&B project; seed, rank/alpha and optimizer are passed in EXTRA (run.sh hard-codes them
before EXTRA and argparse keeps the last value). EXTRA is split on spaces, so every flag is one word.
"""
from __future__ import annotations

import re

from ..core.launch import systemd_run_argv
from ..core.naming import run_tag
from ..core.schedules import SCHEDULE_CLASS

NAME = "musubi"
ENV_ORDER = ("RES", "SAVE_EVERY", "GRID_EVERY", "SEEDS", "SEEDARGS")
KEYS = {
    "launcher": {"script", "working_directory", "unit_prefix", "md5", "hardcoded"},
    "trainer_grids": {"grid_every", "seeds", "seed_args"},
    "logging": None,      # logging-only trainer flags, e.g. [--log_grad_metrics]
    "extra_args": None,   # any other trainer flags, appended last
}
REQUIRED = ("captions.aesthetics", "captions.art_style", "launcher.script", "launcher.working_directory",
            "launcher.unit_prefix", "launcher.hardcoded", "trainer_grids.grid_every", "trainer_grids.seeds")
# Flags the renderer emits itself; a card sets the matching field instead.
OWNED_FLAGS = {"--seed", "--lr_scheduler_type", "--lr_scheduler_args", "--network_dim", "--network_alpha",
               "--optimizer_type", "--learning_rate", "--max_train_steps", "--save_every_n_steps"}


def _fmt_num(x) -> str:
    return format(float(x), "g") if isinstance(x, float) else str(x)


def validate(card: dict) -> list[str]:
    errors = []
    if card["schedule"].get("type") == "constant" and card["warmup"]:
        errors.append("a constant schedule with warm-up is not expressible through run.sh; use warmup: 0")
    hard = card["launcher"]["hardcoded"]
    for key in ("batch", "timesteps", "caption_dropout"):
        if card.get(key) != hard.get(key):
            errors.append(f"{key} {card.get(key)!r} differs from run.sh's fixed {hard.get(key)!r}: needs a "
                          f"launcher change")
    if card["captions"]["version"] != hard.get("captions_version"):
        errors.append(f"captions.version {card['captions']['version']!r} differs from run.sh's fixed "
                      f"{hard.get('captions_version')!r}: needs a launcher change")
    project = (card.get("wandb") or {}).get("project")
    if project is not None and project != hard.get("wandb_project"):
        errors.append(f"wandb.project {project!r} differs from run.sh's fixed {hard.get('wandb_project')!r}: "
                      f"needs a launcher change")
    for f in ("logging", "extra_args"):
        if not isinstance(card.get(f), list):
            errors.append(f"{f} must be a list")
            continue
        for a in card[f]:
            if not isinstance(a, str) or not a or re.search(r"\s", a):
                errors.append(f"{f}: {a!r} must be one word (run.sh splits EXTRA on spaces)")
            elif a.split("=", 1)[0] in OWNED_FLAGS:
                errors.append(f"{f}: {a!r} is set from the card's own fields; set those instead")
    return errors


def working_directory(card: dict) -> str:
    return card["launcher"]["working_directory"]


def launch_argv(card: dict) -> list[str]:
    hard, grids, s = card["launcher"]["hardcoded"], card["trainer_grids"], card["schedule"]
    env = {"RES": card["res"], "SAVE_EVERY": card["save_every"], "GRID_EVERY": grids["grid_every"],
           "SEEDS": grids["seeds"], "SEEDARGS": grids.get("seed_args") or ""}
    cmd = ["/bin/bash", card["launcher"]["script"], card["name"], card["lr"], str(card["steps"]),
           card["captions"]["aesthetics"], card["captions"]["art_style"], card["captions"]["recipe"]]
    if s["type"] == "cosine_restarts_floor":
        cmd += ["--lr_scheduler_type", SCHEDULE_CLASS, "--lr_scheduler_args",
                f"warmup_steps={card['warmup']}", f"total_steps={card['steps']}", f"num_cycles={s['cycles']}",
                f"min_lr_ratio={_fmt_num(s['min_lr_ratio'])}"]
    cmd += ["--seed", str(card["seed"])]  # always: run.sh hard-codes --seed before EXTRA
    if (card["rank"], card["alpha"]) != (hard.get("rank"), hard.get("alpha")):
        cmd += ["--network_dim", str(card["rank"]), "--network_alpha", str(card["alpha"])]
    if card["optimizer"] != hard.get("optimizer"):
        cmd += ["--optimizer_type", card["optimizer"]]
    cmd += list(card["logging"]) + list(card["extra_args"])
    return systemd_run_argv(f"{card['launcher']['unit_prefix']}-{run_tag(card)}", working_directory(card),
                            [(k, env[k]) for k in ENV_ORDER], cmd)


def artifacts(card: dict, mapping: dict | None = None) -> dict:
    return {"toml": f"resolution = [{card['res']}, {card['res']}]"}


ARTIFACT_TITLES = {"toml": "dataset.toml (launch-gate check)"}


def row_values(card: dict, values: dict) -> dict:
    return values
