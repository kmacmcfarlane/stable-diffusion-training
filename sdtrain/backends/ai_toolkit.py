"""ai-toolkit backend: a card becomes one ai-toolkit job YAML (job: extension, process[0] type sd_trainer)
plus a `systemd-run --user` unit that runs it through sdtrain/backends/ai_toolkit_entry.py with ai-toolkit's
own venv python and working directory. The entry script adds what stock ai-toolkit lacks (our LR schedules,
grad-norm logging, run.log / DONE / FAILED markers) without touching ai-toolkit's files; see sdtrain/README.md
§ ai-toolkit for the source evidence behind each setting.

Step alignment: ai-toolkit saves its step-N checkpoint after N+1 updates (indices 0..N), musubi after N. The
job therefore runs steps + 1 trainer steps with the schedule delayed by one zero-LR step (step_offset 1), so
the step-N file holds musubi's first N updates and every LR minimum lands on the save grid as on musubi.
"""
from __future__ import annotations

import yaml

from ..core.card import resolve_tree
from ..core.launch import systemd_run_argv
from ..core.naming import run_tag
from ..core.schedules import SCHEDULE_CLASS

NAME = "ai_toolkit"
STEP_OFFSET = 1
ENTRY = "sdtrain/backends/ai_toolkit_entry.py"
# Scheduler names the entry script registers (ai-toolkit's own get_lr_scheduler handles everything else).
SCHEDULER_NAMES = {"constant": "sdtrain_constant", "cosine_restarts_floor": "sdtrain_cosine_restarts_warmup_min_lr"}
# train.timestep_type values (toolkit/samplers/custom_flowmatch_sampler.py set_train_timesteps), plus ours,
# which the entry script registers: card value -> job value.
TIMESTEP_TYPES = ("linear", "sigmoid", "shift", "lognorm_blend", "weighted", "ideogram4_shift",
                  "ideogram46_official")
# Ours (core/timesteps.py DISTS): musubi's ideogram4_shift; Ideogram 4.6's official LoRA recipe.
SDTRAIN_TIMESTEPS = {"ideogram4_shift": "sdtrain_ideogram4_shift",
                     "ideogram46_official": "sdtrain_ideogram46_official"}
SDTRAIN_TIMESTEP_ROWS = {
    "ideogram4_shift": ("musubi parity", "logit(t) ~ N(0.5·ln(pixels/512²), 1.5²) per sample"),
    "ideogram46_official": ("Ideogram 4.6 official recipe",
                            "logit(t) ~ N(1.0 + 0.5·ln(pixels/512²), 1.0²) per sample, as the official LoRA "
                            "trainer (--logit_mean 1.0 --logit_std 1.0)"),
}
# train.content_or_style (jobs/process/BaseSDTrainProcess.py, timestep index sampling).
TIMESTEP_BIASES = ("balanced", "style", "content")
OPTIMIZERS = ("adamw8bit", "adamw", "adafactor")
PRECISIONS = {"bf16": {"quantize": False, "quantize_te": False},
              "convrot8": {"quantize": True, "qtype": "convrot8", "quantize_te": True, "qtype_te": "convrot8"}}

KEYS = {
    "ai_toolkit": {"dir", "arch", "model_path", "adapter_path", "training_folder", "runs_dir", "unit_prefix",
                   "save_dtype", "max_step_saves_to_keep", "sdtrain_repo", "env", "refuse_if_active",
                   "cache_latents_to_disk"},
    "dataset": {"folder", "scale"},  # scale: datasets[].scale, image size multiplier before bucketing
    "exclude_layers": None,         # network.network_kwargs.ignore_if_contains (module-name substrings)
    "timestep_bias": None,          # train.content_or_style
    "base_precision": None,         # bf16 | convrot8 (model.quantize / qtype)
    "cache_text_embeddings": None,  # train.cache_text_embeddings (no caption dropout when true)
    "grad_clip": None,              # train.max_grad_norm
}
REQUIRED = ("ai_toolkit.dir", "ai_toolkit.arch", "ai_toolkit.model_path", "ai_toolkit.training_folder",
            "ai_toolkit.runs_dir", "ai_toolkit.unit_prefix", "ai_toolkit.sdtrain_repo", "ai_toolkit.save_dtype",
            "ai_toolkit.max_step_saves_to_keep", "dataset.folder", "timesteps", "timestep_bias", "base_precision",
            "grad_clip", "wandb.project")


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def validate(card: dict) -> list[str]:
    errors = []
    a = card["ai_toolkit"]
    if card["alpha"] != card["rank"]:
        errors.append(f"alpha {card['alpha']} != rank {card['rank']}: ai-toolkit saves transformer LoRAs in PEFT "
                      f"format and forces alpha = rank (toolkit/lora_special.py), so another alpha would be "
                      f"silently ignored")
    if card["batch"] < 1:
        errors.append("batch must be at least 1")
    if card["timesteps"] not in TIMESTEP_TYPES:
        errors.append(f"timesteps {card['timesteps']!r} is not an ai-toolkit timestep_type "
                      f"({' | '.join(TIMESTEP_TYPES)})")
    if card["timesteps"] in SDTRAIN_TIMESTEPS:
        if card["timestep_bias"] != "balanced":
            errors.append(f"timesteps {card['timesteps']} draws t itself; timestep_bias must be balanced (a "
                          f"{card['timestep_bias']!r} index bias would skew the distribution)")
        if not str(a.get("arch", "")).startswith("ideogram4"):
            errors.append(f"timesteps {card['timesteps']} is defined for Ideogram 4 latents (16 px per token), "
                          f"not arch {a.get('arch')!r}")
    if card["timestep_bias"] not in TIMESTEP_BIASES:
        errors.append(f"timestep_bias {card['timestep_bias']!r} is not one of {' | '.join(TIMESTEP_BIASES)}")
    if card["base_precision"] not in PRECISIONS:
        errors.append(f"base_precision {card['base_precision']!r} is not one of {' | '.join(PRECISIONS)}")
    if card["optimizer"] not in OPTIMIZERS:
        errors.append(f"optimizer {card['optimizer']!r} is not wired for ai-toolkit ({' | '.join(OPTIMIZERS)})")
    cd = card.get("caption_dropout", 0)
    if not _num(cd) or not 0 <= cd < 1:
        errors.append(f"caption_dropout must be in [0, 1), got {cd!r}")
    elif cd > 0 and card.get("cache_text_embeddings"):
        errors.append("caption_dropout > 0 with cache_text_embeddings: ai-toolkit skips caption dropout when "
                      "text embeddings are cached (toolkit/dataloader_mixins.py); turn one off")
    if not _num(card["grad_clip"]) or card["grad_clip"] <= 0:
        errors.append(f"grad_clip must be > 0 (ai-toolkit always clips to train.max_grad_norm), "
                      f"got {card['grad_clip']!r}")
    if not isinstance(card.get("cache_text_embeddings", False), bool):
        errors.append("cache_text_embeddings must be true or false")
    scale = card["dataset"].get("scale", 1.0)
    if not _num(scale) or scale <= 0:
        errors.append(f"dataset.scale must be a number > 0, got {scale!r}")
    excl = card.get("exclude_layers", [])
    if not isinstance(excl, list) or not all(isinstance(x, str) and x for x in excl):
        errors.append("exclude_layers must be a list of module-name substrings")
    if not isinstance(a.get("env", {}), dict):
        errors.append("ai_toolkit.env must be a mapping")
    guard = a.get("refuse_if_active", [])
    if not isinstance(guard, list) or not all(isinstance(u, str) and u for u in guard):
        errors.append("ai_toolkit.refuse_if_active must be a list of unit names")
    for k in ("max_step_saves_to_keep",):
        if not isinstance(a.get(k), int) or a[k] < 1:
            errors.append(f"ai_toolkit.{k} must be a positive integer")
    return errors


def run_dir(card: dict) -> str:
    return f"{card['ai_toolkit']['runs_dir']}/{card['name']}"


def job_path(card: dict) -> str:
    return f"{run_dir(card)}/job.yaml"


def working_directory(card: dict) -> str:
    return card["ai_toolkit"]["dir"]


def lr_scheduler(card: dict) -> tuple[str, dict]:
    s = card["schedule"]
    name = SCHEDULER_NAMES[s["type"]]
    if s["type"] == "cosine_restarts_floor":
        return name, {"warmup_steps": card["warmup"], "total_steps": card["steps"], "num_cycles": s["cycles"],
                      "min_lr_ratio": float(s["min_lr_ratio"]), "step_offset": STEP_OFFSET}
    if card["warmup"]:
        # Constant after a linear warm-up = our cosine-restarts schedule with one cycle and the floor at 100%
        # (the cosine term is multiplied by 1 - min_lr_ratio = 0), registered by the entry script.
        return SCHEDULER_NAMES["cosine_restarts_floor"], {"warmup_steps": card["warmup"], "total_steps": card["steps"],
                                                          "num_cycles": 1, "min_lr_ratio": 1.0,
                                                          "step_offset": STEP_OFFSET}
    return name, {"step_offset": STEP_OFFSET}


def job(card: dict) -> dict:
    """The ai-toolkit job config (placeholders left in)."""
    a = card["ai_toolkit"]
    sched_name, sched_params = lr_scheduler(card)
    model = {"name_or_path": a["model_path"], "arch": a["arch"]}
    model.update(PRECISIONS[card["base_precision"]])
    if card.get("adapter"):
        model["assistant_lora_path"] = a["adapter_path"]
    network = {"type": "lora", "linear": card["rank"], "linear_alpha": card["alpha"]}
    if card.get("exclude_layers"):
        network["network_kwargs"] = {"ignore_if_contains": list(card["exclude_layers"])}
    process = {
        "type": "sd_trainer",
        "training_folder": a["training_folder"],
        "device": "cuda:0",
        "training_seed": card["seed"],
        "network": network,
        "save": {"dtype": a["save_dtype"], "save_every": card["save_every"],
                 "max_step_saves_to_keep": a["max_step_saves_to_keep"]},
        "datasets": [{
            "folder_path": card["dataset"]["folder"],
            "caption_ext": "txt",
            "caption_dropout_rate": float(card.get("caption_dropout", 0)),
            "cache_latents_to_disk": bool(a.get("cache_latents_to_disk", True)),
            "resolution": [card["res"]],
            "scale": float(card["dataset"].get("scale", 1.0)),
        }],
        "train": {
            "batch_size": card["batch"],
            "steps": card["steps"] + STEP_OFFSET,
            "gradient_accumulation": 1,
            "train_unet": True,
            "train_text_encoder": False,
            "gradient_checkpointing": True,
            "noise_scheduler": "flowmatch",
            "timestep_type": SDTRAIN_TIMESTEPS.get(card["timesteps"], card["timesteps"]),
            "content_or_style": card["timestep_bias"],
            "optimizer": card["optimizer"],
            "lr": float(card["lr"]),
            "lr_scheduler": sched_name,
            "lr_scheduler_params": sched_params,
            "max_grad_norm": float(card["grad_clip"]),
            "dtype": "bf16",
            "cache_text_embeddings": bool(card.get("cache_text_embeddings", False)),
            "disable_sampling": True,
            "skip_first_sample": True,
        },
        "model": model,
        "logging": {"log_every": 1, "use_wandb": True, "project_name": card["wandb"]["project"],
                    "run_name": card["name"]},
    }
    return {"job": "extension",
            "config": {"name": card["name"], "process": [process]},
            "meta": {"name": card["name"], "sdtrain_card": f"{card['project']}/{card['family']}/{card['series']}/"
                                                          f"{run_tag(card)}"}}


def job_yaml(card: dict, mapping: dict | None = None) -> str:
    head = (f"# ai-toolkit job rendered by sdtrain from card {card['project']}/{card['family']}/{card['series']}/"
            f"{run_tag(card)}; do not edit, re-render.\n"
            f"# Run through {ENTRY} (registers {registered(card)}, logs grad/*);\n"
            f"# stock run.py refuses these names on purpose.\n")
    return head + yaml.safe_dump(resolve_tree(job(card), mapping), sort_keys=False, allow_unicode=True,
                                 width=120)


def registered(card: dict) -> str:
    """The names in the job that only the entry script knows."""
    names = [lr_scheduler(card)[0]]
    if card["timesteps"] in SDTRAIN_TIMESTEPS:
        names.append(SDTRAIN_TIMESTEPS[card["timesteps"]])
    return " and ".join(names)


def launch_argv(card: dict) -> list[str]:
    a = card["ai_toolkit"]
    env = [(k, v) for k, v in (a.get("env") or {}).items()] + [("SEED", card["seed"])]
    cmd = [f"{a['dir']}/venv/bin/python", f"{a['sdtrain_repo']}/{ENTRY}", "--run-dir", run_dir(card)]
    for unit in a.get("refuse_if_active") or []:
        cmd += ["--refuse-if-active", unit]
    cmd.append(job_path(card))
    return systemd_run_argv(f"{a['unit_prefix']}-{run_tag(card)}", working_directory(card), env, cmd)


def artifacts(card: dict, mapping: dict | None = None) -> dict:
    return {"job": job_yaml(card, mapping)}


# Card rows this backend adds (after the fixed formats.md rows, before the family's rows).
EXTRA_ROWS = (("res_scale", "Resolution scale"), ("layers", "LoRA layers"), ("text_cache", "Text embeddings"))
ARTIFACT_TITLES = {"job": "ai-toolkit job YAML (write to the job path in the launch command)"}


def row_values(card: dict, values: dict) -> dict:
    s = card["schedule"]
    if s["type"] == "cosine_restarts_floor":
        values["schedule"] = (values["schedule"][0], f"`{SCHEDULE_CLASS}` via the sdtrain entry, cycles of "
                                                     f"{s['cycle_steps']}")
    v, note = values["steps"]
    extra = (f"ai-toolkit runs {card['steps'] + STEP_OFFSET}: one leading LR-0 step, so step-N files hold N "
             f"updates as on musubi")
    values["steps"] = (v, f"{note}; {extra}" if note else extra)
    if card["timesteps"] in SDTRAIN_TIMESTEPS:
        what, formula = SDTRAIN_TIMESTEP_ROWS[card["timesteps"]]
        values["timesteps"] = (f"{card['timesteps']} ({what}), {card['timestep_bias']}",
                               f"{formula}, registered by the sdtrain entry; content_or_style")
    else:
        values["timesteps"] = (f"{card['timesteps']}, {card['timestep_bias']}", "ai-toolkit timestep_type, "
                                                                                "content_or_style")
    scale = card["dataset"].get("scale", 1.0)
    values["res_scale"] = (f"{float(scale):g}", "datasets[].scale: images are scaled by this before bucketing "
                                                "(ai-toolkit never upscales into a bucket; musubi does)")
    excl = card.get("exclude_layers") or []
    values["layers"] = ("all linear layers of the DiT blocks" + (f" except {', '.join(excl)}" if excl else ""),
                        "network_kwargs.ignore_if_contains" if excl else "")
    cached = bool(card.get("cache_text_embeddings"))
    values["text_cache"] = ("cached" if cached else "live encoder",
                            "train.cache_text_embeddings: text encoder unloaded; the cache is written into the "
                            "dataset folder (_t_e_cache/); no caption dropout" if cached else "")
    return values
