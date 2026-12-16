"""Validate a merged card and render it through its family's backend: launch command, card params table
(formats.md order) and the backend's own artifacts (musubi: dataset.toml line; ai-toolkit: job YAML).
"""
from __future__ import annotations

from .card import CardError, resolve, unsupported_keys
from .launch import command_string
from .naming import name_errors
from .schedules import SCHEDULE_CLASS, schedule_errors, schedule_minima

# Card params rows in the fixed order of references/formats.md; Logging only when a run has flags.
ROWS = (
    ("lr", "LR (peak)"),
    ("schedule", "Schedule"),
    ("warmup", "Warm-up"),
    ("steps", "Steps / epochs"),
    ("captions", "Captions"),
    ("timesteps", "Timestep sampling"),
    ("caption_dropout", "Caption dropout"),
    ("res", "Resolution"),
    ("batch", "Batch (effective)"),
    ("optimizer", "Optimizer"),
    ("rank", "Rank / alpha"),
    ("seed", "Seed"),
    ("save_every", "Save cadence"),
    ("logging", "Logging"),
)
OPTIMIZER_NAMES = {"adamw8bit": "AdamW 8-bit", "adamw": "AdamW", "adafactor": "Adafactor"}
COMMON_REQUIRED = ("name", "lr", "steps", "seed", "save_every", "res", "warmup", "batch", "optimizer", "rank",
                   "alpha", "schedule.type", "dataset.version", "dataset.images", "captions.recipe",
                   "captions.version")
INT_FIELDS = ("steps", "seed", "save_every", "res", "warmup", "batch", "rank", "alpha")


def family_of(card: dict):
    from ..families import get_family
    if not card.get("family"):
        raise CardError("the card has no family (load it with load_card from configs/projects/...)")
    return get_family(card["family"])


def backend_of(card: dict):
    from ..backends import get_backend
    fam = family_of(card)
    declared = card.get("backend")
    if declared is not None and declared != fam.backend:
        raise CardError(f"backend {declared!r} is not the {fam.name} family's backend {fam.backend!r}")
    return get_backend(fam.backend)


def rows_for(card: dict) -> tuple:
    rows = list(ROWS)
    extra = tuple(getattr(backend_of(card), "EXTRA_ROWS", ())) + tuple(family_of(card).extra_rows)
    if extra:
        rows[-1:-1] = list(extra)  # before Logging
    return tuple(rows)


# ---------------------------------------------------------------- validation


def _req(card: dict, dotted: str, errors: list) -> None:
    cur: object = card
    for part in dotted.split("."):
        if not isinstance(cur, dict) or cur.get(part) in (None, ""):
            errors.append(f"missing required field: {dotted}")
            return
        cur = cur[part]


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def validate(card: dict) -> None:
    fam, be = family_of(card), backend_of(card)
    errors: list[str] = []
    for f in COMMON_REQUIRED + tuple(be.REQUIRED):
        _req(card, f, errors)
    if errors:
        raise CardError("\n".join(errors))

    for f in INT_FIELDS:
        if not _is_int(card[f]) or card[f] < 0:
            errors.append(f"{f} must be a non-negative integer, got {card[f]!r}")
    lr = card["lr"]
    if not isinstance(lr, str):
        errors.append(f"lr must be a quoted string (e.g. lr: \"1.2e-4\") so the name and command keep its "
                      f"spelling, got {lr!r}")
    else:
        try:
            float(lr)
        except ValueError:
            errors.append(f"lr {lr!r} is not a number")
    if errors:
        raise CardError("\n".join(errors))
    if card["steps"] < 1 or card["save_every"] < 1:
        errors.append("steps and save_every must be at least 1")

    errors += schedule_errors(card)
    errors += be.validate(card)
    bad = unsupported_keys(card, fam.supported_keys(be.KEYS))
    if bad:
        errors.append(f"card keys not supported by family {fam.name} (backend {fam.backend}): "
                      f"{', '.join(bad)}; remove them or add support to the family/backend")
    errors += fam.validate(card)
    if not errors:  # the naming rule reads fields checked above
        errors += name_errors(card) + fam.name_errors(card)
    if errors:
        raise CardError("\n".join(errors))


# ---------------------------------------------------------------- rendering


def launch_argv(card: dict) -> list[str]:
    """systemd-run argv, with placeholders left in."""
    validate(card)
    return backend_of(card).launch_argv(card)


def launch_command(card: dict, mapping: dict | None = None) -> str:
    return command_string(launch_argv(card), mapping)


def artifacts(card: dict, mapping: dict | None = None) -> dict:
    """The backend's own outputs beyond command and table, {section: text}."""
    validate(card)
    return backend_of(card).artifacts(card, mapping)


def dataset_toml_line(card: dict) -> str:
    return f"resolution = [{card['res']}, {card['res']}]"


def fmt_num(x) -> str:
    return format(float(x), "g") if isinstance(x, float) else str(x)


def fmt_pct(ratio: float) -> str:
    return format(ratio * 100, ".6g")


def params_rows(card: dict) -> list[tuple[str, str, str, str]]:
    """(key, label, value, notes) in the fixed order."""
    validate(card)
    s, notes = card["schedule"], card.get("notes") or {}
    if s["type"] == "cosine_restarts_floor":
        floor = f"floor {fmt_pct(s['min_lr_ratio'])}%" if s["min_lr_ratio"] > 0 else "min 0"
        sched = f"cosine with hard restarts, {s['cycles']} cycles, {floor}"
        sched_note = f"`{SCHEDULE_CLASS}`, cycles of {s['cycle_steps']}"
        steps_note = "LR minima " + " / ".join(str(m) for m in schedule_minima(card))
    else:
        sched, sched_note, steps_note = "constant", "", ""
    epochs = card["steps"] * card["batch"] / card["dataset"]["images"]
    c, d = card["captions"], card["dataset"]
    logging = card.get("logging") or []
    values = {
        "lr": (card["lr"], ""),
        "schedule": (sched, sched_note),
        "warmup": (f"{card['warmup']} steps" if card["warmup"] else "0", ""),
        "steps": (f"{card['steps']} / {epochs:.1f}", steps_note),
        "captions": (f"{c['recipe']}, {c['version']}, {d['images']} img (dataset {d.get('id')} {d['version']})", ""),
        "timesteps": ("trainer default" if card.get("timesteps") == "default" else str(card.get("timesteps")), ""),
        "caption_dropout": (fmt_num(card.get("caption_dropout", 0)), ""),
        "res": (str(card["res"]), ""),
        "batch": (str(card["batch"]), ""),
        "optimizer": (OPTIMIZER_NAMES.get(card["optimizer"], card["optimizer"]), ""),
        "rank": (f"{card['rank']} / {card['alpha']}", ""),
        "seed": (str(card["seed"]), ""),
        "save_every": (f"every {card['save_every']}", ""),
        "logging": (", ".join(f"`{f}`" for f in logging), ""),
    }
    values = backend_of(card).row_values(card, values)
    values = family_of(card).row_values(card, values)
    rows = []
    for key, label in rows_for(card):
        if key == "logging" and not logging:
            continue
        value, note = values[key]
        if key in notes:
            note = f"{notes[key]}; {note}" if note else str(notes[key])
        rows.append((key, label, value, note))
    return rows


def params_table(card: dict, mapping: dict | None = None) -> str:
    focus = set(card.get("focus") or [])
    lines = ["| Param | Value | Notes |", "|---|---|---|"]
    for key, label, value, note in params_rows(card):
        if key in focus:
            label = f"**{label}**"
        lines.append(f"| {label} | {resolve(value, mapping)} | {note} |")
    if card.get("ref"):
        lines += ["", f"Unchanged from {card['ref']}: {card.get('footer', '')}."]
    return "\n".join(lines)
