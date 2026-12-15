#!/usr/bin/env python3
"""Render a training run from its card files: base + run override -> launch command, params table,
dataset.toml resolution line. `--diff <plan.md>` is the launch-gate check against the frozen card.

  python3 scripts/render_run.py configs/ideogram4/runs/r16.yaml
  python3 scripts/render_run.py configs/ideogram4/runs/r16.yaml --diff .run-notes/plans/<plan>.md
  python3 scripts/render_run.py configs/ideogram4/runs/r16.yaml --only command --placeholders

The base is `base.yaml` in the run file's parent's parent (configs/<model>/base.yaml) unless
--base is given. Placeholders `<key>` are filled from configs/local.yaml (git-ignored).

Exit codes: 0 ok; 1 --diff found a difference; 2 the card is invalid or cannot be rendered.
Needs PyYAML.
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import re
import shlex
import sys

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL_DEFAULT = os.path.join(REPO, "configs", "local.yaml")

PLACEHOLDER = re.compile(r"<([a-z][a-z0-9_]*)>")
NUMBER = re.compile(r"\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
SAFE_ARG = re.compile(r"^[A-Za-z0-9_@%+=:,./-]+$")
SCHEDULE_CLASS = "lr_schedules.CosineRestartsWarmupMinLR"
ENV_ORDER = ("RES", "SAVE_EVERY", "GRID_EVERY", "SEEDS", "SEEDARGS")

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


class CardError(Exception):
    """The card is invalid or cannot be expressed through the launcher."""


# ---------------------------------------------------------------- loading


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_yaml(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise CardError(f"{path}: expected a mapping at the top level")
    return data


def load_card(run_path: str, base_path: str | None = None) -> dict:
    if base_path is None:
        base_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(run_path))), "base.yaml")
    return deep_merge(_load_yaml(base_path), _load_yaml(run_path))


def load_local(path: str | None) -> dict | None:
    """The placeholder map, or None when the file is absent."""
    if not path or not os.path.exists(path):
        return None
    data = _load_yaml(path)
    return {str(k): str(v) for k, v in data.items()}


def resolve(text: str, mapping: dict | None) -> str:
    if not mapping:
        return text
    return PLACEHOLDER.sub(lambda m: mapping.get(m.group(1), m.group(0)), text)


def placeholders_in(text: str) -> list[str]:
    return PLACEHOLDER.findall(text)


# ---------------------------------------------------------------- formatting helpers


def fmt_num(x) -> str:
    return format(float(x), "g") if isinstance(x, float) else str(x)


def fmt_pct(ratio: float) -> str:
    return format(ratio * 100, ".6g")


def run_tag(card: dict) -> str:
    m = re.match(r"^(r\d+)-", str(card.get("name", "")))
    if not m:
        raise CardError(f"name {card.get('name')!r} must start with r<NN>-")
    return m.group(1)


def schedule_minima(card: dict) -> list[int]:
    s = card["schedule"]
    if s.get("type") != "cosine_restarts_floor":
        return []
    return [card["warmup"] + k * s["cycle_steps"] for k in range(1, s["cycles"] + 1)]


# ---------------------------------------------------------------- validation


def _req(card: dict, dotted: str, errors: list) -> object:
    cur: object = card
    for part in dotted.split("."):
        if not isinstance(cur, dict) or cur.get(part) in (None, ""):
            errors.append(f"missing required field: {dotted}")
            return None
        cur = cur[part]
    return cur


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def validate(card: dict) -> None:
    errors: list[str] = []
    for f in ("name", "lr", "steps", "seed", "save_every", "res", "warmup", "batch", "optimizer", "rank",
              "alpha", "schedule.type", "dataset.version", "dataset.images", "captions.recipe",
              "captions.version", "captions.aesthetics", "captions.art_style", "launcher.script",
              "launcher.working_directory", "launcher.unit_prefix", "launcher.hardcoded",
              "trainer_grids.grid_every", "trainer_grids.seeds"):
        _req(card, f, errors)
    if errors:
        raise CardError("\n".join(errors))

    for f in ("steps", "seed", "save_every", "res", "warmup", "batch", "rank", "alpha"):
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

    # Schedule: steps = warm-up + cycles x cycle; every LR minimum on the save grid.
    s = card["schedule"]
    stype = s.get("type")
    if stype == "constant":
        if card["warmup"]:
            errors.append("a constant schedule with warm-up is not expressible through run.sh; use warmup: 0")
    elif stype == "cosine_restarts_floor":
        for f in ("cycles", "cycle_steps"):
            if not _is_int(s.get(f)) or s.get(f) < 1:
                errors.append(f"schedule.{f} must be a positive integer, got {s.get(f)!r}")
        ratio = s.get("min_lr_ratio")
        if not isinstance(ratio, (int, float)) or isinstance(ratio, bool) or not 0 <= ratio < 1:
            errors.append(f"schedule.min_lr_ratio must be in [0, 1), got {ratio!r}")
        if not errors:
            expect = card["warmup"] + s["cycles"] * s["cycle_steps"]
            if card["steps"] != expect:
                errors.append(f"steps {card['steps']} != warm-up {card['warmup']} + {s['cycles']} cycles x "
                              f"{s['cycle_steps']} = {expect}")
            off = [m for m in schedule_minima(card) if m % card["save_every"]]
            if off:
                errors.append(f"LR minima {off} are off the save grid (every {card['save_every']}); minima are "
                              f"warm-up + N x cycle = {schedule_minima(card)}")
    else:
        errors.append(f"schedule.type {stype!r} is not supported (constant | cosine_restarts_floor)")

    # What run.sh cannot express.
    hard = card["launcher"]["hardcoded"]
    for key, hkey in (("batch", "batch"), ("timesteps", "timesteps"), ("caption_dropout", "caption_dropout")):
        if card.get(key) != hard.get(hkey):
            errors.append(f"{key} {card.get(key)!r} differs from run.sh's fixed {hard.get(hkey)!r}: needs a "
                          f"launcher change")
    if card["captions"]["version"] != hard.get("captions_version"):
        errors.append(f"captions.version {card['captions']['version']!r} differs from run.sh's fixed "
                      f"{hard.get('captions_version')!r}: needs a launcher change")

    # Extra flags: run.sh word-splits EXTRA, and the renderer owns the flags it emits itself.
    owned = {"--seed", "--lr_scheduler_type", "--lr_scheduler_args", "--network_dim", "--network_alpha",
             "--optimizer_type", "--learning_rate", "--max_train_steps", "--save_every_n_steps"}
    for f in ("logging", "extra_args"):
        if not isinstance(card.get(f), list):
            errors.append(f"{f} must be a list")
            continue
        for a in card[f]:
            if not isinstance(a, str) or not a or re.search(r"\s", a):
                errors.append(f"{f}: {a!r} must be one word (run.sh splits EXTRA on spaces)")
            elif a.split("=", 1)[0] in owned:
                errors.append(f"{f}: {a!r} is set from the card's own fields; set those instead")

    errors += name_errors(card)
    if errors:
        raise CardError("\n".join(errors))


def name_errors(card: dict) -> list[str]:
    """The naming rule (references/formats.md): r<NN>-<recipe>…-<schedule tag>-lr<lr>-seed<seed>[-<res>][-ds-<v>]."""
    name, errs = str(card["name"]), []
    m = re.match(r"^r(\d+)-", name)
    if not m:
        return [f"name {name!r} must start with r<NN>-"]
    num = int(m.group(1))
    parts = name.split("-")
    if not parts[1].startswith(card["captions"]["recipe"]):
        errs.append(f"name: second part {parts[1]!r} should start with the caption recipe "
                    f"{card['captions']['recipe']!r}")
    if f"-lr{card['lr']}-" not in name:
        errs.append(f"name {name!r} does not carry -lr{card['lr']}-")
    if not re.search(rf"-seed{card['seed']}(-|$)", name):
        errs.append(f"name {name!r} does not carry -seed{card['seed']}")
    s = card["schedule"]
    if s.get("type") == "cosine_restarts_floor":
        tag = f"cos{s['cycles']}" + ("f" if s["min_lr_ratio"] > 0 else "")
        if f"-{tag}-" not in name:
            errs.append(f"name {name!r} does not carry the schedule tag -{tag}-")
    naming = card.get("naming", {})
    if card["res"] != naming.get("default_res", 1024) and not re.search(rf"-{card['res']}(-|$)", name):
        errs.append(f"name {name!r} does not carry the resolution -{card['res']}")
    ds = f"-ds-{card['dataset']['version']}"
    if num >= naming.get("ds_suffix_from_run", 0):
        if not name.endswith(ds):
            errs.append(f"name {name!r} must end with {ds} (dataset version; rule from "
                        f"r{naming.get('ds_suffix_from_run')})")
    elif "-ds-" in name and not name.endswith(ds):
        errs.append(f"name {name!r} carries a dataset version other than {ds}")
    return errs


# ---------------------------------------------------------------- rendering


def launch_argv(card: dict) -> list[str]:
    """systemd-run argv for run.sh, with placeholders left in."""
    validate(card)
    hard, grids, s = card["launcher"]["hardcoded"], card["trainer_grids"], card["schedule"]
    env = {"RES": card["res"], "SAVE_EVERY": card["save_every"], "GRID_EVERY": grids["grid_every"],
           "SEEDS": grids["seeds"], "SEEDARGS": grids.get("seed_args") or ""}
    argv = ["systemd-run", "--user", f"--unit={card['launcher']['unit_prefix']}-{run_tag(card)}", "--collect",
            f"--working-directory={card['launcher']['working_directory']}"]
    argv += [f"--setenv={k}={env[k]}" for k in ENV_ORDER]
    argv += ["/bin/bash", card["launcher"]["script"], card["name"], card["lr"], str(card["steps"]),
             card["captions"]["aesthetics"], card["captions"]["art_style"], card["captions"]["recipe"]]
    if s["type"] == "cosine_restarts_floor":
        argv += ["--lr_scheduler_type", SCHEDULE_CLASS, "--lr_scheduler_args",
                 f"warmup_steps={card['warmup']}", f"total_steps={card['steps']}", f"num_cycles={s['cycles']}",
                 f"min_lr_ratio={fmt_num(s['min_lr_ratio'])}"]
    argv += ["--seed", str(card["seed"])]  # always: run.sh hard-codes --seed before EXTRA
    if (card["rank"], card["alpha"]) != (hard.get("rank"), hard.get("alpha")):
        argv += ["--network_dim", str(card["rank"]), "--network_alpha", str(card["alpha"])]
    if card["optimizer"] != hard.get("optimizer"):
        argv += ["--optimizer_type", card["optimizer"]]
    return argv + list(card["logging"]) + list(card["extra_args"])


def shell_quote(arg: str, mapping: dict | None = None) -> str:
    """Quote like the plans do: bare when safe, else double quotes. Unresolved placeholders count as safe."""
    probe = resolve(arg, mapping)
    probe_safe = PLACEHOLDER.sub("x", probe)
    if probe and SAFE_ARG.match(probe_safe):
        return probe
    return '"' + re.sub(r'(["\\$`])', r"\\\1", probe) + '"'


def launch_command(card: dict, mapping: dict | None = None) -> str:
    return " ".join(shell_quote(a, mapping) for a in launch_argv(card))


def dataset_toml_line(card: dict) -> str:
    return f"resolution = [{card['res']}, {card['res']}]"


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
    values = {
        "lr": (card["lr"], ""),
        "schedule": (sched, sched_note),
        "warmup": (f"{card['warmup']} steps" if card["warmup"] else "0", ""),
        "steps": (f"{card['steps']} / {epochs:.1f}", steps_note),
        "captions": (f"{c['recipe']}, {c['version']}, {d['images']} img (dataset {d['id']} {d['version']})", ""),
        "timesteps": ("trainer default" if card["timesteps"] == "default" else str(card["timesteps"]), ""),
        "caption_dropout": (fmt_num(card["caption_dropout"]), ""),
        "res": (str(card["res"]), ""),
        "batch": (str(card["batch"]), ""),
        "optimizer": (OPTIMIZER_NAMES.get(card["optimizer"], card["optimizer"]), ""),
        "rank": (f"{card['rank']} / {card['alpha']}", ""),
        "seed": (str(card["seed"]), ""),
        "save_every": (f"every {card['save_every']}", ""),
        "logging": (", ".join(f"`{f}`" for f in card["logging"]), ""),
    }
    rows = []
    for key, label in ROWS:
        if key == "logging" and not card["logging"]:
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


# ---------------------------------------------------------------- the launch-gate diff


def _strip_md(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("**", "").replace("`", "")).strip()


def _label_key(label: str) -> str | None:
    norm = re.sub(r"[^a-z]", "", _strip_md(label).lower())
    for key, lab in ROWS:
        if re.sub(r"[^a-z]", "", lab.lower()) == norm:
            return key
    return {"lr": "lr", "warmup": "warmup", "steps": "steps", "seed": "seed", "seeds": "seed",
            "resolution": "res", "batch": "batch", "rankalpha": "rank", "savecadence": "save_every"}.get(norm)


def _nums(text: str) -> list[float]:
    return [float(x) for x in NUMBER.findall(text)]


def facts(key: str, value: str) -> dict:
    """The comparable facts in one Value cell. A fact the cell does not state is None (unchecked)."""
    raw, v = value, _strip_md(value)
    low = v.lower()
    n = _nums(v)
    first = n[0] if n else None
    if key == "lr":
        return {"lr": first}
    if key == "schedule":
        kind = "constant" if "constant" in low else ("cosine_restarts" if "cosine" in low else low)
        cyc = re.search(r"(\d+)\s*cycles?", low)
        pct = re.search(r"(\d+(?:\.\d+)?)\s*%", low)
        floor = float(pct.group(1)) / 100 if pct else (0.0 if re.search(r"\bmin(?:imum)?\s+0\b", low) else None)
        out = {"kind": kind}
        if kind == "cosine_restarts":
            out.update(cycles=int(cyc.group(1)) if cyc else None, floor=floor)
        return out
    if key == "warmup":
        return {"warmup": 0.0 if low in ("0", "none", "") else first}
    if key == "steps":
        return {"steps": first, "epochs": n[1] if len(n) > 1 else None}
    if key == "captions":
        rec = re.match(r"\s*([A-Za-z][\w-]*)", v)
        ver = re.search(r"\b(v\d+(?:\.\d+)*)", v)
        img = re.search(r"(\d+)\s*img", v)
        ds = re.search(r"dataset\s+\S+\s+(v\d+(?:\.\d+)*)", v)
        return {"recipe": rec.group(1) if rec else None, "captions_version": ver.group(1) if ver else None,
                "images": int(img.group(1)) if img else None, "dataset_version": ds.group(1) if ds else None}
    if key == "timesteps":
        return {"timesteps": "default" if "default" in low else low}
    if key == "optimizer":
        return {"optimizer": re.sub(r"[^a-z0-9]", "", low)}
    if key == "rank":
        return {"rank": n[0] if n else None, "alpha": n[1] if len(n) > 1 else None}
    if key == "seed":
        return {"seed": sorted(int(x) for x in n) if n else None}
    if key == "logging":
        return {"flags": sorted(set(re.findall(r"--[\w-]+", raw)))}
    return {key: first}  # caption_dropout, res, batch, save_every


def _same(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-12)
    return a == b


def parse_frozen_card(text: str, name: str) -> tuple[dict, str | None]:
    """The params rows {label: value} and the Launch command of the training card naming `name`."""
    lines = text.splitlines()
    start = next((i for i, ln in enumerate(lines) if "Training card" in ln and f"`{name}`" in ln), None)
    if start is None:
        raise CardError(f"no training card naming `{name}` (in full) in the frozen card file")
    end = next((i for i in range(start + 1, len(lines)) if "Training card" in lines[i]), len(lines))
    rows, in_table, launch = {}, False, None
    for ln in lines[start + 1:end]:
        if ln.lstrip().startswith("|"):
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if not in_table:
                if rows or not cells or _strip_md(cells[0]).lower() != "param":
                    continue
                in_table = True
                continue
            if set("".join(cells)) <= set("-: "):
                continue
            rows[cells[0]] = cells[1] if len(cells) > 1 else ""
        else:
            in_table = False
            m =re.search(r"Launch:?\**\s*`([^`]+)`", ln)
            if m and launch is None and name in m.group(1):
                launch = m.group(1)
    if not rows:
        raise CardError(f"the training card for `{name}` has no | Param | Value | table")
    return rows, launch


def diff(card: dict, card_text: str, mapping: dict | None = None) -> tuple[list[str], list[str]]:
    """(differences, warnings) between the rendered card and the frozen one. Any difference blocks launch."""
    diffs, warns = [], []
    card_rows, card_launch = parse_frozen_card(card_text, card["name"])
    rendered = {key: (label, value) for key, label, value, _ in params_rows(card)}
    seen = set()
    for label, value in card_rows.items():
        key = _label_key(label)
        if key is None or key not in rendered:
            diffs.append(f"card row {_strip_md(label)!r} is not something the renderer produces "
                         f"(value {_strip_md(value)!r})")
            continue
        seen.add(key)
        rlabel, rvalue = rendered[key]
        want, have = facts(key, resolve(rvalue, mapping)), facts(key, value)
        for fact, rv in want.items():
            cv = have.get(fact)
            if cv is None:
                if rv not in (None, []):
                    warns.append(f"{rlabel}: the card does not state {fact} (rendered {rv}); unchecked")
                continue
            if key == "seed" and len(cv) > 1 and set(rv) <= set(cv):
                warns.append(f"Seed: the card lists replicate seeds {cv}; rendered {rv[0]} is one of them")
                continue
            if not _same(rv, cv):
                diffs.append(f"{rlabel}: {fact} card {cv} != rendered {rv} "
                             f"(card {_strip_md(value)!r}, rendered {resolve(rvalue, mapping)!r})")
    for key, (label, value) in rendered.items():
        if key not in seen:
            diffs.append(f"{label}: rendered {value!r} but the card has no such row")

    rendered_cmd = launch_command(card, mapping)
    if card_launch is None:
        warns.append("the card has no Launch: `…` line naming the run; launch command not compared")
    else:
        try:
            a, b = shlex.split(resolve(card_launch, mapping)), shlex.split(rendered_cmd)
        except ValueError as e:
            a, b = [f"unparsable: {e}"], shlex.split(rendered_cmd)
        if a != b:
            first = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
            diffs.append(f"launch command differs at argument {first}: card "
                         f"{a[first] if first < len(a) else '<end>'!r} != rendered "
                         f"{b[first] if first < len(b) else '<end>'!r}")
            left = sorted(set(placeholders_in(rendered_cmd)))
            if left:
                diffs.append(f"unresolved placeholders {left}: fill configs/local.yaml")
    return diffs, warns


# ---------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="run override file, e.g. configs/ideogram4/runs/r16.yaml")
    ap.add_argument("--base", help="base file (default: base.yaml beside the runs/ folder)")
    ap.add_argument("--local", default=LOCAL_DEFAULT, help="placeholder values (default: configs/local.yaml)")
    ap.add_argument("--placeholders", action="store_true", help="leave <key> placeholders unresolved")
    ap.add_argument("--only", choices=("command", "table", "toml"), help="print one section only")
    ap.add_argument("--diff", metavar="CARD_MD", help="compare with the frozen card in a plan or run note")
    args = ap.parse_args(argv)

    try:
        card = load_card(args.run, args.base)
        mapping = None if args.placeholders else load_local(args.local)
        if args.diff:
            with open(args.diff, encoding="utf-8") as fh:
                diffs, warns = diff(card, fh.read(), mapping)
            for w in warns:
                print(f"note: {w}")
            for d in diffs:
                print(f"DIFF: {d}")
            if diffs:
                print(f"BLOCK: {card['name']} differs from the frozen card in {args.diff}; do not launch, ask.")
                return 1
            print(f"OK: {card['name']} matches the frozen card in {args.diff}.")
            return 0
        cmd = launch_command(card, mapping)
        if not args.placeholders:
            left = sorted(set(placeholders_in(cmd)))
            if left:
                raise CardError(f"unresolved placeholders {left}: create {args.local} from "
                                f"configs/local.example.yaml, or pass --placeholders")
            wd = resolve(card["launcher"]["working_directory"], mapping)
            if not wd.startswith("/"):
                raise CardError(f"working directory {wd!r} must be absolute (systemd-run units start in $HOME)")
        sections = {"command": cmd, "table": params_table(card, mapping), "toml": dataset_toml_line(card)}
        if args.only:
            print(sections[args.only])
        else:
            print(f"# launch ({card['name']})\n{sections['command']}\n")
            print(f"# card params (formats.md order)\n{sections['table']}\n")
            print(f"# dataset.toml (launch-gate check)\n{sections['toml']}")
        return 0
    except CardError as e:
        print(f"INVALID: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
