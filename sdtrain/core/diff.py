"""The launch gate: compare a rendered card with the frozen training card in a plan or run note.

Finds the card whose heading names the run in full, reads its | Param | Value | table and compares facts row
by row (numbers, cycles, floor, flags; wording and the Notes column are ignored). If the card has a
Launch: `…` line naming the run, compares that command argument by argument after filling placeholders.
A fact the card does not state is listed as unchecked. Any difference, or a row only one side has, blocks.
"""
from __future__ import annotations

import math
import re
import shlex

from .card import CardError, placeholders_in, resolve
from .render import launch_command, params_rows, rows_for

NUMBER = re.compile(r"\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def _strip_md(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("**", "").replace("`", "")).strip()


def _label_key(label: str, rows) -> str | None:
    norm = re.sub(r"[^a-z]", "", _strip_md(label).lower())
    for key, lab in rows:
        if re.sub(r"[^a-z]", "", lab.lower()) == norm:
            return key
    return {"lr": "lr", "warmup": "warmup", "steps": "steps", "seed": "seed", "seeds": "seed",
            "resolution": "res", "batch": "batch", "rankalpha": "rank", "savecadence": "save_every",
            "adapter": "adapter", "trainingadapter": "adapter"}.get(norm)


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
    if key == "layers":
        m = re.search(r"\bexcept\s+(.+)$", v)
        return {"excluded": sorted(x.strip() for x in m.group(1).split(",")) if m else []}
    if key == "text_cache":
        return {"text_cache": "cached" if "cached" in low else ("live" if "live" in low else None)}
    if key == "adapter":
        on = re.match(r"(on|yes|true)\b", low)
        off = re.match(r"(off|no|false|none)\b", low)
        return {"adapter": "on" if on else ("off" if off else None)}
    return {key: first}  # caption_dropout, res, res_scale, batch, save_every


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
            m = re.search(r"Launch:?\**\s*`([^`]+)`", ln)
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
    rows = rows_for(card)
    seen = set()
    for label, value in card_rows.items():
        key = _label_key(label, rows)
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
