"""The run naming rule (experiment-loop references/formats.md):

  r<NN>-<model tag or caption recipe>…-<schedule tag>-lr<lr>-seed<seed>[-<res>][-<family tags>][-ds-<dataset version>]

The schedule tag is cos<cycles>, plus f when the LR has a floor. -<res> appears when the resolution is not
the family default. -ds-<dataset version> is required from naming.ds_suffix_from_run on. A family may add
its own tags (Ideogram 4.6: -adapter / -noadapter) through Family.name_errors.
"""
from __future__ import annotations

import re

from .card import CardError
from .schedules import schedule_tag


def run_tag(card: dict) -> str:
    m = re.match(r"^(r\d+)-", str(card.get("name", "")))
    if not m:
        raise CardError(f"name {card.get('name')!r} must start with r<NN>-")
    return m.group(1)


def name_errors(card: dict) -> list[str]:
    name, errs = str(card["name"]), []
    m = re.match(r"^r(\d+)-", name)
    if not m:
        return [f"name {name!r} must start with r<NN>-"]
    num = int(m.group(1))
    parts = name.split("-")
    naming = card.get("naming", {})
    lead = naming.get("model_tag") or card["captions"]["recipe"]
    what = "model tag" if naming.get("model_tag") else "caption recipe"
    if not parts[1].startswith(lead):
        errs.append(f"name: second part {parts[1]!r} should start with the {what} {lead!r}")
    if f"-lr{card['lr']}-" not in name:
        errs.append(f"name {name!r} does not carry -lr{card['lr']}-")
    if not re.search(rf"-seed{card['seed']}(-|$)", name):
        errs.append(f"name {name!r} does not carry -seed{card['seed']}")
    tag = schedule_tag(card)
    if tag and f"-{tag}-" not in name:
        errs.append(f"name {name!r} does not carry the schedule tag -{tag}-")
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
