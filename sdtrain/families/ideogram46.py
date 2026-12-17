"""Ideogram 4.6 Dev (one bf16 DiT, CFG-free 12-step sampling, Qwen3-VL encoder): trained with ai-toolkit,
arch `ideogram4.6` (see sdtrain/backends/ai_toolkit.py). Family defaults: configs/families/ideogram46.yaml.

Family lever: the training adapter (`adapter: true`), ai-toolkit's assistant LoRA that stays live on the
DiT while training and is off while sampling (ai-toolkit extensions_built_in/diffusion_models/ideogram4/
ideogram46.py, load_training_adapter). Run names carry -adapter or -noadapter before -ds-<version>.

Timestep tag: a run on timesteps other than the family default (ideogram4_shift, musubi parity) carries a tag
for them (TIMESTEP_TAGS: -tsoff for ideogram46_official, Ideogram 4.6's own LoRA recipe); a run on the default
carries none.
"""
from __future__ import annotations

import re

from .base import Family


TIMESTEP_TAGS = {"ideogram46_official": "tsoff"}


class Ideogram46(Family):
    name = "ideogram46"
    backend = "ai_toolkit"
    keys = {"adapter": None}
    extra_rows = (("adapter", "Training adapter"),)

    def validate(self, card: dict) -> list[str]:
        if not isinstance(card.get("adapter"), bool):
            return [f"adapter must be true or false, got {card.get('adapter')!r}"]
        if card["adapter"] and not card.get("ai_toolkit", {}).get("adapter_path"):
            return ["adapter: true needs ai_toolkit.adapter_path"]
        return []

    def name_errors(self, card: dict) -> list[str]:
        errs, name = [], str(card["name"])
        tag = "adapter" if card.get("adapter") else "noadapter"
        if not re.search(rf"-{tag}(-|$)", name):
            errs.append(f"name {name!r} does not carry -{tag} (training adapter "
                        f"{'on' if card.get('adapter') else 'off'})")
        ts = card.get("timesteps")
        want = TIMESTEP_TAGS.get(ts)
        if want and not re.search(rf"-{want}(-|$)", name):
            errs.append(f"name {name!r} does not carry -{want} (timesteps {ts})")
        for other_ts, other in TIMESTEP_TAGS.items():
            if other_ts != ts and re.search(rf"-{other}(-|$)", name):
                errs.append(f"name {name!r} carries -{other} but timesteps is {ts}, not {other_ts}")
        return errs

    def row_values(self, card: dict, values: dict) -> dict:
        if card.get("adapter"):
            values["adapter"] = ("on", f"`{card['ai_toolkit']['adapter_path']}`; live while training, off "
                                       f"while sampling")
        else:
            values["adapter"] = ("off", "")
        return values


FAMILY = Ideogram46()
