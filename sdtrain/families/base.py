"""What a model family declares: its backend, the card keys it supports (anything else is refused at render
time, so nothing is dropped silently), extra card rows, and its own validation and naming rules.
"""
from __future__ import annotations

# Card keys every family accepts. None = any value; a set or dict = the allowed sub-keys.
COMMON_KEYS: dict = {
    "card": None, "family": None, "backend": None, "project": None, "series": None,
    "name": None, "ref": None, "lr": None, "steps": None, "seed": None,
    "focus": None, "notes": None, "footer": None,
    "naming": {"default_res", "ds_suffix_from_run", "model_tag"},
    "dataset": {"id", "version", "images"},
    "captions": {"recipe", "version", "aesthetics", "art_style"},
    "schedule": {"type", "cycles", "cycle_steps", "min_lr_ratio"},
    "warmup": None, "timesteps": None, "caption_dropout": None, "res": None, "batch": None,
    "optimizer": None, "rank": None, "alpha": None, "save_every": None,
    "wandb": {"project"},
}


class Family:
    name = ""
    backend = ""
    keys: dict = {}            # family keys on top of COMMON_KEYS and the backend's KEYS
    extra_rows: tuple = ()     # (key, label) card rows after the fixed formats.md rows

    def supported_keys(self, backend_keys: dict) -> dict:
        spec = dict(COMMON_KEYS)
        for extra in (backend_keys, self.keys):
            for k, v in extra.items():
                if isinstance(spec.get(k), (set, frozenset)) and isinstance(v, (set, frozenset)):
                    spec[k] = set(spec[k]) | set(v)
                else:
                    spec[k] = v
        return spec

    def validate(self, card: dict) -> list[str]:
        return []

    def name_errors(self, card: dict) -> list[str]:
        return []

    def row_values(self, card: dict, values: dict) -> dict:
        """Adjust the card rows {key: (value, note)}; add values for extra_rows."""
        return values
