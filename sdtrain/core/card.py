"""Training cards: find a card's layers, merge them, fill placeholders, check supported keys.

A card is the run file `configs/projects/<project>/<family>/<series>/r<NN>.yaml`. Rendering merges, in order
(later wins; maps merge key by key, lists are replaced):

  1. configs/families/<family>.yaml              family defaults and trainer constants (public, generic)
  2. configs/projects/<project>/project.yaml       the project: dataset, captions, W&B project
  3. configs/projects/<project>/<family>/base.yaml  the project's defaults for that family (optional)
  4. configs/projects/<project>/<family>/<series>/r<NN>.yaml   the run (an experiment series = one plan)

then fills `<key>` placeholders from configs/local.yaml (git-ignored; host paths live only there).
"""
from __future__ import annotations

import copy
import os
import re

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIGS = os.path.join(REPO, "configs")
LOCAL_DEFAULT = os.path.join(CONFIGS, "local.yaml")

PLACEHOLDER = re.compile(r"<([a-z][a-z0-9_]*)>")


class CardError(Exception):
    """The card is invalid or cannot be expressed through its backend."""


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_yaml(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise CardError(f"{path}: expected a mapping at the top level")
    return data


def card_layers(card_path: str) -> tuple[list[str], dict]:
    """The files merged for a card, in order, and its place {project, family, series}."""
    path = os.path.abspath(card_path)
    series_dir = os.path.dirname(path)
    family_dir = os.path.dirname(series_dir)
    project_dir = os.path.dirname(family_dir)
    projects_dir = os.path.dirname(project_dir)
    if os.path.basename(projects_dir) != "projects":
        raise CardError(f"{card_path}: a card lives at configs/projects/<project>/<family>/<series>/r<NN>.yaml")
    configs = os.path.dirname(projects_dir)
    place = {"project": os.path.basename(project_dir), "family": os.path.basename(family_dir),
             "series": os.path.basename(series_dir)}
    family_file = os.path.join(configs, "families", f"{place['family']}.yaml")
    project_file = os.path.join(project_dir, "project.yaml")
    base_file = os.path.join(family_dir, "base.yaml")
    for need in (family_file, project_file, path):
        if not os.path.exists(need):
            raise CardError(f"missing card layer {need}")
    layers = [family_file, project_file] + ([base_file] if os.path.exists(base_file) else []) + [path]
    return layers, place


def load_card(card_path: str, base_path: str | None = None) -> dict:
    """Merge a card's layers. With base_path, merge just base + card (legacy two-file form)."""
    if base_path is not None:
        return deep_merge(load_yaml(base_path), load_yaml(card_path))
    layers, place = card_layers(card_path)
    card: dict = {}
    for f in layers:
        card = deep_merge(card, load_yaml(f))
    declared = card.get("family")
    if declared is not None and declared != place["family"]:
        raise CardError(f"{card_path}: family {declared!r} in the card layers differs from its folder "
                        f"{place['family']!r}")
    card["family"] = place["family"]
    card["project"], card["series"] = place["project"], place["series"]
    return card


def load_local(path: str | None) -> dict | None:
    """The placeholder map, or None when the file is absent."""
    if not path or not os.path.exists(path):
        return None
    return {str(k): str(v) for k, v in load_yaml(path).items()}


def resolve(text: str, mapping: dict | None) -> str:
    if not mapping:
        return text
    return PLACEHOLDER.sub(lambda m: mapping.get(m.group(1), m.group(0)), text)


def resolve_tree(obj, mapping: dict | None):
    """resolve() on every string in a nested structure."""
    if isinstance(obj, str):
        return resolve(obj, mapping)
    if isinstance(obj, list):
        return [resolve_tree(v, mapping) for v in obj]
    if isinstance(obj, dict):
        return {k: resolve_tree(v, mapping) for k, v in obj.items()}
    return obj


def placeholders_in(text: str) -> list[str]:
    return PLACEHOLDER.findall(text)


# ---------------------------------------------------------------- supported keys

def unsupported_keys(card: dict, spec: dict, prefix: str = "") -> list[str]:
    """Dotted keys of `card` that `spec` does not declare. spec maps a key to None (any value) or to a
    nested spec (a dict, or a set/tuple of leaf names) that its mapping value must satisfy."""
    out = []
    for key, value in card.items():
        dotted = f"{prefix}{key}"
        if key not in spec:
            out.append(dotted)
            continue
        sub = spec[key]
        if sub is None or not isinstance(value, dict):
            continue
        if not isinstance(sub, dict):
            sub = {k: None for k in sub}
        out += unsupported_keys(value, sub, dotted + ".")
    return out
