"""Trainer backends: each turns a merged card into that trainer's launch argv and files.

A backend module provides NAME, KEYS (card keys it adds), REQUIRED (dotted fields), validate(card) -> errors,
working_directory(card), launch_argv(card), artifacts(card, mapping) -> {section: text}, ARTIFACT_TITLES and
row_values(card, values). It is imported lazily so that ai_toolkit_entry.py (run on the training host with
the trainer's python) needs nothing from here.
"""
from __future__ import annotations

import importlib

from ..core.card import CardError

BACKENDS = ("musubi", "ai_toolkit")


def get_backend(name: str):
    if name not in BACKENDS:
        raise CardError(f"unknown backend {name!r} (known: {', '.join(BACKENDS)})")
    return importlib.import_module(f"{__name__}.{name}")
