"""Ideogram 4 (FP8 DiT + unconditional DiT, Qwen3-VL encoder): trained with musubi-tuner through the host
launcher run.sh (see sdtrain/backends/musubi.py). Family defaults: configs/families/ideogram4.yaml.
"""
from __future__ import annotations

from .base import Family


class Ideogram4(Family):
    name = "ideogram4"
    backend = "musubi"


FAMILY = Ideogram4()
