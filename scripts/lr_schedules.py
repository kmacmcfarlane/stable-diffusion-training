"""Shim: the schedules live in sdtrain/core/lr_schedules.py (self-contained; the training host may copy
that file as `lr_schedules.py`). This keeps `import lr_schedules` and
`--lr_scheduler_type lr_schedules.CosineRestartsWarmupMinLR` working with PYTHONPATH=<repo>/scripts.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sdtrain.core.lr_schedules import (  # noqa: E402,F401
    ConstantOffsetLR,
    CosineRestartsWarmupMinLR,
    LambdaLR,
    cosine_restarts_warmup_min_lr,
    offset_multiplier,
)
