"""Paths and run lists come from a JSON config kept on the host, never in the repo.

See paths.example.json for the shape (placeholders only). Every path may use '~'.
"""
from __future__ import annotations

import json
from pathlib import Path

METRICS_VERSION = "2"  # bump when a metric definition changes; cached rows are recomputed


class Config:
    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser()
        self.d = json.loads(self.path.read_text())

    def p(self, key: str) -> Path:
        return Path(self.d[key]).expanduser()

    def get(self, key, default=None):
        return self.d.get(key, default)

    @property
    def data_root(self) -> Path:
        return self.p("data_root")

    @property
    def cache_dir(self) -> Path:
        return self.data_root / "cache"
