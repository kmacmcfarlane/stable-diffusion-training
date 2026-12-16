"""Model families, registered by name (the folder name under configs/projects/<project>/)."""
from __future__ import annotations

from ..core.card import CardError
from . import ideogram4, ideogram46

FAMILIES = {f.name: f for f in (ideogram4.FAMILY, ideogram46.FAMILY)}


def get_family(name: str):
    try:
        return FAMILIES[name]
    except KeyError:
        raise CardError(f"unknown model family {name!r} (known: {', '.join(sorted(FAMILIES))})") from None
