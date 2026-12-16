"""LR schedule checks shared by every backend: the shape of a cosine-with-restarts-and-floor schedule and
the rule that every LR minimum lands on the save grid. The schedules themselves are in lr_schedules.py.
"""
from __future__ import annotations

SCHEDULE_CLASS = "lr_schedules.CosineRestartsWarmupMinLR"
SCHEDULE_TYPES = ("constant", "cosine_restarts_floor")


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def schedule_minima(card: dict) -> list[int]:
    """Steps whose checkpoint holds an LR minimum (warm-up + N x cycle)."""
    s = card["schedule"]
    if s.get("type") != "cosine_restarts_floor":
        return []
    return [card["warmup"] + k * s["cycle_steps"] for k in range(1, s["cycles"] + 1)]


def schedule_tag(card: dict) -> str | None:
    """The run-name tag of the schedule: cos<cycles>, plus f when the LR has a floor."""
    s = card["schedule"]
    if s.get("type") != "cosine_restarts_floor":
        return None
    return f"cos{s['cycles']}" + ("f" if s["min_lr_ratio"] > 0 else "")


def schedule_errors(card: dict) -> list[str]:
    """Shape errors: steps = warm-up + cycles x cycle, minima on the save grid. Backend rules are separate."""
    errors: list[str] = []
    s = card["schedule"]
    stype = s.get("type")
    if stype == "constant":
        return errors
    if stype != "cosine_restarts_floor":
        return [f"schedule.type {stype!r} is not supported ({' | '.join(SCHEDULE_TYPES)})"]
    for f in ("cycles", "cycle_steps"):
        if not _is_int(s.get(f)) or s.get(f) < 1:
            errors.append(f"schedule.{f} must be a positive integer, got {s.get(f)!r}")
    ratio = s.get("min_lr_ratio")
    if not isinstance(ratio, (int, float)) or isinstance(ratio, bool) or not 0 <= ratio < 1:
        errors.append(f"schedule.min_lr_ratio must be in [0, 1), got {ratio!r}")
    if errors:
        return errors
    expect = card["warmup"] + s["cycles"] * s["cycle_steps"]
    if card["steps"] != expect:
        errors.append(f"steps {card['steps']} != warm-up {card['warmup']} + {s['cycles']} cycles x "
                      f"{s['cycle_steps']} = {expect}")
    off = [m for m in schedule_minima(card) if m % card["save_every"]]
    if off:
        errors.append(f"LR minima {off} are off the save grid (every {card['save_every']}); minima are "
                      f"warm-up + N x cycle = {schedule_minima(card)}")
    return errors
