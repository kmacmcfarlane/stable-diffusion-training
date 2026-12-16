"""Launch rendering: a `systemd-run --user` unit per run (one unit per run, never tied to an SSH session).
Placeholders stay in the argv; they are resolved only when the command is printed or compared.
"""
from __future__ import annotations

import re

from .card import PLACEHOLDER, resolve

SAFE_ARG = re.compile(r"^[A-Za-z0-9_@%+=:,./-]+$")


def systemd_run_argv(unit: str, working_directory: str, env: list[tuple[str, object]], command: list[str]) -> list[str]:
    """systemd-run argv: a collected user unit with an absolute working directory and env, then the command."""
    argv = ["systemd-run", "--user", f"--unit={unit}", "--collect", f"--working-directory={working_directory}"]
    argv += [f"--setenv={k}={v}" for k, v in env]
    return argv + list(command)


def shell_quote(arg: str, mapping: dict | None = None) -> str:
    """Quote like the plans do: bare when safe, else double quotes. Unresolved placeholders count as safe."""
    probe = resolve(arg, mapping)
    probe_safe = PLACEHOLDER.sub("x", probe)
    if probe and SAFE_ARG.match(probe_safe):
        return probe
    return '"' + re.sub(r'(["\\$`])', r"\\\1", probe) + '"'


def command_string(argv: list[str], mapping: dict | None = None) -> str:
    return " ".join(shell_quote(a, mapping) for a in argv)
