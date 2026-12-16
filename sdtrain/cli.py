"""Command line: render a card, or diff it against the frozen card in a plan or run note (the launch gate).

  python3 -m sdtrain render configs/projects/<project>/<family>/<series>/r18.yaml
  python3 -m sdtrain render <card> --only command|table|toml|job [--placeholders]
  python3 -m sdtrain diff <card> .run-notes/plans/<plan>.md

Placeholders `<key>` are filled from configs/local.yaml (git-ignored); without it, render refuses unless
--placeholders is given. Exit codes: 0 ok; 1 diff found a difference; 2 the card is invalid or cannot render.
Needs PyYAML.
"""
from __future__ import annotations

import argparse
import sys

from .core.card import LOCAL_DEFAULT, CardError, load_card, load_local, placeholders_in, resolve
from .core.diff import diff
from .core.render import artifacts, backend_of, launch_command, params_table


def _check_resolved(card: dict, cmd: str, mapping: dict | None, local: str) -> None:
    left = sorted(set(placeholders_in(cmd)))
    if left:
        raise CardError(f"unresolved placeholders {left}: create {local} from configs/local.example.yaml, "
                        f"or pass --placeholders")
    wd = resolve(backend_of(card).working_directory(card), mapping)
    if not wd.startswith("/"):
        raise CardError(f"working directory {wd!r} must be absolute (systemd-run units start in $HOME)")


def render_sections(card: dict, mapping: dict | None) -> dict:
    """{section: text} in print order: command, table, then the backend's artifacts."""
    out = {"command": launch_command(card, mapping), "table": params_table(card, mapping)}
    out.update(artifacts(card, mapping))
    return out


def run_render(card: dict, mapping: dict | None, only: str | None, placeholders: bool, local: str) -> int:
    sections = render_sections(card, mapping)
    if not placeholders:
        _check_resolved(card, sections["command"], mapping, local)
        for name, text in sections.items():
            left = sorted(set(placeholders_in(text))) if name != "table" else []
            if left:
                raise CardError(f"{name}: unresolved placeholders {left}: fill {local}, or pass --placeholders")
    if only:
        if only not in sections:
            raise CardError(f"no section {only!r} for this card (have: {', '.join(sections)})")
        print(sections[only].rstrip("\n"))
        return 0
    titles = {"command": f"launch ({card['name']})", "table": "card params (formats.md order)"}
    titles.update(getattr(backend_of(card), "ARTIFACT_TITLES", {}))
    print("\n\n".join(f"# {titles.get(k, k)}\n{v.rstrip()}" for k, v in sections.items()))
    return 0


def run_diff(card: dict, frozen_path: str, mapping: dict | None) -> int:
    with open(frozen_path, encoding="utf-8") as fh:
        diffs, warns = diff(card, fh.read(), mapping)
    for w in warns:
        print(f"note: {w}")
    for d in diffs:
        print(f"DIFF: {d}")
    if diffs:
        print(f"BLOCK: {card['name']} differs from the frozen card in {frozen_path}; do not launch, ask.")
        return 1
    print(f"OK: {card['name']} matches the frozen card in {frozen_path}.")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m sdtrain", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("render", "diff"):
        p = sub.add_parser(name)
        p.add_argument("card", help="run card, configs/projects/<project>/<family>/<series>/r<NN>.yaml")
        if name == "diff":
            p.add_argument("frozen", help="plan or run note holding the frozen training card")
        else:
            p.add_argument("--only", help="print one section: command, table, or a backend artifact (toml, job)")
        p.add_argument("--local", default=LOCAL_DEFAULT, help="placeholder values (default: configs/local.yaml)")
        p.add_argument("--placeholders", action="store_true", help="leave <key> placeholders unresolved")
    args = ap.parse_args(argv)
    try:
        card = load_card(args.card)
        mapping = None if args.placeholders else load_local(args.local)
        if args.cmd == "diff":
            return run_diff(card, args.frozen, mapping)
        return run_render(card, mapping, args.only, args.placeholders, args.local)
    except CardError as e:
        print(f"INVALID: {e}", file=sys.stderr)
        return 2


def legacy_main(argv: list[str] | None = None) -> int:
    """scripts/render_run.py's interface: <run> [--base] [--local] [--placeholders] [--only] [--diff]."""
    ap = argparse.ArgumentParser(description="Render a training card (shim over python3 -m sdtrain).")
    ap.add_argument("run", help="run card, configs/projects/<project>/<family>/<series>/r<NN>.yaml")
    ap.add_argument("--base", help="legacy: one base file merged under the run file instead of the layers")
    ap.add_argument("--local", default=LOCAL_DEFAULT, help="placeholder values (default: configs/local.yaml)")
    ap.add_argument("--placeholders", action="store_true", help="leave <key> placeholders unresolved")
    ap.add_argument("--only", help="print one section: command, table, toml, job")
    ap.add_argument("--diff", metavar="CARD_MD", help="compare with the frozen card in a plan or run note")
    args = ap.parse_args(argv)
    try:
        card = load_card(args.run, args.base)
        mapping = None if args.placeholders else load_local(args.local)
        if args.diff:
            return run_diff(card, args.diff, mapping)
        return run_render(card, mapping, args.only, args.placeholders, args.local)
    except CardError as e:
        print(f"INVALID: {e}", file=sys.stderr)
        return 2
