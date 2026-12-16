#!/usr/bin/env python3
"""Shim over sdtrain (kept for muscle memory and the tests): render a training card, or --diff it against
the frozen card in a plan or run note. Prefer `python3 -m sdtrain render|diff <card>`.

  python3 scripts/render_run.py configs/projects/psyart/ideogram4/<series>/r16.yaml
  python3 scripts/render_run.py <card> --diff .run-notes/plans/<plan>.md
  python3 scripts/render_run.py <card> --only command --placeholders

Exit codes: 0 ok; 1 --diff found a difference; 2 the card is invalid or cannot be rendered. Needs PyYAML.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sdtrain.cli import legacy_main as main  # noqa: E402
from sdtrain.core.card import (  # noqa: E402,F401
    LOCAL_DEFAULT, PLACEHOLDER, CardError, deep_merge, load_card, load_local, placeholders_in, resolve)
from sdtrain.core.diff import diff, facts, parse_frozen_card  # noqa: E402,F401
from sdtrain.core.launch import shell_quote  # noqa: E402,F401
from sdtrain.core.naming import name_errors, run_tag  # noqa: E402,F401
from sdtrain.core.render import (  # noqa: E402,F401
    ROWS, dataset_toml_line, launch_argv, launch_command, params_rows, params_table, validate)
from sdtrain.core.schedules import SCHEDULE_CLASS, schedule_minima  # noqa: E402,F401

if __name__ == "__main__":
    sys.exit(main())
