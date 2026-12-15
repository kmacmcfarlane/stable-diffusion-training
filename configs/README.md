# Training cards

A run is described by two YAML files: a per-model base (`<model>/base.yaml`: trainer and launcher
constants, defaults) and a per-run override (`<model>/runs/r<NN>.yaml`: the name and whatever the
run changes). `scripts/render_run.py` merges them (run keys win, maps merge key by key, lists are
replaced), validates the result and renders:

1. the `systemd-run` launch command for the launcher on the training host
   (`run.sh NAME LR STEPS AESTHETICS ART_STYLE [RECIPE] [EXTRA...]`, env `RES`, `SAVE_EVERY`,
   `GRID_EVERY`, `SEEDS`, `SEEDARGS`);
2. the card's params table, in the fixed order of
   `.claude/skills/experiment-loop/references/formats.md` (`focus` keys are bolded, `notes` fill the
   Notes column);
3. the `dataset.toml` resolution line to check at launch.

```sh
python3 scripts/render_run.py configs/ideogram4/runs/r16.yaml                 # all three
python3 scripts/render_run.py configs/ideogram4/runs/r16.yaml --only command  # just the command
python3 scripts/render_run.py configs/ideogram4/runs/r16.yaml --diff <plan or run note>.md
```

Needs PyYAML. Tests: `python3 -m unittest discover -s scripts/tests`.

## Placeholders

Host paths and private dataset strings are never committed. Cards use `<key>` placeholders, filled
from `configs/local.yaml` (git-ignored; copy `configs/local.example.yaml`). Without that file the
command refuses to render unless you pass `--placeholders`. The working directory must resolve to an
absolute path (a queued `systemd-run --user` unit starts in `$HOME`).

## What validation checks

- Required fields are present; `lr` is a quoted string (`"1.2e-4"`) so the name and command keep
  its spelling.
- The name follows the naming rule: `r<NN>-<recipe>…`, the schedule tag (`cos<cycles>`, `f` when
  the LR has a floor), `-lr<lr>-`, `-seed<seed>`, `-<res>` when not the default resolution, and
  `-ds-<dataset version>` from r16 on.
- Cosine with restarts (`cosine_restarts_floor`, the repo's `lr_schedules.CosineRestartsWarmupMinLR`):
  `steps = warmup + cycles × cycle_steps`, and every LR minimum (`warmup + N × cycle_steps`) lands on
  the save grid.
- Anything the launcher cannot express fails: run.sh fixes batch, caption version, timestep sampling
  and caption dropout. Seed, rank/alpha and optimizer are passed in EXTRA (run.sh hard-codes them
  before EXTRA, and the trainer keeps the last value). Extra flags must be single words, because
  run.sh splits EXTRA on spaces.

## The launch gate

Before a launch, `--diff` compares the rendered run with the frozen training card (a plan, or the
Overview of a run note). It finds the card whose heading names the run in full, reads its params
table and compares facts row by row (numbers, cycles, floor, flags; wording and the Notes column are
ignored). If the card has a `Launch: \`…\`` line, it also compares that command argument by
argument, after filling placeholders in both. A fact the card does not state is listed as unchecked.
Any difference, or a row only one side has, exits 1: do not launch, ask
(`experiment-loop` skill § Gates).

## Adding a run

Copy the nearest run file, change the name and what the run is about, then render and diff it
against the plan's card. A change that `run.sh` cannot express belongs in a new launcher (checked
against `launcher.md5` in the base) before it belongs in a card.
