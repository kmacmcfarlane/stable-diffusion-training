# Training cards

A run is described by one card file, `projects/<project>/<family>/<series>/r<NN>.yaml`, holding only what the
run sets (its name, ref, LR, steps, seed, and whatever it changes). `python3 -m sdtrain` merges the card over its
layers, validates the result and renders it through the family's backend (library: [sdtrain/README.md](../sdtrain/README.md)).

```
configs/
  families/<family>.yaml                 1. family defaults and trainer constants (public, generic)
  projects/<project>/project.yaml        2. the project: dataset, captions, W&B project
  projects/<project>/<family>/base.yaml  3. the project's defaults for that family (optional)
  projects/<project>/<family>/<series>/r<NN>.yaml   4. the run; a series = one experiment plan
  local.yaml                             5. placeholder values (git-ignored; copy local.example.yaml)
```

Later layers win; maps merge key by key; lists are replaced. Families today: `ideogram4` (musubi-tuner through
the host launcher `run.sh`) and `ideogram46` (ai-toolkit). Run ids (r17, r18 …) are global across families,
so W&B, notes and the sampler keep one namespace.

```sh
python3 -m sdtrain render configs/projects/psyart/ideogram4/2026-12-15-keeper-reseed-r16/r16.yaml
python3 -m sdtrain render <card> --only command        # or table, toml (musubi), job (ai-toolkit)
python3 -m sdtrain diff <card> <plan or run note>.md   # the launch gate
```

Rendering prints the `systemd-run` launch command, the card's params table in the fixed order of
`.claude/skills/experiment-loop/references/formats.md` (`focus` keys bolded, `notes` in the Notes column),
and the backend's own artifacts: musubi the `dataset.toml` resolution line to check at launch, ai-toolkit the
job YAML to write to the job path the command names. `scripts/render_run.py <card>` still works (a shim).
Needs PyYAML. Tests: `python3 -m unittest discover -s sdtrain/tests` and `-s scripts/tests`.

## Placeholders

Host paths and private dataset strings are never committed. Layers use `<key>` placeholders, filled from
`configs/local.yaml` (git-ignored; copy `configs/local.example.yaml`). Without that file, render refuses
unless you pass `--placeholders`. The working directory must resolve to an absolute path (a queued
`systemd-run --user` unit starts in `$HOME`).

## What validation checks

- Required fields are present; `lr` is a quoted string (`"1.2e-4"`) so the name and command keep its spelling.
- **Supported keys:** every key in the merged card must be declared by the family (common keys + the
  backend's + the family's). A key the backend cannot use is refused, never dropped (e.g. `adapter` on an
  Ideogram 4 card, `trainer_grids` on an Ideogram 4.6 card).
- The naming rule: `r<NN>-<model tag or caption recipe>…`, the schedule tag (`cos<cycles>`, `f` when the LR has
  a floor), `-lr<lr>-`, `-seed<seed>`, `-<res>` when not the family default, family tags (Ideogram 4.6:
  `-adapter` / `-noadapter`), and `-ds-<dataset version>` from r16 on.
- Cosine with restarts (`cosine_restarts_floor`, `lr_schedules.CosineRestartsWarmupMinLR`):
  `steps = warmup + cycles × cycle_steps`, and every LR minimum (`warmup + N × cycle_steps`) lands on the save
  grid. On ai-toolkit the minima land on the same files as on musubi (sdtrain/README.md § ai-toolkit (a)).
- What the backend cannot express fails:
  - musubi / run.sh fixes batch, caption version, timestep sampling, caption dropout and the W&B project; seed,
    rank/alpha and optimizer go in EXTRA (run.sh hard-codes them before EXTRA, and the trainer keeps the last
    value). Extra flags must be single words, because run.sh splits EXTRA on spaces.
  - ai-toolkit: alpha must equal rank (PEFT format), timestep options from ai-toolkit's lists or
    `ideogram4_shift` / `ideogram46_official` (ours, Ideogram arches, `timestep_bias: balanced` only; the
    latter needs `-tsoff` in the run name), caption dropout not with cached
    text embeddings, grad clip > 0, no warm-up on a constant schedule, `dataset.scale` > 0, `exclude_layers` a
    list of module-name substrings.

## The launch gate

Before a launch, `python3 -m sdtrain diff <card> <plan>.md` compares the rendered run with the frozen training
card (a plan, or the Overview of a run note). It finds the card whose heading names the run in full, reads its
params table and compares facts row by row (numbers, cycles, floor, flags, adapter on/off; wording and the Notes
column are ignored). If the card has a `Launch: \`…\`` line, it also compares that command argument by argument,
after filling placeholders in both. A fact the card does not state is listed as unchecked. Any difference, or a
row only one side has, exits 1: do not launch, ask (`experiment-loop` skill § Gates).

## Adding a run

Copy the nearest run file into the plan's series folder (`<series>` = the plan id), change the name and what the
run is about, then render and diff it against the plan's card. A change the backend cannot express belongs in
the backend (or, for musubi, a new launcher checked against `launcher.md5`) before it belongs in a card.
