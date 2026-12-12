---
kind: research-kb
established: 2026-12-07
scheme: mixed
audiences: [operator, agents]
thresholds:
  models:      {notes_per_dir: 12}
  practices:   {notes_per_dir: 12}
  experiments: {notes_per_dir: 60, partition: by-year}
  index_rows: 60
  hops_to_answer: 2
  orphan_notes: 0
  stale_days: 180
last_fit_check: 2026-12-12
last_rebalance: none
---
# Image-model training knowledge base

## Purpose

What has worked and failed when training image models (LoRAs and finetunes): settings,
captioning, trigger strategy, evaluation and hardware limits, from our own runs and outside
sources, to choose the next experiment's settings.

## Audiences

The operator and future agent sessions. Notes are written for agents too: stable headings, a
TL;DR at the top that reads correctly out of context, no pronouns without antecedents.

## Access patterns

- Q: What learning rate, steps and optimiser worked, or broke, for model X with method Y?
  → INDEX → Models → `notes/models/<model>.md` (settings section, links to experiments)
- Q: How should captions and trigger words or phrases be built for model X, and why?
  → INDEX → Practices → `notes/practices/captioning.md` / `trigger-words-and-phrases.md`
- Q: How do we tell a run is undertrained or overbaked (sampling, CFG 1, checkpoints)?
  → INDEX → Practices → `notes/practices/evaluating-runs.md`
- Q: How should a VLM write structured (JSON) captions, and which captioner is best?
  → INDEX → Practices → `captioning.md` / `comparing-captioners.md` / `measuring-prompt-leakage.md`
- Q: What fits in GPU memory, and at what speed, per model, method and resolution?
  → INDEX → Practices → `notes/practices/memory-and-speed.md` (general advice; measured
  examples from a 96 GB card where we have real data) → model notes for per-model tables
- Q: What did experiment Z find, and what did we decide afterwards?
  → INDEX → Experiments → `notes/experiments/README.md` → `notes/experiments/<YYYY>/<note>.md`

## Organising scheme

`mixed`, three areas under `notes/`, each with a `README.md` that is its local index:

- `models/` — **by-entity**: one note per model or trainer (facts, licence, settings that
  worked or broke, memory/speed measurements, pitfalls). Limit 12 notes before splitting.
- `practices/` — **topic-tree** (flat while small): one note per practice topic (captioning,
  trigger words and phrases, learning rate and schedules, evaluation, memory and speed).
  Limit 12 notes before splitting into sub-areas.
- `experiments/` — **timeline**: one dated note per run or run series,
  `experiments/<YYYY>/<YYYY-MM-DD>-<slug>.md`, listed in `experiments/README.md`; up to 60
  notes per year directory. `INDEX.md` lists only the experiments README and the latest few,
  so a long experiment log never crowds the index.

The information splits three ways: facts about a thing (model), advice that generalises
(practice), and evidence with a date (experiment). Practice and model notes cite the experiment
notes that changed them; an experiment note links back to the practices it informed.

## Evidence grades

Every claim in a note carries one grade, written in brackets after it, and a note's TL;DR states the
grade of what it rests on. Our own controlled experiments outrank outside talk, however confident.

| Grade | Meaning |
|---|---|
| **E1 verified** | Our own experiment, result reviewed and confirmed by the operator |
| **E2 ours** | Our own experiment, result judged by an agent (sub-agent review of samples), not yet operator-verified |
| **E3 reproducible** | Outside source with artifacts that let it be checked: code, a published model with its training config, a bug report with a repro, a reference implementation |
| **E4 reported** | Outside source that states its settings and result but gives nothing to check it with |
| **E5 talk** | Opinion, advice or rumour without settings or results; chatbot advice |
| **G general** | Holds for other models or general practice, not shown for this model (any of the above, borrowed) |

Rules: an E4/E5/G claim never overrides an E1/E2 result; it can only suggest an experiment. When an
outside source contradicts our result, record both with their grades. Promote E2 to E1 when the
operator confirms. Older notes written with [observed]/[advice] tags map to E1-E2/E5.

## Privacy and check-in rules

This repository is public. Everything under `kb/` is checked in and must be safe to publish:

- No training images, no descriptions or captions of specific dataset images, no third-party
  artwork, no artist or dataset-source names. Refer to a dataset generically ("a 225-image
  painted-art style dataset").
- No secrets of any kind: name where a secret lives, never its value. Strip API keys, tokens
  and webhook URLs from pasted logs and commands.
- No personal details, private host names, IP addresses, home-directory paths or internal
  service URLs. Write commands with placeholders (`<dataset_dir>`, `<output_dir>`).
- Private source material (chat transcripts, personal notes) is summarised into findings with
  provenance ("operator's training log, 2026"), never pasted verbatim; the originals stay in the
  untracked sidecar (`.claude-sandbox/`).
- Measurements are fine to publish with their hardware named generically ("96 GB workstation
  GPU, RTX PRO 6000 class").

## Rebalance log

- 2026-12-07 — established (operator charter round: purpose, audiences, access patterns, mixed
  scheme with per-area limits, public-repo privacy rules, RESEARCH.md).
- 2026-12-07 — fit-check after ingesting run 2026-12-07-small-dataset-training-sources: FITS —
  all 5 access patterns answer in 1 hop from INDEX (experiments also via README in 2); models
  1/12, practices 7/12, experiments 2026 2/60, index rows ~14/60, 0 orphans, 0 broken links.
- 2026-12-07 — fit-check after ingesting this repo's Ideogram 4 spike (model note, 2 new practice
  notes, 4 practice edits, 2 experiment notes): FITS — all 6 access patterns answer in 1 hop from
  INDEX (experiments also via README in 2); models 2/12, practices 9/12, experiments 2026 4/60,
  index rows ~20/60, 0 orphans. No rebalance needed; practices nears its limit (split into
  captioning / training / evaluation sub-areas past 12).
- 2026-12-08 — fit-check after ingesting run 2026-12-08-ideogram4-lora-community-findings: FITS. All 6
  access patterns still answer in 1 hop from INDEX (experiments via README in 2). Counts: models 2/12, practices 9/12
  (no new notes; 4 edited), experiments 2026 4/60, index rows ~22/60, 0 orphans. The material fits the
  scheme (model facts and practices); no rebalance.
- 2026-12-12 — fit-check after ingesting run 2026-12-12-style-lora-peak-then-fade: FITS. All 6 access
  patterns answer in 1 hop from INDEX (experiments via README in 2); the new practice note is linked from
  INDEX, the practices README and evaluating-runs. Counts: models 2/12, practices 10/12 (1 new, 4 edited
  incl. the model note), experiments 2026 4/60, index rows ~24/60, 0 orphans. The material fits the scheme
  (a generalising practice plus model facts). Practices is 2 below its limit; split into captioning /
  training / evaluation sub-areas at the next new practice note.
