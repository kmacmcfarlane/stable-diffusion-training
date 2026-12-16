# stable-diffusion-training

Tooling, configs and experiment notes for training image models (LoRAs) on a single GPU training host.
This repo does not hold training data, model weights, caches or outputs.

## Read first: the local setup

**`AGENTS_LOCAL.md`** (repo root, git-ignored) holds everything specific to this operator's machines: the training
host's name and paths, where datasets, checkpoints, shipped LoRAs and renders live, how to give the operator clickable
links, the peer sessions (sampler, others) and private data locations. Read it in full at the start of every session.
If it is missing (a fresh clone), copy `AGENTS_LOCAL.example.md` to `AGENTS_LOCAL.md` and fill it in with the operator.

## Where things live

| What | Where |
|---|---|
| Knowledge base (public) | `kb/`: what worked and failed, by model, practice and dated experiment. Start at `kb/INDEX.md`; charter `kb/KB.md` |
| Plans, run notes, study notes (private) | `.run-notes/`: git-ignored, its own git repo. Formats in `.claude/skills/experiment-loop/references/formats.md`; index via `scripts/run_notes_index.py` |
| Private research, investigations, reports, review images | `local/`: git-ignored, its own git repo. **Start at `local/INDEX.md`** |
| Work items | `.work-items/` (`wi` CLI, work-items skill) |
| Training cards and launch rendering | `configs/` + `sdtrain/` (see § Training code and configs) |
| Host paths (datasets, checkpoints, LoRAs, renders, sampler outputs) | `AGENTS_LOCAL.md` |
| Sandbox operation only (config, env, ralph, scratch) | `.claude-sandbox/` (its own sidecar repo); not for research or notes |

## Layout

- `kb/`: the public knowledge base.
- `sdtrain/`, `configs/`: training code and cards (next section).
- `scripts/`: helpers (EMA, run-notes index, telemetry) and thin shims (`render_run.py`, `lr_schedules.py`).
- `.claude/skills/`: general, public skills (`experiment-loop`, `stable-diffusion`).

Add a directory when its first real file lands. Don't create empty scaffolding.

## Training code and configs

- **Every launch is rendered by sdtrain from a card**; never hand-write a launch command or trainer config.
  `python3 -m sdtrain render <card>` prints the `systemd-run` command, the card params table and the backend's
  files (ai-toolkit: the job YAML); `python3 -m sdtrain diff <card> <plan>.md` is the launch gate.
- Cards: `configs/projects/<project>/<family>/<series>/r<NN>.yaml`, a series being one plan (folder = plan id),
  merged over `configs/families/<family>.yaml` → `projects/<project>/project.yaml` → `<family>/base.yaml`; host
  paths are `<placeholders>` filled from git-ignored `configs/local.yaml`. Details: `configs/README.md`.
- Families: `ideogram4` → musubi (host `run.sh`), `ideogram46` → ai-toolkit (via
  `sdtrain/backends/ai_toolkit_entry.py`, which adds our LR schedules and grad-norm logging without editing
  ai-toolkit). A card key the family/backend doesn't support is refused. Architecture, how to add a family or
  backend, and the ai-toolkit source evidence: `sdtrain/README.md`.
- Tests: `python3 -m unittest discover -s sdtrain/tests` and `-s scripts/tests` (r14/r16 musubi goldens).

## Current thread: Ideogram 4 style LoRA, moving to Ideogram 4.6

Work item `spike-ideogram-4-json-captioning-for-a-p-e856`: an art-style LoRA (trigger `psai4rt`) for Ideogram 4 with
musubi-tuner, captioned in Ideogram's structured JSON format. Background: `local/research/ideogram4-spike/`
(`01-recon-and-decisions.md`, `02-community-captioning-findings.md`; upstream copies under `sources/`).

Settled facts that are easy to get wrong:

- Captions must pass Ideogram's `caption_verifier.py`. Key order matters, and bbox order is
  `[ymin, xmin, ymax, xmax]` in integers 0-1000. Many guides use x-first, which is wrong.
- Serialize captions minified: `json.dumps(c, separators=(",", ":"), ensure_ascii=False)`.
- Put the trigger word inside the JSON (e.g. in `high_level_description`), never as a bare prefix in front of it.
- The Qwen3-VL text encoder has a hard limit of 2048 tokens. A BF16 text cache costs about 100 MB per image at
  ~940 tokens: a disk cost, not VRAM.
- The Ideogram 4 DiT is FP8 only. musubi LoRAs touch the conditional DiT only and are applied as forward hooks
  (ComfyUI merges them, so results can differ).
- Ideogram 4 / 4.6 weights carry a non-commercial license.

Current best Ideogram 4 style-LoRA recipe and why: `kb/notes/experiments/2026/2026-12-15-ideogram4-lora-series-r11-r15.md`.
Ideogram 4.6 Dev (next base; trainers, editing): `kb/notes/models/ideogram-4-6.md`.

## Working agreement

- **Aim:** LoRAs that look right in the operator's own ComfyUI pipeline. Judge results there (via the
  checkpoint-sampler session); trainer-side samples are a rough signal at most.
- **Roles:** the agent plans experiments and runs them within a plan the operator approved (a training run launches
  only on the operator's `go r<NN>`; decision model in the `experiment-loop` skill § Gates), keeps every run watched
  (eager startup check, then a finish watcher) and logged to the operator's self-hosted W&B; the operator reviews and
  steers. Agent-judged results stay evidence grade E2 until the operator verifies them (`kb/KB.md` § Evidence grades).
- **Loop:** finding → web research on it (research skill, landing in `kb/`) → a graded proposal → watched run →
  decision-first ComfyUI review → report. Procedure, commands and report template: the `experiment-loop` skill
  (`.claude/skills/experiment-loop/SKILL.md`); read it before planning, launching or reporting a run.
- **Studies are reusable templates** (prompts × seeds × strengths × settings, base included) applied to new runs and
  checkpoints; keep a small library instead of a new study per question (`experiment-loop` skill, step 5).
- **Keep documentation current as you go:** plans and run/study notes in `.run-notes/`, `kb/`, this file, the skills,
  `local/INDEX.md`, and the sampler repo's docs (via its session) when a convention changes.
- **Reports** always end with how the operator can review (where to look, what to look at first, what it answers) and
  how to steer (a reply format, which session needs a go).
- **Improve the method:** when a run or the operator's feedback shows a better way of working, edit the
  `experiment-loop` skill (or this file) in the same piece of work.
- **Durable context lives in the repo, not in the global memory tool:** how we work in this file or the skills,
  settled knowledge in `kb/`, plans and run notes in `.run-notes/`, private working notes in `local/`, machine
  specifics in `AGENTS_LOCAL.md`. Do not use the memory tool for this repo.

## Skills: general vs the operator's own

- **General skills** live under `.claude/skills/<name>/` and are public and generic: model facts, pipeline behaviour,
  prompting per model family, evaluation practice, fed from `kb/`. When one proves useful beyond this repo, propose
  promoting it to the operator's plugins marketplace instead of copying it.
- **The operator's workflow profile** (models, settings habits, favourite prompts, taste) is private:
  `local/research/operator-workflow/workflow-profile.md`. Read it when choosing defaults (CFG, steps, prompts); never
  copy its contents into a checked-in file. A general skill may say "use the operator's profile if present".

## This repository is public

Everything checked in here (code, prompts, configs, `kb/`, this file) is published. Before committing, check that it
holds none of the following:

- Training images, captions or descriptions of specific dataset images, third-party artwork, or artist and
  dataset-source names. Refer to a dataset generically.
- Secrets of any kind: API keys, tokens, webhook URLs, even in pasted logs or commands. Name where a secret lives,
  never its value.
- Personal details, private host names, IP addresses, internal service URLs, absolute home paths. Commands and configs
  use placeholders (`<dataset_dir>`, `<output_dir>`) or relative paths; machine specifics go in `AGENTS_LOCAL.md`.
- Private source material (chat transcripts, personal notes) pasted verbatim: summarise it into findings with
  provenance, and keep the original in `local/`.

Raw experiment data that touches the dataset (caption runs, comparison pages, preview images, ratings) stays in
`local/` or on the training host. Hardware is named generically in published notes ("96 GB workstation GPU").
Before any push, run the pre-push content check (work item `pre-push-content-check-of-local-main-fin-21f7` records the
procedure) over `git diff origin/main..main` and the commit messages.

## Knowledge base

Research: [RESEARCH.md](RESEARCH.md) — where this repo's research lands and its shape; read it before researching or
citing research here.

- When an experiment finishes, or a finding or best practice is settled, land it in `kb/` (an experiment note, and the
  practice or model notes it changes) in the same piece of work. Follow `kb/KB.md` for layout, limits and privacy.
- Keep this file current with the knowledge base: add a one-line pointer here for a settled fact agents need on every
  task, rather than copying the note.

## Conventions

- Run commands on the training host over SSH. Long-running jobs (training, caching, batch captioning) go in `tmux` or
  `systemd-run --user` there, not tied to an SSH session.
- Record measurements (peak VRAM, step time, token counts, verifier pass rates) in run notes or `local/research/`,
  with the command that produced them.
- Never commit API keys: they go in `.claude-sandbox/env` or on the training host; `.env*` is gitignored.
- Commit messages: `<verb>: <area> - <what>` (e.g. `added: captioning - image to JSON prompt`). **No session-link
  trailers** (`Claude-Session:` lines) in commits of this repo (operator rule, 2026-12-16).
- `local/`, `.run-notes/` and `.claude-sandbox/` are git-ignored, each with its own git repo; commit there with
  `git -C <dir> ...`.
- The GitHub remote is public (`origin`). `gh` is not in the sandbox image. Don't push unless asked, and only after
  the pre-push content check.
