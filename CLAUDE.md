# stable-diffusion-training

Tooling, example configs and experiment notes for training image models (LoRAs) on
**lucy**, the GPU server (RTX PRO 6000, 96 GB; see the `mcfacehead:lucy` skill). This repo
does not hold training data, model weights, caches or outputs.

## Where things live

| What | Where |
|---|---|
| Training datasets | lucy: `~/ai/training/stable-diffusion/<dataset>/` (e.g. `psyart/qwen-image/train_data`, 225 images with tag captions). Never copy datasets into this repo. |
| Prior-art configs | lucy: existing TOMLs under the same tree (e.g. `psyart/sdxl-kohya-dreambooth.toml`, kohya-flux sample prompts) |
| Bulk storage (text/latent caches, checkpoints) | lucy's `ai-main` pool (~7 TB free) |
| Inference | ComfyUI on lucy. Real sample grids come from the `kmacmcfarlane/checkpoint-sampler` repo (sample hypercube); trainer-side sampling is for quick checks only |
| Knowledge base (checked in) | `kb/`: what worked and failed in training runs, by model, practice and dated experiment. Start at `kb/INDEX.md`; charter and rules in `kb/KB.md` |
| Plans, run notes, study notes | `.run-notes/` at the main checkout: git-ignored here, its own git repo, private. Formats in `.claude/skills/experiment-loop/references/formats.md`; index via `scripts/run_notes_index.py` |
| Shipped LoRAs (with usage notes) | lucy: `~/ai/models/stable-diffusion/Lora/ideogram4/` (v0.3 = current keeper) |
| Training checkpoints / sampler renders | lucy: `~/ai/models-training/stable-diffusion/Lora/ideogram4/<run>/`; `~/ai/outputs/stable-diffusion/checkpoint-sampler/<training run>/<study>/` |
| Older research and experiment notes | `.claude-sandbox/research/<spike>/`: the sidecar repo, not this one |
| Work items | `.work-items/` (`wi` CLI, work-items skill) |

## Layout

The repo is new. The planned layout, to be created as work lands:

- `captioning/`: image-to-caption pipelines and their system prompts (first: image to
  Ideogram 4 JSON).
- `configs/`: templated training configs. A base plus per-experiment overrides, rendered
  into musubi-tuner `dataset.toml` and training arguments, so that a new iteration doesn't
  mean hand-editing model ids or output names (work item
  `templated-parameterised-training-configs-cfb9`).
- `scripts/`: small helpers (render configs, launch runs on lucy, collect VRAM and loss).

Add a directory when its first real file lands. Don't create empty scaffolding.

## Current thread: Ideogram 4 LoRA spike

Work item `spike-ideogram-4-json-captioning-for-a-p-e856`: an art-style LoRA on psyart
(trigger `psai4rt`) for Ideogram 4 with musubi-tuner, captioned in Ideogram's structured
JSON format. Before touching it, read in full
`.claude-sandbox/research/ideogram4-spike/01-recon-and-decisions.md` (model facts, caption
schema, operator decisions Q1-Q10, VRAM analysis) and `02-community-captioning-findings.md`.
Upstream reference copies are under `sources/` there (see `SOURCES.md`).

Settled facts that are easy to get wrong:

- Captions must pass Ideogram's `caption_verifier.py`. Key order matters, and bbox order is
  `[ymin, xmin, ymax, xmax]` in integers 0-1000. Many guides use x-first, which is wrong.
- Serialize captions minified: `json.dumps(c, separators=(",", ":"), ensure_ascii=False)`.
- Put the trigger word inside the JSON (e.g. in `high_level_description`), never as a bare
  prefix in front of it.
- The Qwen3-VL text encoder has a hard limit of 2048 tokens. A BF16 text cache costs about
  100 MB per image at ~940 tokens: a disk cost, not VRAM.
- The DiT is FP8 only. musubi LoRAs touch the conditional DiT only and are applied as
  forward hooks (ComfyUI merges them, so results can differ).
- Ideogram 4 weights carry a non-commercial license.

Current best Ideogram 4 style-LoRA recipe and why: `kb/notes/experiments/2026/2026-12-15-ideogram4-lora-series-r11-r15.md`.
Ideogram 4.6 Dev (next base; trainers, editing): `kb/notes/models/ideogram-4-6.md`.

## Paths for the operator: clickable links

The operator reads chat in Windows Terminal on their laptop, where lucy's `~/ai` share (`\\lucy\ai`) is mapped
to drive **A:**. Give every lucy path the operator may want to open as a `file:///A:/…` link (works for files and
folders), e.g. lucy `~/ai/outputs/stable-diffusion/comfyui/i46test/` →
`file:///A:/outputs/stable-diffusion/comfyui/i46test/`. Print the link itself on its own line, not only a
markdown label. `http://<comfyui-host>/view?filename=…&subfolder=…&type=output` also works for
ComfyUI outputs, but `file:///A:/` is preferred. `file://host/…`, `sftp://` and UNC paths are not clickable there.
Files outside lucy's `~/ai` (e.g. on the sandbox host) are not reachable this way: copy them under lucy `~/ai`
first (e.g. `~/ai/outputs/stable-diffusion/review/`) and link the copy.

## Working agreement

- **Aim:** LoRAs that look right in the operator's own ComfyUI pipeline. Judge results there
  (via the checkpoint-sampler session); trainer-side samples are a rough signal at most.
- **Roles:** the agent plans experiments and runs them within a plan the operator approved
  (a training run launches only on the operator's `go r<NN>`; decision model in the
  `experiment-loop` skill § Gates), keeps every run watched (eager startup check, then a finish watcher) and logged to the
  operator's self-hosted W&B; the operator reviews and steers. Agent-judged results stay
  evidence grade E2 until the operator verifies them (`kb/KB.md` § Evidence grades).
- **Loop:** finding → web research on it (research skill, landing in `kb/`) → a graded proposal
  → watched run → decision-first ComfyUI review → report. The procedure, commands and report
  template are in the `experiment-loop` skill (`.claude/skills/experiment-loop/SKILL.md`): read
  it before planning, launching or reporting a run.
- **Studies are reusable templates** (prompts × seeds × strengths × settings, base included)
  applied to new runs and checkpoints; keep a small library instead of a new study per question
  (`experiment-loop` skill, step 5).
- **Keep documentation current as you go:** plans and run/study notes in `.run-notes/`, `kb/`,
  this file and the skills, and the sampler repo's docs (via its session) when a convention changes.
- **Reports** always end with how the operator can review (where to look, what to look at
  first, what it answers) and how to steer (a reply format, which session needs a go).
- **Improve the method:** when a run or the operator's feedback shows a better way of working,
  edit the `experiment-loop` skill (or this file) in the same piece of work. Methods are meant
  to evolve toward the repo's aim.
- **Durable context lives in the repo, not in the global memory tool:** how we work goes in
  this file or the `experiment-loop` skill, settled knowledge and graded findings in `kb/`,
  plans and run/study notes in `.run-notes/`, private working notes in the sidecar. The memory tool is global to every project, is not
  organised around this problem and accumulates clutter; do not use it for this repo.

## Skills: general vs the operator's own

Keep general method separate from the operator's personal workflow:

- **General skills** live in this repo under `.claude/skills/<name>/` and are public and
  generic: model facts, pipeline behaviour, prompting per model family, evaluation practice,
  fed from `kb/`. Examples: `experiment-loop`, `caption-compare`, `stable-diffusion`. When a
  skill proves useful beyond this repo, propose promoting it to the operator's plugins
  marketplace instead of copying it.
- **The operator's workflow profile** (their models, settings habits, favourite prompts, taste)
  is private and lives only in the sidecar: `.claude-sandbox/research/operator-workflow/`
  (`workflow-profile.md` first). Read it when choosing defaults (CFG, steps, prompts) for this
  operator; never copy its contents into a checked-in file. A general skill may say "use the
  operator's profile if present", nothing more.

## This repository is public

Everything checked in here (code, prompts, configs, `kb/`, this file) is published. Before
committing, check that it holds none of the following:

- Training images, captions or descriptions of specific dataset images, third-party artwork,
  or artist and dataset-source names. Refer to a dataset generically.
- Secrets of any kind: API keys, tokens, webhook URLs, even in pasted logs or commands. Name
  where a secret lives, never its value.
- Personal details, private host names, IP addresses or internal service URLs. Commands and
  configs use placeholders (`<dataset_dir>`, `<output_dir>`) or relative paths.
- Private source material (chat transcripts, personal notes) pasted verbatim: summarise it into
  findings with provenance, and keep the original in the untracked sidecar (`.claude-sandbox/`).

Raw experiment data that touches the dataset (caption runs, comparison pages, preview images,
ratings) stays in the sidecar. Hardware is named generically in published notes ("96 GB
workstation GPU"). The operator-specific environment above (server name, paths under `~/ai/`)
is the one exception, kept so agents here can find things.

## Knowledge base

Research: [RESEARCH.md](RESEARCH.md) — where this repo's research lands and its shape; read it before researching or citing research here.

- When an experiment finishes, or a finding or best practice is settled, land it in `kb/`
  (an experiment note, and the practice or model notes it changes) in the same piece of work.
  Follow `kb/KB.md` for layout, limits and the privacy rules.
- Keep this file current with the knowledge base: when `kb/` gains a settled fact that agents
  need on every task here (a model gotcha, a rule of thumb), add a one-line pointer to the note
  here rather than copying the note.

## Conventions

- Run commands on lucy over SSH. Long-running jobs (training, caching, batch captioning)
  go in `tmux` or `systemd-run --user` on lucy, not tied to an SSH session.
- Record measurements (peak VRAM, step time, token counts, verifier pass rates) in the
  spike's notes under `.claude-sandbox/research/`, with the command that produced them.
- Never commit API keys (Anthropic, xAI/Grok): they go in `.claude-sandbox/env` or on
  lucy, and `.env*` is gitignored.
- Commit messages: `<verb>: <area> - <what>` (e.g. `added: captioning - image to JSON
  prompt`), matching the repo's history.
- `.claude-sandbox/` is gitignored here and has its own sidecar git repo
  (`git -C .claude-sandbox ...`). Research notes are committed there.
- The GitHub remote is public (`origin`). `gh` is not in the sandbox image. Don't push unless asked.
