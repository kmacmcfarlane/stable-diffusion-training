# stable-diffusion-training

Tooling, example configs and experiment notes for training image models (LoRAs) on
**lucy**, the GPU server (RTX PRO 6000, 96 GB; see the `mcfacehead:lucy` skill). This repo
does not hold training data, model weights, caches or outputs.

## Where things live

| What | Where |
|---|---|
| Training datasets | lucy: `~/ai/training/stable-diffusion/<dataset>/` (e.g. `psyart/qwen-image/train_data`, 903 images with tag captions). Never copy datasets into this repo. |
| Prior-art configs | lucy: existing TOMLs under the same tree (e.g. `psyart/sdxl-kohya-dreambooth.toml`, kohya-flux sample prompts) |
| Bulk storage (text/latent caches, checkpoints) | lucy's `ai-main` pool (~7 TB free) |
| Inference | ComfyUI on lucy. Real sample grids come from the `kmacmcfarlane/checkpoint-sampler` repo (sample hypercube); trainer-side sampling is for quick checks only |
| Research and experiment notes | `.claude-sandbox/research/<spike>/`: the sidecar repo, not this one |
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
- No GitHub remote yet, and `gh` is not in the sandbox image. Don't push unless asked.
