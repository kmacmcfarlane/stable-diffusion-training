---
question: Does a rank-32 Ideogram 4 LoRA with the split trigger phrase learn a painted visionary-art style, and at which step?
run: none (source: this repo's Ideogram 4 spike, 2026-12; notes in the untracked sidecar)
date: 2026-12-07
retrieved: 2026-12-07
intensity: standard
shape: kb
confidence: uncertain
supersedes: []
volatile: true
audience: agents
---
# Ideogram 4 LoRA r01: split trigger phrase, LR 1e-4, 4,000 steps (2026-12-07)

**TL;DR:** the first Ideogram 4 LoRA run in this KB: rank 32, AdamW8bit, constant 1e-4,
4,000 steps at 1024, on the 225-image painted visionary-art set with v3.2 JSON captions and the
operator's Qwen-Image trigger phrase split across the style fields. **Result: clean but weak style; trigger slug carries nothing; next run raises LR to 2e-4.**

## Goal

A working baseline: the recipe most likely to succeed, before any exploration (arms,
resolution, rank, captioner cost).

## Setup

- Model and trainer: Ideogram 4, musubi-tuner LoRA (conditional DiT only, forward hooks);
  [model note](../../models/ideogram-4.md).
- Dataset: 225 images, painted visionary-art style, captions from prompt v3.2
  ([series](2026-12-07-ideogram4-caption-prompt-series.md)), `elements: []`, minified JSON.
- Trigger placement ([trigger-words-and-phrases](../../practices/trigger-words-and-phrases.md#structured-captions-eg-json-schemas)):
  - `high_level_description`: `psai4rt. <per-image content>`
  - `art_style`: `psychedelic visionary art, fractal geometry, ornate maximal detail`
  - `aesthetics`: `surreal atmosphere`
  - `lighting`, `medium`, `color_palette`, `background`: per image.
- Training: rank 32 / alpha 32, AdamW8bit, **constant LR 1e-4**, batch 1, 1024 buckets,
  gradient checkpointing, latents and BF16 text cached, 4,000 steps, checkpoint every 250.
  Measured ~22 GB peak at 1.73 s/it.
- Steps 4,000 rather than the planned ~2,500: checkpoints are cheap and the LR band is narrow
  ([learning-rate-and-schedules](../../practices/learning-rate-and-schedules.md)), so a longer run
  with dense checkpoints shows where it bakes.
- Evaluation: a shared base-model grid per phrase, then grids every 500 steps: 14 prompts x seeds
  1 and 2 x two presets, `V4_DEFAULT_20` (normal CFG) and a guidance-1 preset (CFG 1, the
  conditional pass alone) ([evaluating-runs](../../practices/evaluating-runs.md)).
- Tracking: self-hosted W&B (see the wandb pitfall in the model note).

## Decision tree after r01 (planned)

- Style transfers and content follows the prompt → confirm in ComfyUI (merge vs hook), then a
  1536 run, then a boxed-prompt layout check.
- Style weak at all steps → LR 2e-4 or more steps; then full per-image style text plus the phrase.
- Style present but dataset content bleeds → earlier checkpoint or lower LR; check the HLDs.
- Broken from the first checkpoint → pipeline check (10-image overfit, re-cache, step-0 compare).

## Results

Grids at base and every 500 steps (14 prompts x 2 seeds x normal CFG / CFG1), reviewed by eye; average
loss flat at ~0.78 throughout (uninformative for this model).

| Step | Style, normal CFG (0-3) | Adherence | CFG1 style / adherence | Refusal cards |
|---|---|---|---|---|
| base | 1 (ornament pasted on top) | 3 | 1 / 1 | 10 (short prompts, seed 1) |
| 500 | 2 (heavy lace overlay) | 2 | 2 / 1 | 0 |
| 1000 | 2 | 1.5 | 2 / 1 | 0 |
| 1500-2500 | 1.5-2 | 2.5 | 2 / 1 | 0 |
| 3000-3500 | 1.5-2 | 2.5 | 2 / 1.5 | 0 |
| 4000 | 2 (most worked-in) | 3 | 2 / 1.5 | 0 |

- Style moves from ornament laid over the image to texture worked into the subject by ~1500 steps, then
  stops growing: undertrained at 1e-4 for this recipe. Nothing fried or oversaturated at normal CFG; CFG1
  layouts fixed from step 500 and not worsening.
- Ablations: the bare slug with neutral style fields looks the same as no trigger at all (the slug
  carries no style); phrase without slug looks almost the same as phrase with slug (all style comes from
  the phrase); no trigger and no phrase shows only a mild painterly drift by 3500-4000 (no motif leak).
- Anchor (dataset-like) prompts are clearly closer to the dataset look than base from ~1500 steps.
- Text ('LUMEN') renders correctly at normal CFG after step 1000; garbled at CFG1.
- The LoRA removed every refusal card the base model drew for short prompts.
- Best checkpoint: step 4000 (step 3000 the alternative).

Next (decision branch "style weak"): same recipe at LR 2e-4. Trigger-word binding needs a separate run in
which the slug is the only style signal, since no LR makes the slug matter while every caption also
carries the phrase. Evaluation prompts lengthened to ~260-300 tokens and a third seed added.

## Informed

To be filled with the results: [ideogram-4](../../models/ideogram-4.md),
[trigger-words-and-phrases](../../practices/trigger-words-and-phrases.md),
[learning-rate-and-schedules](../../practices/learning-rate-and-schedules.md).

## History

- 2026-12-07: created with the setup; results added after the grid review.
