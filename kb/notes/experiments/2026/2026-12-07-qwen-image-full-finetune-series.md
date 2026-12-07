---
question: What did the operator's series of Qwen-Image full finetunes on a 225-image style dataset find, run by run, and what was decided?
run: 2026-12-07-small-dataset-training-sources
date: 2026-12-07
retrieved: 2026-12-07
intensity: standard
shape: kb
confidence: well-supported
supersedes: []
volatile: false
audience: agents
---
# Qwen-Image full-finetune series, 225-image style set (runs before 2026-12)

**TL;DR:** 18 runs of a musubi-tuner Qwen-Image **full finetune** on a 225-image painted
visionary-art style dataset. Result: **constant 2e-6, ~9k steps, frozen text encoder, terse
captions, a fixed trigger phrase, dropout 0, no reg** learned the style while keeping CFG 1
usable. Higher LRs damaged the prior (first seen at CFG 1), and lower ones did not move. Dated
2026-12-07 for filing. The runs predate 2026-12 and are listed in log order (the log has no
dates).

## Goal

A style finetune on a blend of painted visionary-art styles. Wanted: the style on arbitrary
prompts, the base model's subject competence kept, and usable at low CFG.

## Setup (common)

- Model: Qwen-Image (original base, then the 2512 base from run 10). Method: full finetune,
  musubi-tuner `qwen_image_train.py`, bf16 / `full_bf16`, Adafactor, batch 1, timestep sampling
  `qinglong_qwen`, gradient checkpointing.
- Dataset: 225 images (1 epoch = 225 steps). Captions: trigger slug, then (from run 10) the
  fixed phrase `psai4rt. psychedelic visionary art, fractal geometry, ornate maximal detail, surreal atmosphere.`,
  then per-image content (VLM paragraphs early, terse tags from run 17).
- Hardware: 24 GB consumer card (runs 1-4), then a 96 GB workstation card (RTX PRO 6000 class).

## Runs

| # | Settings (changes) | Result | Conclusion |
|---|---|---|---|
| 1 | 1024, const 1e-5, 16 ep, dropout 0.35, 30 blocks swapped, fused backward | ~10.6 s/it, VRAM maxed, 22 GB RAM [measured] | Fits 24 GB only just |
| 2 | const **1e-4**, 72 warmup | Broken by epoch 4 | 1e-4 far too high for a full finetune |
| 3 | const 1e-5, 32 ep, 100 warmup, 32 swapped | Better, not fully baked | 1e-5 slow on the original base |
| 4 | **1328 px**, 1e-5, 128 ep, save every 8 ep | Out of disk; ep 104 good but undertrained | Checkpoint size limits cadence |
| 5 | 1024, cosine 3e-5 (10% floor), 500 warmup, 120 ep, sample every 20 ep | Little style change | Try higher LR |
| 6 | 1344, cosine **6e-5**, 120 ep | Over-baked, anatomy problems | Too hot (LR and resolution both changed) |
| 7 | Cosine 1e-5, 4 restarts, 3% floor, TE LR 1e-6, 400 ep | 66 h 7 m, 2.65 s/it [measured]; undertrained | Run was misnamed (AdamW / 1 cycle) |
| 8 | Cosine 2e-5, 2% floor, TE LR 2e-6, 400 ep, ckpt every 10 | Slightly overbaked? | — |
| 9 | Same, peak 1.4e-5 | Not recorded | — |
| 10 | **2512 base**, const 2e-5, TE frozen, **CFG 1 samples**, fixed phrase | Messy by 130 ep; a stray phrase was left in the sample prompt | "CFG 1 overfit is the real indicator" |
| 11 | Shorter phrase, 120 ep | "Blasted" at CFG 1 by 60 ep | 2e-5 too high on 2512 |
| 12 | const 2e-5, 50 ep, `cfg_scale = 1`, no negative, 1% warmup, every 5 ep, step-0 samples | Messy at CFG 1 by 10 ep; style learned but "only usable with cfg > 1" | Need a much lower LR |
| 13 | cosine 1e-6, 10 ep, dropout **0** | No movement | Below threshold |
| 14 | const 3e-6 or 3e-5 (label conflict), 20 ep | Overbaked at 20 ep; good at 2 | — |
| 15 | const 2e-6 or 3e-6 (sources disagree), 9k steps | Prior damage by 1,500 steps | Probably 3e-6 |
| 16 | const 3e-6, + 200 reg images (~54/46) | Stopped at 4,500; ckpt 1,000 the last with a recognisable subject at CFG 1 | Reg helped only a little |
| 17 | **const 2e-6**, 9k steps, no reg, **terse captions**, CFG 1-3 samples every 500 | 3.5k: CFG 1 slight hand/foot errors, CFG 3 "stellar"; 4.5k: CFG 1 styled and intact; 9k: CFG 1 "very altered" but keeps the subject, CFG 3 "very good" | **Working recipe.** An earlier 2e-6 run had been misread as no movement (it was cosine, and the wrong checkpoints were looked at) |
| 18 | const **2.5e-6**, 9k, ckpt every 250, plan a cosine polish | 11 h 47 m [measured]; quality not recorded | Open: is the edge between 2.5e-6 and 3e-6? |

Sources: [log findings](../../../runs/2026-12-07-small-dataset-training-sources/findings/qwen-image-finetune-log.md),
[chat findings](../../../runs/2026-12-07-small-dataset-training-sources/findings/chat-transcript.md) §B.

## Decisions and next steps (operator's to-do)

- Stay at 1024 until a stable run is locked in; 1344 later as a polish.
- A two-stage curriculum to make the slug work without the phrase; brief text-encoder training
  (200-600 steps); check the slug's token neighbours.
- Try a better optimizer than Adafactor.

## Informed

[qwen-image](../../models/qwen-image.md), [learning-rate-and-schedules](../../practices/learning-rate-and-schedules.md),
[evaluating-runs](../../practices/evaluating-runs.md), [trigger-words-and-phrases](../../practices/trigger-words-and-phrases.md),
[captioning](../../practices/captioning.md), [caption-dropout](../../practices/caption-dropout.md),
[memory-and-speed](../../practices/memory-and-speed.md), [dataset-size-and-regularization](../../practices/dataset-size-and-regularization.md).

## History

- 2026-12-07: created from the operator's run log and chatbot conversation.
