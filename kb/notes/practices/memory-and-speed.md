---
question: What fits in GPU memory, and at what speed, for image-model training, and which knobs trade memory for speed?
run: 2026-12-07-small-dataset-training-sources
date: 2026-12-07
retrieved: 2026-12-07
intensity: standard
shape: kb
confidence: well-supported
supersedes: []
volatile: true
audience: agents
---
# Memory and speed

**TL;DR:** a 20B-class DiT **full finetune** in bf16 at 1024 px *can* run on a 24 GB card, but
only with heavy block swapping, a fused backward pass and lots of system RAM, at ~10.6 s/step.
On a 96 GB workstation card the same kind of run took 2.65 s/step with no swapping [measured].
Checkpoint disk use matters as much as VRAM for full finetunes. A rank-32 **LoRA** on a ~9B
FP8 DiT (Ideogram 4) needs only ~22-26 GB at 1024 with gradient checkpointing, but ~94 GB without
it [measured]. Per-model tables live in the model notes (e.g. [qwen-image](../models/qwen-image.md),
[ideogram-4](../models/ideogram-4.md)).

## Knobs (general)

| Knob | Saves | Costs | Evidence |
|---|---|---|---|
| Block swapping (`blocks_to_swap`) | VRAM (moves blocks to CPU) | Speed, system RAM (22 GB in one run) | 30 then 32 blocks to avoid OOM on 24 GB [observed] |
| Fused backward pass (Adafactor) | VRAM (no stored full gradient) | Needs `max_grad_norm 0` (no clipping) | Used on 24 GB [observed] |
| Gradient checkpointing | VRAM (Ideogram 4 LoRA at 1024: 93.7 → 26.3 GB) | ~30% speed at 1024 (1.60 → 2.10 s/it); quality-neutral | Measured on Ideogram 4 [measured]; used in every Qwen-Image run [observed] |
| `full_bf16` | VRAM (bf16 weights and optimizer state) | Precision | Used throughout [observed] |
| FP8 base (+ scaled) | VRAM (~30 GB for Qwen-Image per an operator config note) | Quality risk; not used for the full finetune | [observed, note only] |
| Higher resolution (1328/1344) | — | Much slower; more overfit pressure on small sets | [advice] |

## Measured examples

| GPU (generic) | Model / method | Resolution | Speed | Memory notes |
|---|---|---|---|---|
| 24 GB consumer | Qwen-Image full finetune, Adafactor, 30 blocks swapped | 1024 | ~10.6 s/step | VRAM maxed; 22 GB system RAM |
| 96 GB workstation (RTX PRO 6000 class) | Qwen-Image full finetune, Adafactor | 1024 | 2.65 s/step | No swap needed |
| 96 GB workstation | Qwen-Image full finetune, 9k steps, sampling every 250 | 1024 | 11 h 47 m total | — |
| 96 GB workstation | Ideogram 4 LoRA r32, AdamW8bit, no checkpointing | 1024 | 1.60 s/step | 93.7 GB (fits, barely) |
| 96 GB workstation | Ideogram 4 LoRA r32, AdamW8bit, checkpointing | 1024 / 1536 / 2048 | 1.73-2.10 / 4.75 / 9.52 s/step | ~22-26 / 34.4 / 47.7 GB |
| 96 GB workstation | Ideogram 4 inference, both DiTs + text encoder on GPU, 20 steps | 1024 | ~14.5 s/image | 31-40 GB depending on size |

## Disk

- Full-finetune checkpoints are whole-model sized. Saving every 8 epochs over 128 epochs filled
  a disk [observed]. Use `save_last_n_*`, save training state only at the end, and put outputs
  on bulk storage.
- Text-encoder caches can cost more disk than checkpoints for structured-caption models:
  Ideogram 4's BF16 text cache is ~100 MB per image at ~940 tokens [measured]. Shorter captions
  shrink it proportionally.
- Keep LoRA checkpoints in the folder your inference tools scan, separate from caches and logs.
  [convention]

## History

- 2026-12-07: created ([run](../../runs/2026-12-07-small-dataset-training-sources/01-synthesis.md), E8).
- 2026-12-07: added Ideogram 4 LoRA training and inference measurements and the checkpoint-folder
  convention (this repo's Ideogram 4 spike).
