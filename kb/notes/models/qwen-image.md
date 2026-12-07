---
question: What are Qwen-Image's training facts, working and breaking settings, memory and speed, and pitfalls with musubi-tuner?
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
# Qwen-Image (musubi-tuner)

**TL;DR:** for a **full finetune** of Qwen-Image (2512 base) on a 225-image style set
(Adafactor, batch 1, 1024 px, text encoder frozen), **constant 2e-6 for about 9,000 steps** worked.
3e-6 damaged the prior within ~1,000-1,500 steps, 1e-5 and above went messy at CFG 1 almost at
once, and 1e-4 broke the model. Judge checkpoints by **CFG 1** samples. Use a fixed descriptive
trigger phrase. No LoRA runs on record.

## Facts

- Text encoder: Qwen2.5-VL 7B. VAE: the Qwen-Image VAE. Base used for later runs: the
  "2512" release. Trainer: musubi-tuner `qwen_image_train.py` (full finetune). Launched with
  `accelerate launch --mixed_precision bf16 ... --config_file=<config>`. Put the tracking API key
  in the environment, never on the command line.
- Sample prompt TOML: CFG key is **`cfg_scale`** (`guidance_scale` and `scale` did not work);
  it can be set per `[[prompt.subset]]`. `sample_at_first = true` gives step-0 samples. Prompts are
  read once at start. ([log](../../runs/2026-12-07-small-dataset-training-sources/findings/qwen-image-finetune-log.md), [chat](../../runs/2026-12-07-small-dataset-training-sources/findings/chat-transcript.md) §C)
- Dataset TOML: flat `[[datasets]]` list; **no `is_reg` key** ("extra keys not allowed"). Regularization
  = a second dataset with neutral captions, balanced with `num_repeats`; each dataset needs its own
  `cache_directory`.
- Timestep sampling used throughout: `qinglong_qwen`. `qwen_shift` is the alternative (untested here).
  The official ComfyUI workflow uses euler + simple, CFG 1, with an AuraFlow-style shift of ~3.1 (chatbot
  claim, unverified). The base model gives good images at CFG 1.

## Settings that worked or broke (full finetune, 225 images, batch 1)

| LR / schedule | Result | Tag |
|---|---|---|
| 1e-4 constant | Broken by epoch 4 | observed |
| 2e-5 to 6e-5 (constant or cosine) | Messy at CFG 1 within ~10 epochs, or over-baked by 120 epochs | observed |
| 1e-5 to 1.4e-5 (constant or cosine, original base) | Under-trained at 32-400 epochs on the original base; "unstable at CFG 1 pretty much immediately" on 2512 | observed |
| **3e-6 constant** (± 200 reg images) | Prior damage by ~1,000-1,500 steps; CFG 3 still "awesome" | observed |
| **2e-6 constant, 9k steps, terse captions, dropout 0** | Style builds steadily; CFG 1 wonky hands at 3.5k, but at 9k it is "very altered" while keeping the subject; CFG 3 "very good" | observed |
| 1e-6 cosine | No movement in 10 epochs | observed |

Details: [series note](../experiments/2026/2026-12-07-qwen-image-full-finetune-series.md).

## Memory and speed (measured)

| GPU | Config | Speed | Memory |
|---|---|---|---|
| 24 GB consumer | 1024, full bf16, Adafactor, fused backward, 30-32 blocks swapped | ~10.6 s/it | VRAM maxed; 22 GB system RAM |
| 96 GB workstation (RTX PRO 6000 class) | 1024, full bf16, Adafactor, gradient checkpointing | 2.65 s/it (90k steps in 66 h) | fits without block swap |
| 96 GB workstation | 1024, 2.5e-6, 9k steps, sampling every 250 steps | 11 h 47 m total (~4.7 s/step incl. sampling) | — |

An operator config comment says FP8 base + scaled cuts VRAM to ~30 GB (not measured in these
runs). Full-model checkpoints are large: saving every 8 epochs filled a disk.

## Pitfalls

- Misnamed runs (scheduler or optimizer in the name not matching the config) and mixed-up
  checkpoints made a good LR look dead. See [evaluating-runs](../practices/evaluating-runs.md).
- The made-up slug alone does not carry style with the text encoder frozen. Use a phrase:
  [trigger-words-and-phrases](../practices/trigger-words-and-phrases.md).
- High caption dropout (0.35) coincided with fast CFG 1 damage: [caption-dropout](../practices/caption-dropout.md).

## History

- 2026-12-07: created from the operator's run log and chatbot conversation
  ([run](../../runs/2026-12-07-small-dataset-training-sources/01-synthesis.md)).
