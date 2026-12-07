---
question: How does dataset size change training behaviour, and when do regularization images help a style finetune?
run: 2026-12-07-small-dataset-training-sources
date: 2026-12-07
retrieved: 2026-12-07
intensity: standard
shape: kb
confidence: contested
supersedes: []
volatile: false
audience: agents
---
# Dataset size and regularization

**TL;DR:** at **~225 images**, regularization images are a second-line fix, not a default.
At 1:1 with the style set they slowed prior damage only a little at an LR that was too high
[observed], and the good run used none. At **single-digit sizes** (7 images), expect motif
memorisation rather than a portable style, a very short stable window, and heavy dependence on
the trigger phrase [observed + advice]. Fix LR, step budget and captions first.

## Dataset size

- Compare by **steps**, not epochs (7 images x 400 epochs = 2,800 steps). [observed]
- Tiny sets: a few compositions dominate the gradient. The model learns texture statistics and
  goes "feral" at CFG 1 while other prompts barely change. [observed: 7-image runs] More images, or
  style-preserving augmentation (mild crops and scales, no colour jitter if palette matters),
  give variation. [advice]
- Larger sets (~250): a bare slug *can* bind, but a phrase still helps prompts far from the
  captions. [advice]

## Regularization images

- **Make them**: from the *base* model, neutral prompts covering the subject space you care about,
  each image captioned with its prompt, **no trigger and no style words**, generated at a clean CFG
  (3-5, not 1), with a fixed seed per prompt so the set can be reproduced. [advice; operator followed it]
- **How many**: ~15-30x the image count for a single-digit set (100-200 for 7 images). For a
  ~225 set, 100-300 images with reg at 10-30% of steps. [advice]
- **Mixing**: `style_fraction = N_s*R_s / (N_s*R_s + N_r*R_r)`. 225 style + 200 reg at 1:1 = 53% style
  steps; 2:1 = 69%; 4:1 = 82%. The steps needed for the same style strength grow by about 1/fraction. [advice; arithmetic]
- **Trainer support**: musubi-tuner's Qwen-Image dataset schema has no reg flag (`is_reg` is
  rejected). Reg is simply a second dataset. [observed]
- **Result on record**: 225 style + 200 reg (1:1), Qwen-Image full finetune at 3e-6: "improved things a
  bit", but serious CFG 1 stress by 4,000 steps, and the last checkpoint with a recognisable subject was
  1,000. [observed] The fix that worked was a lower LR (2e-6) without reg.
- LoRAs: the base model is left alone when the LoRA is off, so reg is less needed. [inference]

## History

- 2026-12-07: created ([run](../../runs/2026-12-07-small-dataset-training-sources/01-synthesis.md), E6, A7).
