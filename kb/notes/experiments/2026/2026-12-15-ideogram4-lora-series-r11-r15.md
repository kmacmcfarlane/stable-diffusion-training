---
question: Does sampling at the LR minima of a cosine-with-restarts schedule give repeatable style-LoRA checkpoints on Ideogram 4, and how do peak LR, LR floor, steps and training resolution move the result?
run: none (source: this repo's Ideogram 4 spike, 2026-12-13 to 2026-12-15; private run notes)
date: 2026-12-15
retrieved: 2026-12-15
intensity: standard
shape: kb
confidence: well-supported (operator-verified verdicts on r11-r15); uncertain (mechanisms)
supersedes: []
volatile: true
audience: agents
---
# Ideogram 4 style LoRA series r11-r15: cosine minima, LR floor, 1456 training (2026-12-13 to 12-15)

**TL;DR:** follows [r02-r10](2026-12-12-ideogram4-lora-series-r02-r10.md). Same set, rank 32, AdamW 8-bit, batch 1.
- **Cosine with restarts, sampled at the LR minima, gives repeatable checkpoints** (two seeds agreed minimum by minimum) [E1 + E2].
- **Keeper: peak 1.2e-4, 4 cycles of 400 steps, LR floor 1% of peak, 1456 buckets, step 1650** (the final minimum), usable at strength 0.75-1.0 on real prompts [E1].
- **Training at the render size (1456) gave higher quality** than 1024 [E1].
- **Cumulative LR (LR × steps) is a weak dial**: step count sets the early look; lower peak LR bought cleanliness; more passes at the same total overcooked [E1 + E2].

## Setup common to the series

- Model, trainer, data, captions: as r02-r10 (phrase recipe, full JSON captions, trigger phrase in the style fields).
- Schedule: transformers' hard-restart cosine (r11-r13; decays to 0), then a custom
  `lr_schedules.CosineRestartsWarmupMinLR` (r14-r15; same shape, floor at 1% of peak; `scripts/lr_schedules.py`,
  unit-tested, matches the transformers schedule at floor 0).
- Warm-up 50 steps; cycles sized so every minimum falls on the 50-step save grid (warm-up + N × cycle).
- Judged in ComfyUI at the production CFG (7, then 3 from 70%) and at CFG 1, strengths 0.75 / 1.0 / 1.25, on a fixed
  study library (showcase + transfer prompts, and the operator's own prompt sets at their final settings).

## Runs

| Run | Peak LR / floor | Cycles × length | Steps (passes) | Res | Seed | Result |
|---|---|---|---|---|---|---|
| r11 | 2e-4 / 0 | 4 × 400 | 1650 (7.3) | 1024 | 7 | minima strengthen 450 < 850 < 1250 ≈ 1650; operator: 850 best, 1250 overbaked at 1.0 (ok at 0.75), 1650 unusable [E1] |
| r12 | 2e-4 / 0 | 4 × 400 | 1650 (7.3) | 1024 | 42 | same curve as r11 minimum by minimum, different flavour [E1/E2] |
| r13 | 2e-4 / 0 | 3 × 400 | 1250 (5.6) | 1456 | 7 | like r11/r12 in step terms (850 best), higher quality; 450 undertrained [E1] |
| **r14** | **1.2e-4 / 1%** | **4 × 400** | **1650 (7.3)** | **1456** | 7 | **1650 keeper**, good at 0.75 and 1.0 on real prompts; CFG-1 subject "not too disturbed" [E1] |
| r15 | 1e-4 / 1% | 4 × 500 | 2050 (9.1) | 1456 | 7 | total LR matched to r14@1650; "feels overbaked" from 550-1550 [E1] |

## Findings

- **Minima make checkpoints comparable.** Reseeds (r11/r12) agreed in strength at every minimum; flavour differed.
  The plateau/overshoot came at the same minima on both seeds [E1/E2].
- **Step count, not summed LR, sets the early look.** At step 450-550 every run looked similar (r13@450, r14@450,
  r15@550) despite total LR from 0.027 to 0.045 [E2].
- **Lower peak LR = cleaner, up to a point.** r14 (1.2e-4) was cleaner than r13 (2e-4) at matched minima. r15 (1e-4)
  with more passes at the same total overcooked: passes over the data matter [E1].
- **Training resolution:** 1456 (render size) beat 1024 in quality; most training images were smaller than 1456 and
  were upscaled, without visible softness [E1/E2].
- **Text and faces:** title lettering survives to ~0.75 on most checkpoints, to 1.0 on the lighter ones. Portrait
  likeness drifts (smoother, often a different ethnicity) at later or stronger checkpoints; least drift in r15 at
  mid steps [E2].
- **Post-hoc EMA at an LR minimum is a no-op** (0.21% weight change on r14@1650): the annealed tail already averages
  ([research run](../../../runs/2026-12-15-ema-timestep-bias/01-synthesis.md)) [E2].
- **Same-seed reruns don't reproduce** in musubi (text caches identical; randomness is in training) [E2].
- **First sigma 1.004 vs 0.99988**: no refusal cards in either arm; no material style difference [E2].

## Method lessons

- Sample the minima first (canary per minimum during training: production CFG + CFG 1), then the full grid.
- Keep CFG 1 in the first review of every run: production CFG hid damage the operator could see at CFG 1.
- Plans pass a gate (checklist + a reviewer sub-agent + operator); runs launch only on the operator's token.

## Informed

[evaluating-runs](../../practices/evaluating-runs.md), [learning-rate-and-schedules](../../practices/learning-rate-and-schedules.md),
[peak-then-fade](../../practices/peak-then-fade.md), [ideogram-4](../../models/ideogram-4.md).

## History

- 2026-12-15: created from r11-r15 (operator verdicts E1; agent/sampler reads E2). r15's 2050 and real-prompt reviews pending.
