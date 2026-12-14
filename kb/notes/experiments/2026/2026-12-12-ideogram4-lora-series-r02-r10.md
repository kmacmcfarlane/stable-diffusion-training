---
question: Which LR, schedule, caption recipe and checkpoint give a usable Ideogram 4 style LoRA, and how should its effect be judged?
run: none (source: this repo's Ideogram 4 spike, 2026-12; notes in the untracked sidecar)
date: 2026-12-12
retrieved: 2026-12-12
intensity: standard
shape: kb
confidence: uncertain (agent-judged, E2, until the operator verifies)
supersedes: []
volatile: true
audience: agents
---
# Ideogram 4 style LoRA series r02-r10, and prompting in the dataset's voice (2026-12-07 to 12-12)

**TL;DR:** follows [r01](2026-12-07-ideogram4-lora-r01.md). Same set, rank 32, AdamW8bit, batch 1.
- **Judge in the real inference path with prompts in the dataset's voice.** Neutral prompts made
  most checkpoints look near base and led to a wrong "style fades" reading. With the dataset's
  lighting, background and palette wording, the learned style shows clearly, even at 10k steps
  (E2; [peak-then-fade](../../practices/peak-then-fade.md)).
- **Best usable so far:** LR 2e-4 constant, step 1000, LoRA strength 0.75-1.0. A reseed of the
  same recipe was stylised at every step but less dense, so part of that checkpoint's strength
  is seed luck (E2).
- **The trigger phrase is not needed at inference** once the prompt carries the dataset's voice (E2).
- The operator preferred the LR 1e-4 recipe at step 500 and the reseed at step 600. A dense-save
  rerun (r10) is testing that region.

## Setup common to the series

- Model, trainer, data, captions: as [r01](2026-12-07-ideogram4-lora-r01.md). Recipes:
  - *phrase*: the full v3.2 JSON with the split trigger phrase;
  - *terse*: high-level description and background cut to their first sentence, lighting to its
    first clause.
- Trainer-side grids (musubi) were made every 250-1000 steps. They were later **replaced as
  evidence** by ComfyUI renders at the operator's settings:
  - asymmetric CFG 7, dropping to 3 for the last 30%;
  - euler, 20 steps, 1456x1456, two fixed seeds.
- The ComfyUI path was first matched to the reference implementation: text-encoder last tap and
  latent decode ([model note](../../models/ideogram-4.md#inference-reference-vs-comfyui-vs-musubi)).

## Runs

| Run | LR / schedule | Steps | Recipe | Result (E2) |
|---|---|---|---|---|
| r02 | 2e-4 constant | 4000 | phrase | strongest at 1000 (musubi: overcooked at CFG 1); neutral prompts near base by 2000+. Voice prompts: 1000 dense and intact, 4000 glossy and overfits above strength 1.0 |
| r03 | 1e-4 constant | 4000 | terse | style binds to the phrase only; peak <=500 by musubi grids |
| r04 | 1e-4 cosine to 10%, warmup 75 | 1500 | terse | stable but weak |
| r05 | 2e-4 cosine to 10%, warmup 75 | 1500 | terse | peak at 250; higher LR only moves the peak earlier |
| r06 | 1.5e-4 cosine, warmup 50 | 600 | terse | stops at the cumulative-LR peak (~0.05); weak |
| r07 | 4e-4 constant + warmup | 3000 | terse | excursions: dark at 2000, strong but distorted at 3000 (the break edge) |
| r08 | 1e-4 constant | 10000 | terse | near base on neutral prompts; clearly stylised with voice prompts |
| r09 | 2e-4 constant, seed 7 | 1500 | phrase | r02 reseeded: stylised 600-1400, flavour changes per step, none as dense as r02@1000 |
| r10 | 1e-4 constant, seed 42 | 1000 | phrase | r01's exact recipe with saves every 50, for the region the operator preferred. **Did not reproduce r01:** cosine of the LoRA deltas (B·A) per module was ~0.14 at steps 250/500/750, so it is effectively a new seed. Samples pending |

- The weight-change norm of the LoRA grows monotonically through every run. Nothing "heals"; what
  changed was the prompts.
- Peaks under musubi grids tracked cumulative LR (about 1e-4 x 500 = 2e-4 x 250), but those grids
  were not the reference path. Treat this as a hypothesis.

## Experiment B: prompt wording, strength, CFG (ComfyUI, operator settings)

Prompts: three subjects outside the dataset (portrait, street, animal), each in three forms, plus
one long showcase caption (~700 tokens):
- *neutral*: plain photo-like lighting and backdrop;
- *voice*: the dataset's wording for lighting, background and palette, with the trigger phrase;
- *voice without phrase*.

- Voice wording moves the **base** model a lot too, so a LoRA is judged against base on the same
  prompt and seed.
- Strength: 0.75-1.0 is the usable band. At 1.25 subjects dissolve; at 1.5 they erode and faces
  distort.
- Voice without phrase ≈ voice with phrase.
- CFG 5 vs 7 (both with the tail at 3): no material difference.
- r02@750 is moderate; @1250 shows fine dot-mosaic sacred geometry; r08@10000 shows teal sacred
  geometry. The earlier 14-prompt neutral set hid all of this.

## Region search (r01, r09, r10 at steps 250-900, ComfyUI, voice prompts) — E2, sampler-judged

- Every checkpoint is moderately stylised with subjects intact. None matches r02@1000's density.
- **The ornament peaks near step 400 on three seeds and two LRs**: r09 (2e-4) at 400, r10 (1e-4)
  at 400-450, r01 (1e-4, saves every 250) near 500. It calms to clean halos and rays by 550-800.
- That **contradicts "the peak tracks cumulative LR"**: that idea puts the 1e-4 peak at twice the
  step of the 2e-4 one. A peak at a fixed step, independent of LR, fits the no-warmup Adam
  transient ([peak-then-fade](../../practices/peak-then-fade.md) mechanism 5). Untested: the test
  is the same recipe with warmup.
- Strength 0.75 vs 1.0 barely changes these checkpoints (unlike r02@1000), so the LoRA's own
  effect here is small. Compare against base on the same prompt before choosing one.

## Verified by the operator (E1, 2026-12-13)

- **Usable:** r02@1000 at strength 0.75 ("definitely usable, quite strong"), and r09@400 at
  0.5-1.25 ("good too"). r02@1000 at 1.0 is a bit too far; r10 (1e-4) is clean but weaker.
- A strength sweep (0 to 1.5 in one study) was what showed both: a light checkpoint can be pushed
  to 1.25, and a strong one pulled back to 0.5-0.75.

## The dataset's voice (rule adopted for evaluation and use)

Write the subject freely; write the *style fields* the way the training captions do:
- **Lighting:** a radiant light source inside the scene, luminous rims, inner glow, a deep violet
  or near-black surround.
- **Background:** dense ornament, concentric bands, rays or sacred geometry, with colours and positions.
- **Palette:** saturated jewel tones on dark.
- **Avoid:** daylight, overcast, plain or studio backdrops, soft natural shadow. These pull the
  model back to its own photographic prior.
- **Trigger phrase:** optional.

## Informed

[evaluating-runs](../../practices/evaluating-runs.md) (prompt in the dataset's voice),
[trigger-words-and-phrases](../../practices/trigger-words-and-phrases.md) (phrase optional at inference),
[peak-then-fade](../../practices/peak-then-fade.md), [ideogram-4](../../models/ideogram-4.md).

## History

- 2026-12-12: created from runs r02-r09 and experiment B; r10 launched.
- 2026-12-12: r10 finished; same-seed rerun not reproducible (E2, measured on the weights).
- 2026-12-12: region search; the peak near step 400 repeats across seeds and LRs.
- 2026-12-13: operator verified two usable checkpoints (E1).
