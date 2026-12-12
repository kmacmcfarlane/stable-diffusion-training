---
question: How should learning rate, warmup, schedule and step budget be chosen and searched for a style finetune or LoRA?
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
# Learning rate and schedules

**TL;DR:** the usable LR band is **narrow and has a sharp edge**. On a Qwen-Image full finetune,
2e-6 learned the style over 9k steps, while 3e-6 (1.5x higher) damaged the prior by ~1,500 steps
[observed]. Search with a **constant** LR, short warmup (1-2%), a step budget in **steps**
(not epochs), and checkpoints every 250-500 steps. Then pick a checkpoint by the CFG 1 rule in
[evaluating-runs](evaluating-runs.md). LR values are specific to the model and method: full-finetune
numbers do not carry over to LoRAs.

## Rules

1. **Budget in steps.** Repeats, regularization sets and dataset size all change steps per epoch.
   Set `max_train_steps` and checkpoint and sample by steps. [advice; adopted] With 7 images,
   "400 epochs" was only 2,800 steps, so epoch-matched comparisons with a 225-image run were
   misleading. [observed]
2. **Discover with a constant LR.** A run that was accidentally cosine made 2e-6 look like it was
   not moving, because the LR spent most of the run below its peak. [observed] Use cosine only for
   a later polish from a chosen checkpoint (floor ~10%, lower LR). [advice, untested]
3. **Warmup 1-2% of total steps.** 500 warmup steps in a 2,800-step run was 18% of training. [advice;
   1% adopted]
4. **Expect a threshold, not a slope.** "Virtually no movement at 1e-6, but just 3x at 3e-6 can
   start to move the prior." [observed] Sweep LR in steps of about 1.5x near the edge, not 10x.
5. **When a run goes over the cliff:** either stop earlier (pick an earlier checkpoint) or lower
   the LR by 30-50%. Don't drop it 10x, which lands in the dead zone. [advice; consistent with observations]
6. **Labels must match the config** (scheduler, LR, optimizer, text-encoder LR). Two misnamed runs
   led to wrong conclusions. [observed]

## Numbers on record

| Model / method | Dataset | Worked | Broke | Source |
|---|---|---|---|---|
| Qwen-Image 2512, full finetune, Adafactor, batch 1, 1024 | 225 images | 2e-6 constant, ~9k steps | 3e-6 (damage ~1-1.5k steps); ≥1e-5 (messy at CFG 1 at once); 1e-4 (broken) | [series](../experiments/2026/2026-12-07-qwen-image-full-finetune-series.md) |
| Qwen-Image, full finetune | 7 images | 1e-5 for ~1,400 steps; 2e-5 constant up to ~2,800 steps | 2e-5 past ~3,500 steps | [small-set series](../experiments/2026/2026-12-07-qwen-image-small-set-full-finetune-series.md) |

Both sets were trained to similar step counts at very different LRs, but the two rows also
differ in base version, resolution and captions, so the gap is not a clean LR-vs-dataset-size
effect.

## For LoRAs (no evidence yet)

LoRA LRs are normally around 1e-4 (rank 16-32, AdamW8bit). Carry over the method, not the
numbers: constant LR, dense checkpoints, a step-0 baseline, and a sweep in 1.5-2x steps around
the first guess.

**Ideogram 4 outside record (2026-12-08)** [E3 configs / E4 READMEs; no outcomes published]:

- Published style settings sit at 1.5e-5 to 2e-4, mostly 1e-4, with alpha = rank and no cosine
  decay.
- Nothing public goes above 2e-4.
- *Exposure index* (LR x passes per image, a G-level heuristic):
  - published recipes: ≈ 1.0e-3 (film-look, 1.5e-5 x 69 passes) and ≈ 3.8e-3 (1e-4 x 38);
  - our runs: r01 at step 4000 ≈ 1.8e-3, r07 at step 3000 ≈ 5.3e-3.

  By this index our weak runs were not under-dosed, so a further LR or step increase is the
  least supported next lever. Details are in the
  [run](../../runs/2026-12-08-ideogram4-lora-community-findings/01-synthesis.md#cross-lane-work).

**Ideogram 4 LoRA thresholds (ours, E2).** Rank 32/alpha 32, AdamW8bit, batch 1, 1024 px,
225 images, constant LR:

| LR | Result |
|---|---|
| 1e-4 | near base to 10,000 steps, mild painterly drift |
| 2e-4 | strong transfer at step 1000 only (full captions) |
| 4e-4 | dark collapse at step 2000, strong but distorted at 3000 |

Cosine decay settled plain. Why, and how to read it: [peak-then-fade](peak-then-fade.md).

**LoRA LR, warmup and decay (2026-12-12)** [G unless tagged]:

- LoRA improves with LR until it diverges, and its best LR sits about 10x the full-fine-tune LR
  (Biderman et al., Llama-2-7B). The usable LoRA LR is therefore the highest stable one, and
  the edge is sharp.
- Adam's second-moment timescale is about 1/(1-beta2) = 1000 steps at beta2 0.999; Ma & Yarats
  suggest a warmup of 2/(1-beta2), about 2000 steps.
- In musubi, warmup with `--lr_scheduler constant` raises an error at startup. Use
  `constant_with_warmup` [code].
- LR decay acts like averaging the constant-LR trajectory (the SWA premise). It settles at the
  trajectory's mean, which for a weak transfer effect can be plain [G + E2].
- Rank raised at alpha = rank also raises the effective step [code + G]; see
  [peak-then-fade](peak-then-fade.md#rules-for-reading-sweeps-and-designing-the-next-run).

## History

- 2026-12-07: created from the operator's Qwen-Image runs and chatbot conversation
  ([run](../../runs/2026-12-07-small-dataset-training-sources/01-synthesis.md)).
- 2026-12-08: Ideogram 4 outside LR record and exposure index
  ([run](../../runs/2026-12-08-ideogram4-lora-community-findings/01-synthesis.md)).
- 2026-12-12: Ideogram 4 LoRA thresholds (E2); LoRA LR edge, Adam warmup timescale, musubi
  warmup scheduler, decay as averaging
  ([run](../../runs/2026-12-12-style-lora-peak-then-fade/01-synthesis.md)).
