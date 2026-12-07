---
question: What did the operator's Qwen-Image full-finetune runs on a 225-image style dataset show, run by run?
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
# Findings — operator's Qwen-Image full-finetune run log (S1)

TL;DR: on a 225-image painted visionary-art style set, a Qwen-Image **full finetune** with
Adafactor got the style with a **constant 2e-6** over about 9,000 steps (batch 1). By then
CFG 1 was "very altered" but still followed the prompt, and CFG 3 was "very good". 1e-4 broke
the model within 4 epochs. Anything from 1e-5 to 6e-5 over-baked or needed CFG > 1. 3e-6 damaged
the prior early, even with regularization images. 1e-6 did not move. CFG 1 samples were the
operator's chosen overfit indicator. The trigger was a fixed phrase in every caption.

Tags: **[observed]** the operator saw it; **[measured]** a number from a run; **[advice]**
the chatbot's suggestion (rare in this source; S1 is mostly observation). Runs are in log order.
The log has no dates, and all runs predate 2026-12. Epoch counts are on 225 images at batch 1
(1 epoch = 225 steps).

## Fixed across the series

- Trainer: musubi-tuner `qwen_image_train.py`, launched with `accelerate`, mixed precision
  bf16, `full_bf16`, gradient checkpointing. Timestep sampling `qinglong_qwen` throughout. [observed]
- Caption prefix: trigger `psai4rt` (early run names say "keyword-psai4rt"). [observed]
- Optimizer: Adafactor in every run whose optimizer is stated. One run is named "adamw" but the
  note says it was really Adafactor ("MISNAMED"). [observed]

## Phase 1 — 24 GB consumer card, original Qwen-Image base

| # | Settings | Result |
|---|---|---|
| 1 | 1024 px, constant 1e-5, 16 epochs, 30 blocks swapped, Adafactor, `full_bf16`, fused backward pass + `max_grad_norm 0`, caption dropout 0.35 | "Barely fits in 24 GB", VRAM maxed, 22 GB system RAM held by the process [measured]; ~10.6 s/it, estimated 10.5 h [measured] |
| 2 | Same, constant **1e-4**, 72 warmup steps | "Broken even at 4 epochs" [observed]. Todo written: warmup at 1-2% of steps (36-72 for 3,600 steps) |
| 3 | Constant 1e-5 ("last known working"), 32 epochs, 100 warmup, 32 blocks swapped "to prevent OOM", in-run samples on | "Better, but not fully baked yet" [observed] |
| 4 | **1328 px**, 1e-5, 128 epochs, save every 8 epochs | Ran out of disk space. Epoch 104 "was good" but "undertrained still" [observed] |

## Phase 2 — 96 GB workstation card

| # | Settings | Result |
|---|---|---|
| 5 | 1024, Adafactor, cosine to 10% floor, peak 3e-5, batch 1, `max_grad_norm 1.0`, 500 warmup, 120 epochs, sample/ckpt every 20 epochs | "Not really seeing a huge change in the style"; "could probably try a higher learning rate" [observed] |
| 6 | 1344 px, cosine peak **6e-5**, 120 epochs | "A bit over-baked at 120 epochs"; "some anatomy problems" [observed] (resolution and LR changed together) |
| 7 | 1024, Adafactor, cosine with 4 restarts, 3% floor, peak 1e-5, **text-encoder LR 1e-6**, 400 epochs, ckpt every 50 epochs | Runtime **66 h 7 m, 2.65 s/it** [measured]; "undertrained" [observed] |
| 8 | One long cosine, 2% floor, peak 2e-5, text-encoder LR 2e-6, 400 epochs, ckpt every 10, keep last 20 | "Slightly overbaked?" [observed] |
| 9 | Same with peak 1.4e-5 ("interpolated") | No result recorded |

## Phase 3 — Qwen-Image 2512 base, text encoder frozen, CFG 1 sampling

| # | Settings | Result |
|---|---|---|
| 10 | **2512 base**, constant 2e-5, 400 epochs, text encoder not trained, **samples at CFG 1**, fixed trigger phrase (below) in every caption and sample prompt | A stray style phrase was left in the sample prompt, and samples could not be changed mid-run. "Getting messy" by 130 epochs, with or without the phrase [observed] |
| 11 | Same, shorter phrase, 120 epochs | Still "blasted" at CFG 1 at the lowest checkpoint (60 epochs) [observed] |
| 12 | Constant 2e-5, 50 epochs; sample one prompt with the full phrase, a short phrase and a misspelt slug; **`cfg_scale = 1`** (an earlier key did not take effect); negative prompt removed; warmup 1% (of 11,200 steps); sample/ckpt every 5 epochs; `sample_at_first` (step-0 samples); save state only at the end | "Messy" at CFG 1 by epoch 10. At epoch 50 "it has learned the style, but only usable with cfg > 1" [observed] |
| 13 | Cosine 1e-6, 1% floor, 10 epochs, caption dropout **0** | "No movement after 10 epochs" [observed]. The note calls 1e-6 the "original recommend" |
| 14 | Constant, named 3e-6 (params line says 3e-5; one of them is a typo), 20 epochs | "Overbaked" at 20 epochs; at 2 epochs "looks dope" [observed] |
| 15 | Named constant 2e-6, 9,000 steps ("actually constant this time") | "Starting to damage the prior by 1,500 steps" [observed]. In S2 the operator puts this early damage at **3e-6**, so the LR in this row is uncertain |
| 16 | Constant 3e-6, 9,000 steps, **+200 regularization images** (~54% train, ~46% reg) | Stopped at 4,500 with "plenty of signs of damage". Checkpoint **1,000** was the last that still drew the subject of a figure prompt at CFG 1 [observed] |
| — | Operator's note: "2e-6 is actually quite good" (an earlier 2e-6 run had been misjudged; see S2) | — |
| 17 | 2e-6 (run name says "min-2-percent"), no reg, **terser captions**, new simpler sample prompts at **CFG 1-3**, step-based: 9k steps, samples every 500 | At 3,500 steps CFG 1 "starts to get a little wonky" (fingers and toes) while CFG 3 "looks pretty stellar". At 4,500, CFG 1 shows the style without wrecking the image. At 9,000, the CFG 1 prior is "very altered" but keeps subject and prompt adherence, and CFG 3 is "very good output" [observed] |
| 18 | Constant **2.5e-6**, 9k steps, no reg ("not seeing prior collapse at 2e-6"), ckpt/sample every 250 steps, plan to polish the best checkpoint with a cosine pass | Runtime **11 h 47 m** for 9,000 steps (~4.7 s per step including sampling; derived) [measured]. Quality result not recorded |

Trigger phrase used from run 10 on, the same in every caption and sample prompt, in the same order
[observed]: `psai4rt. psychedelic visionary art, fractal geometry, ornate maximal detail, surreal atmosphere.`
The operator's reason: "to force the style into the conditional pathway across all styles".

## Operator's stated conclusions and to-dos (end of log)

- "CFG = 1 should show the breaking point more properly"; "find where CFG = 1 overfits, that's
  the real indicator" [observed, operator's method].
- Two-stage curriculum: stage 1 trigger plus descriptive phrase; stage 2 some captions drop the
  phrase (slug only) for a small share of steps [plan, not run].
- Check whether `psai4rt` sits near other token embeddings. Try brief text-encoder training
  (200-600 steps) to make the slug carry more [plan, not run].
- Regularization "might be less necessary with the size of the dataset" [operator's view].
- 1344 px only after a stable 1024 run. Look for a better optimizer than Adafactor.
  Flash attention 3 [plan].

## Confidence notes

- Run labels were wrong at least twice: an "adamw / 1 cycle" run was Adafactor with 4 cycles,
  and in S2 a "constant" run turns out to have been cosine. One LR is ambiguous (run 14, 3e-6
  vs 3e-5), and the LR of run 15 differs between S1 and S2.
- Most runs change two or more settings at once (LR and resolution, scheduler and warmup,
  captions and LR), so single-cause attributions are weak.
