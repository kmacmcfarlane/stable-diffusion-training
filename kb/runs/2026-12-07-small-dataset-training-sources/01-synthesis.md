---
question: What do the operator's Qwen-Image full-finetune runs and a long chatbot conversation about small-dataset training establish together, where do they conflict, and how confident is each conclusion?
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
# 01 — Synthesis

TL;DR: the two sources describe overlapping runs and agree on five things. (1) A **fixed,
descriptive trigger phrase** in every caption works far better than a bare made-up slug.
(2) **CFG 1 samples** are the earliest and most honest overfit indicator. (3) For a Qwen-Image
full finetune on 225 images, the usable LR band is narrow: **2e-6 constant** worked and 3e-6
damaged the prior early. (4) Bad labels and mixed-up checkpoints caused the worst
misreadings. (5) Regularization images helped little on the 225-image set. Everything about
LoRAs is extrapolation: neither source has a LoRA run.

## Established (both sources, operator-observed)

| # | Conclusion | Evidence | Confidence |
|---|---|---|---|
| E1 | A fixed descriptive phrase after the slug, the same in every caption and in the same order, makes the style learnable and prompt-portable. A bare slug alone did not carry the style. | S2-A (7-image set: "really good outputs ... only if I include the common phrase"); S1 runs 10-17 adopted the phrase for the 225 set | High for Qwen-Image full finetune; medium as a general rule |
| E2 | CFG 1 samples show prior damage first. CFG 2-3 can hide it ("pulls it back together"). Pick the earliest checkpoint where CFG 1 still draws the right subject and CFG 2-3 shows the style. | S1 runs 10-17; S2-B, S2-G | High |
| E3 | Qwen-Image full finetune, 225 images, Adafactor, batch 1, 1024 px: 1e-4 broken in 4 epochs; 1e-5 to 2e-5 messy at CFG 1 within ~10 epochs; 3e-6 damaged by ~1,000-1,500 steps; **2e-6 constant: style builds over 9k steps, CFG 1 altered but intact**; 1e-6 no movement in ~2,250 steps | S1 runs 2, 10-17; S2-B | High for the ordering; medium for exact numbers (labels unreliable) |
| E4 | The threshold is sharp: about 2-3x in LR separates "little visible change" from "prior damage". | S2-B; S1 runs 13-17 | Medium-high |
| E5 | A run that was secretly cosine, or a mixed-up checkpoint, made a good LR (2e-6) look dead. Labels must match the config, and checkpoints need unambiguous names. | S2-B correction; S1 "MISNAMED" | High |
| E6 | Regularization images at 1:1 on the 225 set at 3e-6 slowed the damage only a little. The operator then dropped them. | S1 run 16; S2-B | Medium (one run) |
| E7 | musubi-tuner Qwen-Image specifics: sample CFG key is `cfg_scale` (also per subset); dataset TOML rejects `is_reg`; sample prompts can't be changed mid-run; `sample_at_first` gives step-0 samples. | S1 run 12; S2-C | High |
| E8 | Memory and speed: full bf16 finetune at 1024 barely fits a 24 GB card with 30-32 blocks swapped, ~10.6 s/it and 22 GB system RAM. On a 96 GB card, 2.65 s/it (90k steps in 66 h). Full checkpoints filled a disk at save-every-8-epochs. | S1 runs 1, 3, 4, 7 | High (measured, one config each) |

## Supported by one source or by advice only

| # | Claim | Source | Confidence |
|---|---|---|---|
| A1 | Terse tag captions (subject, composition, motifs) beat VLM paragraphs | S2-F advice; S1 run 17 used them, with no isolated A/B | Medium-low |
| A2 | Caption dropout 0.35 weakens conditioning and speeds up CFG 1 damage. Use 0 for discovery and ≤ 0.15 later | S2-F advice; dropout was 0.35 in the messy runs and 0 in the good ones, confounded | Medium-low |
| A3 | A two-stage curriculum (phrase, then some slug-only captions) can make the slug work alone | S2-E advice; S1 to-do | Low (untested) |
| A4 | Warmup at 1-2% of steps | S2-D advice; S1 adopted 1% | Medium |
| A5 | Constant LR for discovery, then a cosine polish from the best checkpoint | S2-D advice; S1 run 18 plan | Low-medium (no polish result) |
| A6 | High resolution (1328/1344) only after a stable 1024 run | S2-H advice; S1 run 6 over-baked at 1344, confounded with a 2x LR | Medium-low |
| A7 | Reg images: generate from the base model with neutral prompts and captions, no trigger, CFG 3-5 | S2-H advice | Medium (standard practice, untested here) |
| A8 | `qwen_shift` timestep sampling may reduce texture blow-up compared with `qinglong_qwen` | S2-G advice | Low |

## Conflicts

1. **2e-6: dead zone or good?** Mid-conversation the operator and the chatbot both read 2e-6 as
   "no movement". This was resolved: the run was cosine, and later the wrong checkpoints were
   evaluated. Final reading: 2e-6 constant is good (E3, E5).
2. **Which LR damaged the prior at 1,500 steps.** S1 names that run 2e-6. In S2 the operator
   says 3e-6. Unresolved; the KB records "2e-6 to 3e-6, most likely 3e-6".
3. **Run 14's LR**: the name says 3e-6 and the params say 3e-5. Unresolved; "overbaked at 20
   epochs, good at 2" fits 3e-5 better.
4. **The trainer author's recommended LR for Qwen-Image**: S2 says 1e-5, S1 says 1e-6 ("original
   recommend"). Unresolved; not load-bearing.
5. **Chatbot vs observation on LR**: the chatbot called 1e-5 "safer" and 3e-6 to 8e-6 "typical".
   Both are contradicted by E3.
6. **Chatbot vs itself**: "cut steps, not LR" (small set) vs "lower LR 30-50%" (large set); "slightly
   messy CFG 1 is not the target" vs "acceptable within a narrow band". The KB keeps the
   operator's working rule: CFG 1 must keep the subject class.
7. **Trainer keys**: the chatbot was wrong four times (see S2-C). Any musubi key it names needs checking
   against the code or a dry run.

## Transfer to LoRA training (inference, not evidence)

- E1, E2, E5 and E7 are about method and tooling, and they should carry over to a LoRA on another
  model that uses the same trainer.
- E3's numbers do not carry over. A LoRA trains far fewer parameters and is normally run at
  1e-4-class LRs. What carries over is the *shape*: a sharp threshold, a narrow band, and the need
  for dense checkpoints and an explicit stop rule.
- E6 matters less for a LoRA. A LoRA leaves the base weights alone, so turning it off restores
  the base model.

## Promoted to notes

`notes/models/qwen-image.md`; `notes/practices/` learning-rate-and-schedules, trigger-words-and-phrases,
captioning, caption-dropout, evaluating-runs, memory-and-speed, dataset-size-and-regularization;
`notes/experiments/2026/` the 225-image series and the 7-image series.
