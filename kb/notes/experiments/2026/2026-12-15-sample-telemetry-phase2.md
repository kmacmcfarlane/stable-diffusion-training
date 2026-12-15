---
question: Do the shortlisted sample and LoRA-weight metrics track the operator's verdicts (undertrained / best / overbaked / unusable) on the Ideogram 4 runs r11-r15?
run: none (source: this repo's telemetry pass, scripts/telemetry, on existing r11-r15 renders; 2026-12-15)
date: 2026-12-15
retrieved: 2026-12-15
intensity: standard
shape: kb
confidence: uncertain (3-4 best cells and 7-8 bad cells per CFG at fixed strength; cells share prompts and seeds)
supersedes: []
volatile: true
audience: agents
---
# Sample telemetry Phase 2: metrics vs verdicts on Ideogram 4 r11-r15 (2026-12-15)

**TL;DR:** 1,171 existing renders (141 base) over 5 runs and 6 studies, plus 165 LoRA saves, scored with the
[shortlist](../../practices/sample-telemetry.md) as paired deltas against the base render, and correlated with
the operator's E1 verdicts. **No metric orders checkpoints reliably on its own** [E2]. With strength held at 1.0:
- **CFG 7: CSD style kNN-5 delta is the best single tracker** (AUC overbaked-vs-best 0.91, within-run 0.88);
  it reads "how strongly stylised", which is what the operator called overbaked on r15 [E2, small n].
- **CFG 1: ArcFace cosine to the base face falls and mean saturation falls** for overbaked checkpoints
  (AUC 0.10 and 0.19, i.e. 0.90 / 0.81 in the "lower is worse" direction) [E2, small n]. LoRA overbaking
  does **not** look like CFG over-saturation.
- **Distance-from-base metrics (DreamSim, DINOv2, CSD to base) track LoRA strength, not quality**: they move
  monotonically in 68-96% of strength sweeps and separate best from overbaked mainly through strength
  (DreamSim to base: AUC 0.78-0.85 pooled over strengths, 0.47-0.52 at strength 1.0) [E2].
- **LoRA delta Frobenius norm** puts every best checkpoint of r11-r14 at 19-23 and every overbaked/unusable
  checkpoint of r11-r13 at 29-38, but r15 (called overbaked) sits at 6.5-14: the norm tracks LR × steps, not
  the verdict across schedules [E2]. Cosine to the previous save is ~1.0 at every cosine minimum: uninformative there.

## Setup

- Renders: checkpoint-sampler studies already on disk (thorough: 4 prompts × 2 seeds × CFG 1/7 × strength
  0.75/1.0/1.25; decision; cosine-minima; real-prompt studies at strength 0.5-1.25; a 2000×768 title study).
  r15 partially rendered at the time (151 renders). Base renders = the base checkpoint in the same run folder.
- Metrics: CSD ViT-L style head (centroid and kNN-5 of the 225 training images, full image and 2×2 tiles);
  DINOv2-L, SigLIP2-so400m and DreamSim to the base render; HSV saturation mean/p95, clipping, RMS contrast,
  colourfulness, PNG bytes/pixel, spectral slope (deltas); SSCD and DINOv2/SigLIP2 nearest training image
  (excess over base); PaddleOCR (PP-OCRv6) CER on the title prompt; insightface buffalo_l face detection and
  ArcFace cosine to the base face; DreamSim seed diversity per cell over the base cell's.
- Labels: verdicts as an ordinal (0 undertrained, 1 best/keeper, 2 overbaked, 3 unusable) per (run, step,
  strength), stated verdicts read at strength 1.0, extended with two monotone rules (undertrained at s ⇒ at
  lower s; overbaked/unusable at s ⇒ at higher s) and r14's "earlier minima lighter" as 0. Encoded in
  `scripts/telemetry/verdicts.json`. Unit = cell (run, step, strength, CFG), value = mean over its renders.
- Cost: GPU embedding of 892 images + 225 training images took 93 s at 4.9 GiB peak (fp16, batch 16) on a
  96 GB workstation GPU shared with training and sampling; faces + OCR on CPU ~7 min; LoRA stats ~2 min per
  run on CPU [E2, measured].

## Results (square-image studies; AUC = P(bad cell > best cell))

| Metric | CFG 7 AUC (s=1.0) | CFG 7 within-run | CFG 1 AUC (s=1.0) | CFG 1 within-run | Rises with strength |
|---|---|---|---|---|---|
| CSD kNN-5 delta | 0.91 | 0.88 | 0.38 | 0.00 | no (15-26% of sweeps) |
| CSD centroid delta | 0.75 | 0.65 | 0.48 | 0.38 | no (23-29%) |
| SSCD NN excess | 0.78 | 0.59 | 0.48 | 0.44 | no |
| DINOv2 NN excess | 0.78 | 0.88 | 0.29 | 0.56 | weakly (43-53%) |
| SigLIP2 to base | 0.28 | 0.06 | 0.43 | 0.06 | falls (65-83%) |
| DreamSim to base | 0.47 | 0.82 | 0.52 | 0.88 | yes (94-96%) |
| Saturation mean delta | 0.47 | 0.59 | 0.19 | 0.00 | falls at CFG 1 (80%) |
| Highlight clipping delta | 0.66 | 0.65 | 0.24 | 0.69 | yes at CFG 7 (83%) |
| Spectral slope delta | 0.09 | 0.18 | 0.14 | 0.25 | no |
| ArcFace cosine to base face | 0.75 | 0.29 | 0.10 | 0.06 | falls weakly |
| DreamSim diversity ratio | 0.22 | 0.65 | 0.00 (3 vs 5) | 0.38 | no |

n at strength 1.0: CFG 7 4 best vs 8 bad cells, CFG 1 3 vs 7; within-run = share of best/bad cell pairs inside
r11-r13 where bad > best (16-17 pairs). Full tables (Spearman, strict labels, monotonicity) are produced by
`python -m telemetry analyze`.

- **Detectors work on this art** [E2]: ArcFace found a face in 100% of base renders of face prompts (0% on
  animal, street and title prompts) and in 88-100% of LoRA renders of face prompts. PaddleOCR read every base
  title (no empty reads; all-text CER 0.10, main-line CER 0.27). Title CER on LoRA renders ranged 0.0-0.65
  with only 2 seeds per cell: too few cells (5 best vs 4 bad) to read.
- **No copying** [E2]: SSCD max cosine to any training image 0.35 (base max 0.30); NN excess over base +0.01
  to +0.03 on average, higher for overbaked cells at CFG 7 (composition pull, not copies).
- **CSD does not plateau-then-hold as expected**: CSD deltas are small (+0.04 mean centroid gain; the base
  is already prompted into the genre at 0.51) and do not rise reliably with strength per render; they rank
  runs (r15 highest, r14 keeper lowest at CFG 7) more than they order steps within a run.
- **Tiles vs full image**: CSD on 2×2 tiles did not beat the full image (AUC 0.66-0.75 vs 0.75).
- **LoRA stats** [E2]: effective rank of the delta falls with training (22-23 at step 450-550 to 20-21 at the
  last save) and top-5 singular energy share rises (0.78-0.80 to 0.81-0.84) in every run, monotone with
  steps, so they add nothing over step count.

## Conclusion

Telemetry is worth logging (it now goes to W&B beside loss) but is not a checkpoint picker: the strongest
signals are a style-strength axis at CFG 7 (CSD kNN delta) and two damage axes at CFG 1 (face drift from base,
saturation loss), each on 3-4 best cells. Next: score r15 2050 and r16 when rendered and check whether the
CFG 7 CSD and CFG 1 face/saturation directions hold out of sample; add more seeds per cell before reading
diversity or title CER.

Informs: [sample-telemetry practice](../../practices/sample-telemetry.md),
[evaluating runs](../../practices/evaluating-runs.md). Runs: [r11-r15 series](2026-12-15-ideogram4-lora-series-r11-r15.md).
