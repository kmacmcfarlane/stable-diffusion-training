---
question: Which automatic measurements of style-LoRA sample images and of training track human judgements of style strength, overcooking, prior damage, face drift, text damage, copying and diversity?
run: 2026-12-15-sample-telemetry
date: 2026-12-15
retrieved: 2026-12-15
intensity: standard
shape: kb
confidence: well-supported (what exists, what is missing); uncertain (which metrics track our verdicts: Phase 2 small-n, E2)
supersedes: []
volatile: true
audience: agents
---
# Sample and training telemetry for style LoRAs

**TL;DR:** no published metric is shown to agree with humans on "which style-LoRA checkpoint is best, overbaked or
unusable", and no trainer automates image metrics for checkpoint choice; the field picks by eye on fixed-seed grids
[E3 tools read; E4 literature]. Metrics are therefore **uncalibrated telemetry, read as paired deltas against the base
render at the same prompt and seed**, adopted only after they correlate with the operator's verdicts on our own renders
(Phase 2). Source run: [2026-12-15 sample telemetry](../../runs/2026-12-15-sample-telemetry/01-synthesis.md).

## Shortlist to test (each a delta vs the base render)

| Axis | Metric | Basis | Grade |
|---|---|---|---|
| Style strength | CSD (ViT-L) cosine to the dataset centroid, LoRA − base; a kNN/CSLS relative readout beside it | only metric built to separate style from content; artist retrieval mAP@1 64.6 vs CLIP 59.4; absolute 0.5/0.8 thresholds unreliable (fail for 20 of 89 artists, 2026 preprint) | E4 |
| Content change | DINOv2 cosine(render, base) | read with CSD: big style gain + high content similarity = "same picture, more style" | E4 |
| Over-saturation, burned contrast | mean / p95 HSV saturation, clipping fraction, RMS contrast | APG (ICLR 2025) measures CFG over-saturation as mean HSV saturation; no human correlation | E4 (measurement only) |
| Crowding / complexity | PNG bytes per pixel, spectral slope | direction ambiguous: a "look here" flag only | G |
| One learned quality score (optional) | Q-Align | best zero-shot AIGC agreement found: SRCC 0.746 (AIGIQA-20K); ~15 GB, ~0.12 s/img | E4, untested on art |
| Copying a training image | SSCD nearest neighbour, beside the existing DINOv2 + SigLIP2 NN metric; excess over base | copy-detection standard; published cuts (0.5 Somepalli selection, 0.75 SSCD README) do not transfer to a 225-image set | E4 |
| Title text | OCR CER / NED against the known title string, paired with base; "empty read" flagged apart | AnyText / TextDiffuser protocol | E4 (protocol); nothing on ornate lettering |
| Face drift | ArcFace cosine to the base face at the same seed + face-detection rate | no validated threshold; nothing on painted faces | uncertain |
| Seed diversity | DreamSim mean pairwise distance per cell (+ Vendi), ratio to the base cell | DreamSim 96.2% human 2AFC vs LPIPS 70.7% (SD object renders, not painterly) | E4 |
| Prior damage | VQAScore on a fixed neutral prompt set, paired | beats CLIPScore on every benchmark (GenAI-Bench pairwise 63.3 vs 52.2) | E4 |

**Do not use:** FID/KID at ~200 images (unstable); Gram-matrix style loss (r = 0.041 with human style ratings); LPIPS
as style (r = −0.404); NIQE / BRISQUE (zero-shot SRCC 0.19-0.28 on AI images); LAION aesthetic as style (56.8%
pairwise, subculture-biased); KonIQ-trained IQA (MANIQA, LIQE favoured anime and artefact-laden images in a LoRA
paper); Laplacian sharpness alone (rises with crowding and with good ornate detail alike) [E4].

## Reading rules

- **Pair everything with base.** Four independent lines of evidence (style, low-level, detectors, design) agree that
  absolute values mislead on maximal art; the same-prompt-same-seed base render is the control. A render whose base
  fails a detector (no face found, unreadable title) carries no signal for that metric.
- **Three kinds of resemblance:** SSCD = a specific training image reproduced; DINOv2 NN = composition borrowed;
  CSD = manner borrowed ("leans to one artist" is this axis; no copy detector covers it).
- **Expect style scores to plateau, not turn over, at overbaked.** No source shows a metric falling at overbaking;
  damage must come from a separate axis (saturation/clipping, diversity, face, text, prior damage).
- **Thresholds only from ROC / rank correlation against the operator's verdicts**, per prompt class, with the verdict
  stored beside the metrics.

## Training side

- musubi-tuner has **no validation loss** (PR #63 is a stale draft); `--log_grad_metrics` logs pre-clip grad norm to
  the tracker today [E3, source read].
- A **post-save LoRA stats script** (delta Frobenius norm per block, singular spectrum, effective rank, cosine to the
  previous save) costs seconds per save from the rank-32 factors and needs no trainer patch. Hypothesis telemetry: no
  diffusion evidence that these track quality [G; LLM-only evidence for intruder dimensions].
- A **fixed-noise held-out loss** (LoRA-on minus LoRA-off, 3-5 fixed sigmas, separate process) is the best-motivated
  loss signal (DVAR, NeurIPS 2023, SD personalisation) but measures dataset fit, not the operator's "best"; OneTrainer
  says stop at its minimum, spacepxl says slight over-training can look better [E4, contested].

## Pipeline and dashboard

Nobody automates per-job VRAM/time, black/NaN or refusal-card detection, base-relative per-image metrics, or a
per-checkpoint table joining loss and image metrics; no tool marks the human-chosen checkpoint on a curve [E3/E4].
Design adopted for ours: a `<render>.metrics.json` beside each PNG (sampler JSON untouched; tool versions recorded),
one table per study (CSV/Parquet, and a W&B Table logged once at study end), the operator's verdict as a column.
Estimated cost 2-5 minutes per ~200-image study on one 96 GB GPU (from reported 3090 timings; not measured).

## Licences

pyiqa 0.1.17 is PolyForm-Noncommercial; insightface pretrained models and AdaFace weights are non-commercial research;
HPSv3 is CC BY-NC-SA; CSD weights: the HF model card states CC BY-4.0 (the repo states none). Fine for private evaluation; keep weights and caches out of
the public repo.

## Phase 2 on our renders (r11-r15)

Pipeline: `scripts/telemetry` (README there). Results: [Phase 2 note](../experiments/2026/2026-12-15-sample-telemetry-phase2.md).
- No single metric picks the checkpoint; at fixed strength 1.0 the best trackers were CSD kNN-5 delta at CFG 7 and
  ArcFace-to-base-face and saturation loss at CFG 1, each on 3-4 best cells [E2].
- CSD deltas do not rise reliably with strength per render and tiles do not beat the full image [E2].
- Distance from base (DreamSim, DINOv2, CSD to base) measures strength, not quality [E2].
- ArcFace detects our painted faces (100% of base face prompts); PaddleOCR reads every base title [E2].
- LoRA overbaking lowers saturation at CFG 1: it does not move saturation the way CFG does [E2].
- LoRA delta norm separates best from overbaked within one LR schedule but not across schedules [E2].

## Open

Out-of-sample check on r15 2050 and r16; more seeds per cell before reading seed diversity or title CER; Q-Align and
VQAScore prior-damage prompts untested.

## History

- 2026-12-15: created from run 2026-12-15-sample-telemetry (5 lanes, verifier PASS 11/12 supported).
- 2026-12-15: Phase 2 results on r11-r15 added (E2); CSD licence from the HF model card.
