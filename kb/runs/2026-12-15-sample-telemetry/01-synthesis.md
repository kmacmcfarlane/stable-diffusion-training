---
run: 2026-12-15-sample-telemetry
date: 2026-12-15
retrieved: 2026-12-15
intensity: standard
shape: kb
lanes: [w1-practice, w2-style-metrics, w3-low-level-stats, w4-failure-detectors, w5-training-toolkit]
confidence: well-supported (what exists and what is missing); uncertain (whether any metric tracks our verdicts)
volatile: true
audience: agents
---
# 01 — Synthesis: objective telemetry for style-LoRA samples and training

## The answer

**No published metric has been shown to agree with humans on the question we ask: which checkpoint of a style LoRA
is best, overbaked or unusable.** Every human-agreement number in the literature comes from a neighbouring task
(artist retrieval, style transfer, personalisation, photo or AIGC quality, model-level preference) [w1, w2, w3, w4, w5
all converge; load-bearing]. No trainer automates image-side metrics for checkpoint choice either; the field picks
checkpoints by eye on fixed-seed grids [w1]. So an automatic pass is worth building only as **uncalibrated telemetry
read relative to the base render at the same prompt and seed**, whose value is decided by Phase 2: correlation with the
operator's r11-r15 verdicts on renders we already have. Confidence: well-supported for "nothing transfers";
uncertain for which metrics will track us.

The shortlist to test in Phase 2 (each a paired delta against base, never an absolute):

| Failure / quality axis | Metric to test | Why this one | Evidence grade (what it is validated on) |
|---|---|---|---|
| Style strength | CSD (ViT-L) cosine to the dataset centroid, LoRA minus base; plus a CSLS / kNN relative readout | only metric built to separate style from content | E4: WikiArt artist retrieval mAP@1 64.6 vs CLIP 59.4; absolute thresholds (0.5/0.8) shown unreliable for 20 of 89 artists (preprint) |
| Content change (paired with style) | DINOv2 cosine(render, base) | separates "same picture, more style" from "different picture" | E4: object/layout similarity benchmarks |
| Over-saturation / burned contrast | mean and p95 HSV saturation, clipping fraction, RMS contrast (deltas) | the one published precedent (APG, ICLR 2025) measures CFG over-saturation as mean HSV saturation | E4 as a measurement; no human correlation |
| Crowding / complexity | PNG bytes per pixel, spectral slope (deltas, "look here" only) | cheap; direction ambiguous | none (G) |
| Quality (one learned score) | Q-Align, optional | best zero-shot AIGC agreement found: SRCC 0.746 on AIGIQA-20K; 15.4 GB, ~0.12 s/img | E4, photo-like AIGC; untested on stylised art |
| Copying a training image | SSCD nearest-neighbour (new) beside existing DINOv2 + SigLIP2 NN, excess over base | SSCD is the copy-detection standard (Somepalli: >0.5 selects copying; README: >0.75 ≈ 90% precision on DISC) | E4; thresholds not transferable to a 225-image set |
| Title text damage | OCR CER / NED against the known title string (PaddleOCR), paired with base; "empty read" flagged separately | AnyText/TextDiffuser protocol; we know the intended string | E4 protocol; no evidence on ornate lettering |
| Face drift | ArcFace (insightface) cosine to the base face at the same seed + detection-rate flag | the standard embedder | no validated threshold, nothing on painted faces |
| Seed diversity | DreamSim mean pairwise distance per cell (+ Vendi on the same embeddings), ratio to the base cell | DreamSim 96.2% human 2AFC on NIGHTS vs LPIPS 70.7% | E4, SD v1.4 object renders, not painterly |
| Prior damage | VQAScore on a fixed neutral prompt set, paired | beats CLIPScore on every benchmark (GenAI-Bench 63.3 vs 52.2) | E4, photo prompts |

**Drop:** FID/KID at ~200 images (unstable), Gram-matrix style loss (r = 0.041 with human style ratings), LPIPS as a
style metric (r = -0.404), NIQE/BRISQUE (zero-shot SRCC 0.19-0.28 on AI images), LAION aesthetic score as style
(56.8% pairwise, subculture-biased), KonIQ-trained IQA models (MANIQA, LIQE favoured anime and artefact-laden images in
a LoRA paper), Laplacian sharpness alone (rises with crowding and with good ornate detail alike) [w2, w3].

**Training side:** turn on musubi's `--log_grad_metrics` (ships today, logs pre-clip grad norm to W&B); add a
**post-save LoRA stats script** (delta Frobenius norm per block, singular spectrum, effective rank, cosine to the
previous save: seconds per save, no trainer patch). Both are hypothesis telemetry (no diffusion evidence that they track
quality). A **fixed-noise held-out loss** (LoRA-on minus LoRA-off, 3-5 fixed sigmas, run as a separate process because
musubi has no validation loss; PR #63 is a stale draft) is the best-motivated loss signal (DVAR, NeurIPS 2023,
personalisation on SD) but measures dataset fit, not the operator's "best" [w5, w1].

**Pipeline and dashboard:** nobody automates per-job VRAM/time, black/NaN or refusal-card detection, or a
per-checkpoint table joining loss, held-out loss and image metrics; and no tool marks the human-chosen checkpoint on a
curve [w1]. These are ours to build: a `<render>.metrics.json` beside each PNG (sampler JSON untouched), a per-study
Parquet/CSV, one W&B Table per study logged at study end, and the operator's verdict as a column so thresholds can be
fitted [w1, w5].

## Cross-lane work

1. **Cost of the full pass** (w3 pyiqa timings × w5 design): the embedding models resize to 224-518 px, so GPU time is
   milliseconds per image per model; ~200 images × ~6 models ≈ seconds of GPU, dominated by PNG decode (2.1 MP) and model
   loading; OCR on the ~16 title renders and face detection on portraits add ~1 min; Q-Align adds ~25 s and 15 GB.
   Estimate: **2-5 minutes per study** on the 96 GB GPU (estimate from reported 3090 timings, not measured on the training host).
2. **Converging principle — paired deltas against base** (w2 CSD-centroid delta, w3 low-level deltas, w4 face/OCR/copy
   excess over base, w5 pairing key): four lanes independently conclude that absolute values mislead on this art and that
   the same-prompt-same-seed base render is the control. Load-bearing: the metrics pass must key every render to its base.
3. **Converging principle — calibrate on our own verdicts** (w1: nobody has done it; w2: no threshold transfers; w4:
   published thresholds are selection cuts on other data; w5: training-side signals unvalidated). The Phase 2 correlation
   is not a nice-to-have; it is the only validation available.
4. **Three-axis reading of "resemblance"** (w2 + w4): SSCD → a specific training image is reproduced (content copy);
   DINOv2 NN → composition borrowed; CSD → manner borrowed. The operator's "leans to one artist" is the CSD axis, which no
   copy detector covers.
5. **Licences** (w3 + w4 + w5): pyiqa 0.1.17 is PolyForm-Noncommercial; insightface pretrained models and AdaFace weights
   are non-commercial; HPSv3 CC BY-NC-SA; CSD weights unlicensed. Fine for private evaluation on a non-commercial base
   model; the public repo may hold our scripts but never vendored weights or caches.

## Contradictions

- **CSD reliability:** strong retrieval numbers (CSD paper) vs unreliable absolute scores (Frochte 2026 preprint) vs an
  unopened snippet claiming AUC 0.54 vs humans. Reconciled: CSD ranks neighbours but its absolute values are not
  comparable across artists or prompts; the paired within-prompt delta is its strongest use. Settled by Phase 2.
- **Stop at the held-out loss minimum** (OneTrainer wiki) vs **slight over-training looks better** (spacepxl): different
  goals (generalisation vs likeness); no data settles it for style; our verdicts would.
- **SSCD threshold 0.5** (Somepalli, selection cut) vs **0.75** (SSCD README, DISC precision): different models and data;
  neither applies to our set.

## Negative results

- No trainer or published workflow computes image metrics per checkpoint × strength × CFG relative to base [w1].
- No metric has a published turning point at "overbaked"; style scores are expected to plateau, not to fall [w2].
- No human-MOS evidence for simple statistics on AI or art images [w3].
- No validated ArcFace threshold and no detector failure rate on painted faces [w4].
- No diffusion evidence that LoRA delta norm, spectrum or grad norm tracks quality [w5].
- musubi-tuner has no validation loss [w1, w5].

## Implications, ranked against the decision

1. **Build the metrics pass, Phase 2 first, on existing renders (r11-r15 + base).** Cheap (minutes), no new renders,
   and the only way to learn which numbers track the operator. Wrong if: no metric separates best from overbaked on
   r11-r15 (then the pass stays a descriptive log, not a flagger).
2. **Start with the cheap, explainable set** (CSD delta + DINOv2 content, saturation/clipping/contrast deltas, SSCD copy,
   OCR CER on titles, face cosine + detect rate, DreamSim diversity), add Q-Align as one optional learned score. Wrong if:
   Q-Align alone tracks verdicts better than the set (then promote it).
3. **Training-side now:** `--log_grad_metrics` on the next run (a card change, so via the plan gate) and the post-save
   LoRA stats script run on existing r11-r15 saves (no GPU). Wrong if: flat across good and bad saves.
4. **Held-out loss later**, as a separate-process experiment, after Phase 2 shows whether image metrics already answer.
5. **Thresholds only from ROC / rank correlation against verdicts**, per prompt class, with the operator's verdict stored
   beside the metrics.

## Open questions

- Does CSD delta rise monotonically with strength and saturate before the operator's "overbaked"? (Phase 2)
- Does CSD at 224-336 px see overbaking at all, or only crops? (Phase 2: full vs tiled crops)
- Do ArcFace detection and similarity work on our painterly portraits? (Phase 2: base-render detect rate first)
- Does PaddleOCR read the base title renders? If not, use a VLM OCR. (Phase 2)
- Does LoRA-weight overbaking move HSV saturation the way CFG does? (the study's strength × CFG grid)

## Verification

Verifier (research-verifier, sonnet, sample 12): GATE PASS. Sheet check TALLY: sampled 12, supported 11, partial 1, contradicted 0, not_found 0, unreachable 0; 0 defects. Scanner: 0 hold, 0 flag. Synthesis axis scored n/a by the verifier (it ran before this file existed).

| Axis | Mandatory | Score | Evidence |
|---|---|---|---|
| 1 Coverage | M | 2 | All five sub-questions have a lane. Unread items are listed as threads not pulled and under "Could not verify". |
| 2 Grounding | M | 2 | 11 of 12 sampled claims SUPPORTED; none CONTRADICTED or NOT_FOUND. |
| 3 Citation fidelity | M | 2 | Figures matched the sources exactly (#1, #3, #5, #7, #8). The one PARTIAL (#2) is a sample-size detail the abstract does not break down. |
| 4 Source quality | M | 2 | Mostly primary papers, docs and source. Snippet-only sources are labelled secondhand and not used for load-bearing figures. |
| 5 Recency | M | 2 | All retrieved 2026-12-15; version and date claims (#9, #10) match the live pages. |
| 6 Triangulation | - | 1 | Most metric claims rest on one paper each; this is stated in the lanes. |
| 7 Disagreement handling | - | 2 | Lanes name conflicts (OneTrainer vs spacepxl; CSD retrieval vs Frochte; SSCD 0.5 vs 0.75). |
| 8 Calibration | M | 2 | Lanes label hypotheses "uncalibrated", "proposed ≠ validated", grade G or E4. Sampled claims did not overstate their sources. |
| 9 Implicit requirements | M | 2 | Licences, public-repo constraints, base-paired design and domain limits are raised unprompted. |
| 10 Synthesis | M | n/a | No synthesis file in the checked set. The lanes' ranked implications are consistent with each other. |
| 11 Actionability | - | 2 | Ranked implications with "wrong if" conditions in each lane. |
| 12 Efficiency | - | 2 | Lanes stayed in budget and reported gaps instead of padding. |
| S1 Human agreement shown | M | 2 | Agreement figures were checked (#1, #2, #5, #7, #12). Metrics with none (Laplacian, ArcFace bands) are flagged as unvalidated. |
| S2 Domain fit | M | 2 | Photo-only bases are named as limits (#1, #7 caveats). StyleJudge and CSD art evidence is noted. |
| S3 Style vs damage separation | M | 2 | Stated per metric, or stated as unable to separate (CMMD, CLIP-I, Laplacian). |
| S4 Open code, version, licence | M | 1 | Verified #4, #8, #10. DINOv2, SigLIP2, CSD-weight and DreamSim-weight licences are unverified, and the lanes say so. |
| S5 Cost | opt | 1 | pyiqa timings come from a repo CSV with no units; the rest are labelled estimates. |
| S6 Preprint vs peer-reviewed | opt | 2 | Marked per source in each lane. |

## Threads not pulled

See 00-brief.md § Threads not pulled (T1-T4).
