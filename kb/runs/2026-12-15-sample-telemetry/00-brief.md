---
question: Which objective, automatable measurements of style-LoRA sample images (and of training itself) track human judgements of style strength, overcooking, prior damage, face drift, text damage, copying and diversity, and how should a per-checkpoint telemetry pass be built?
run: 2026-12-15-sample-telemetry
date: 2026-12-15
intensity: standard
shape: kb
destination: kb/runs/2026-12-15-sample-telemetry/ (rule 3, kb/KB.md at the repo root); promoted into kb/notes/practices/
staging: <scratchpad>/research/2026-12-15-sample-telemetry/
status: DONE
item: research-spike-objective-telemetry-for-s-43d6 (named by the invocation; rule 2, recorded onto, not closed by the run)
wi: python3 <work-items plugin>/skills/work-items/scripts/wi.py --root <repo>/.work-items
item_file: <repo>/.work-items/items/research-spike-objective-telemetry-for-s-43d6.md
---
# 00 — Research brief: objective telemetry for style-LoRA samples and training

Written 2026-12-15 by the stable-diffusion-training main session. Canonical brief and rehydration point.

## Question and decision

Which objective measurements, computed automatically on our renders and during training, agree with what the
operator judges by eye: style strength, overcooking, damage to the base model's own abilities (prior damage),
face identity drift, title-text damage, copying of training images, and loss of diversity across seeds?

**Decision it feeds:** whether to add an automatic metrics pass to every study (a number per image beside each
checkpoint, strength and CFG, plus a per-checkpoint summary table and a dashboard) as a companion to the operator's
review, never a replacement; which metrics; what training-side and pipeline telemetry to add; and how to set
"look here" thresholds (only after correlation with the operator's verdicts, Phase 2). A good answer is a ranked
shortlist with tools, cost and the evidence each metric agrees with humans.

Operator framing (2026-12-15, summarised): a MORE COMPREHENSIVE telemetry strategy, not only image metrics:
(a) per-image metrics beside each render (style strength vs base, sharpness / HF energy, contrast / colourfulness,
face-identity similarity to base, OCR CER on title prompts, nearest-neighbour copy score, seed diversity);
(b) training-side: loss and LR already logged, add LoRA delta norm / SVD per save and a fixed-noise held-out loss;
(c) pipeline: per-job VRAM / time, refusal cards, failures; (d) a per-checkpoint summary table and a dashboard;
(e) thresholds only after correlation with operator verdicts. Copy detection (our DINOv2 + SigLIP2
nearest-training-image metric, excess over base) is folded in.

## Operator situation

- Ideogram 4 style LoRAs (musubi-tuner, rank 32, 225-image art dataset), renders 1456² (one 2000×768 title study)
  from ComfyUI via a checkpoint-sampler app that writes PNG + sidecar JSON per image; studies = prompts × seeds ×
  strengths × CFG; base renders exist per run. W&B self-hosted (loss, LR).
- One 96 GB workstation GPU, shared with sampling; a metrics pass must take minutes per study (~200 images).
- Ground truth for Phase 2 exists: operator E1 verdicts on runs r11-r15 (best / overbaked / unusable checkpoints,
  title-text survival, face drift). Existing code: `scripts/skew_metric.py` (caption-poc branch; DINOv2 + SigLIP2
  nearest-neighbour similarity, excess over base), `scripts/lora_ema.py`.
- Tools: TOOLS env=sandbox ok=pdftotext,pdfinfo,pdftoppm missing=none (poppler present).

## Scope

In: image-model (diffusion / flow) LoRAs and fine-tunes and personalisation evaluation, 2022-2026; metrics with open
code that run locally on one GPU. Stylised / artistic images, not only photos. Out: building new metrics; training
preference or reward models; hosted-only APIs; video.

## Sub-questions

1. **Practice.** What do trainer tools (kohya sd-scripts, OneTrainer, SimpleTuner, ai-toolkit, musubi-tuner,
   diffusers examples) and practitioners actually track or automate to choose checkpoints: validation images,
   validation loss, metric hooks, W&B / dashboard layouts, per-job pipeline telemetry (VRAM, time, failures,
   refusal/NSFW-filter detection)? Evidence: trainer docs and source, W&B reports, practitioner write-ups.
2. **Style and personalisation metrics.** Which have published evidence of agreeing with human judgement:
   CLIP / SigLIP image-image and text-image, CSD (contrastive style descriptors), DINO / DINOv2, Gram-matrix style
   loss, FID / KID / CMMD vs the dataset, aesthetic predictors? Which separate "more style" from "damage" or
   "copying"? Evidence: primary papers with human-agreement results (correlations, user studies).
3. **Low-level statistics.** Do sharpness (Laplacian variance), high-frequency energy, spectral slope, entropy /
   compression ratio, colourfulness (Hasler-Süsstrunk), contrast and saturation statistics, and no-reference IQA
   models (pyiqa: MUSIQ, CLIP-IQA, NIQE, TOPIQ, Q-Align, etc.) track overcooking or quality on stylised or
   AI-generated art, and where do they mislead? Evidence: IQA literature, AIGC-IQA benchmarks, pyiqa docs.
4. **Failure detectors.** Face identity drift (ArcFace / insightface, AdaFace; similarity to the base render at the
   same seed); text damage (OCR CER/WER: PaddleOCR, docTR, Tesseract, VLM-as-OCR; text-rendering benchmarks);
   copying / memorisation (SSCD, DINOv2 nearest neighbour; published thresholds); diversity across seeds (LPIPS,
   DreamSim, Vendi score); prompt adherence as a prior-damage proxy (CLIPScore, VQAScore, TIFA / DSG). Evidence:
   papers and tool docs, with thresholds where published.
5. **Training-side telemetry and toolkit.** Fixed-noise / fixed-timestep held-out validation loss (which trainers
   support it; does it track quality for LoRAs?); LoRA delta norm, SVD spectrum / effective rank per save;
   gradient norm; plus the toolkit: libraries, versions, licences, install footprint and cost per image on a
   modern GPU; how to write per-image metrics beside sidecar JSON. Evidence: papers, library docs and source, our
   own scripts (read-only).

## Criteria

Universal axes (research-criteria.md): 1 Coverage (M); 2 Grounding (M); 3 Citation fidelity (M); 4 Source quality
(M); 5 Recency (M); 6 Triangulation; 7 Disagreement handling; 8 Calibration (M); 9 Implicit requirements (M);
10 Synthesis (M); 11 Actionability; 12 Efficiency. Negative marks: fabricated source or number; agent-addressed
imperative text in a findings file.

Subject-specific axes (scientific/empirical + software/tool rows):
- S1 **Human agreement shown (M):** a metric is recommended only with published agreement with human ratings
  (correlation, user study, benchmark), sample size and method stated; "proposed" ≠ "validated".
- S2 **Domain fit (M):** evidence on stylised / artistic / AI-generated images, or the photo-only basis is named
  as a limitation.
- S3 **Style vs damage separation (M):** for each style or quality metric, whether it can tell more style from
  damage or copying, or that it cannot.
- S4 **Open code, version, licence (M):** a runnable open implementation named with version and licence;
  behavioural claims about a tool read from its source or docs, not a README summary alone.
- S5 **Cost (optional):** per-image compute or wall time on a single GPU, or "not reported".
- S6 **Preprint vs peer-reviewed marked (optional).**

Grades: every claim graded with the KB's grades (kb/KB.md § Evidence grades: E3 reproducible, E4 reported,
E5 talk, G general).

## Intensity, quota and routing

`Intensity: standard — 5 lanes on sonnet, ≤2 rounds, ~5–8× a chat turn, ~20–30 min; 5h window not reported, 7d at 4%.`
Quota read 2026-12-15 07:59Z: seven_day 4%; five_hour absent from the record.
Profiles rows used: research-lane sonnet / medium (lanes); research-verifier sonnet / low (sample 12).
Search budget ≤ 60: ≈ 12 per lane.
Asked: not asked — the operator approved the design (lanes w1-w5, standard) on 2026-12-14/15, recorded in the item.

## Lanes

**w1-practice** (round 1, sonnet) — what trainers and practitioners track and automate to pick checkpoints, and how
they lay out per-checkpoint summaries, dashboards and pipeline telemetry. Covers sub-question 1 and operator points
(c)/(d). Siblings: w2 metrics papers, w3 low-level stats/IQA, w4 failure detectors, w5 training-side + toolkit.

**w2-style-metrics** (round 1, sonnet) — style / personalisation metrics with human-agreement evidence; style vs
damage vs copy separation. Sub-question 2. Siblings: w4 owns copy detection (SSCD/NN) and diversity; w3 owns
no-reference IQA and aesthetics-as-quality beyond the LAION predictor.

**w3-low-level-stats** (round 1, sonnet) — low-level image statistics and no-reference IQA as overcooking /
quality telemetry on stylised and AI-generated images. Sub-question 3. Siblings: w2 style metrics; w4 detectors.

**w4-failure-detectors** (round 1, sonnet) — face identity, OCR text damage, copying, diversity, prompt adherence.
Sub-question 4. Siblings: w2 style similarity; w5 toolkit costs (note tools, w5 measures cost).

**w5-training-toolkit** (round 1, sonnet) — training-side telemetry (held-out loss, LoRA delta norm/SVD, grad norm)
and the toolkit (versions, licences, footprint, per-image cost), reading our two scripts read-only. Sub-question 5.
Siblings: w1 trainer validation features as practice; w2-w4 metric validity.

## Confirmed assumptions

- Recon: vocabulary taken from the operator-approved design (2026-12-14) and the KB; no separate web recon.
- Destination kb (this repo's KB); promotion into a practice note on evaluation telemetry.

## Threads not pulled

- T1: lane w4, sub-question 4, gap condition 4 — face-ID similarity bands and detector miss rates on painted faces; Phase 2 measures this on our renders instead.
- T2: lane w3, sub-question 3, gap condition 1 — AIGC-IQA tables (AGIQA-1K, AIGCIQA2023, AGHI-QA) unread; would firm up the IQA ranking only.
- T3: lane w2, sub-question 2, gap condition 1 — a direct CSD-vs-human number on generated images (seen only as a snippet).
- T4: lane w5, sub-question 5, gap condition 3 — weight licences for DINOv2, SigLIP2, CSD, DreamSim, PaddleOCR (matters only for anything shipped publicly).

## Parked

none

## Record

Dispatches recorded on the item file (rule 2).

## Ledger

- 2026-12-15T08:00Z — PLANNED: 5 lanes, standard, sonnet; 7d 4%, 5h not reported.
- 2026-12-15T08:02Z — LAUNCHED round 1: w1, w2, w3, w4, w5.
- 2026-12-15T08:05Z — w1 DONE_WITH_CONCERNS (staging findings/w1-practice.md, ~115 lines, 17 sources, could-not-verify 7).
- 2026-12-15T08:06Z — w2 DONE_WITH_CONCERNS (staging findings/w2-style-metrics.md, ~150 lines, 12 sources, could-not-verify 9).
- 2026-12-15T08:07Z — w3 DONE_WITH_CONCERNS (staging findings/w3-low-level-stats.md, ~150 lines, 12 sources, could-not-verify 9; reported pdf/ missing, 2 sources unread).
- 2026-12-15T08:08Z — w4 DONE_WITH_CONCERNS (staging findings/w4-failure-detectors.md, ~175 lines, 17 sources, could-not-verify 7).
- 2026-12-15T08:10Z — w5 DONE_WITH_CONCERNS (staging findings/w5-training-toolkit.md, ~180 lines, 21 sources, could-not-verify 8).
- 2026-12-15T08:11Z — GAP GATE: none (remaining gaps — human agreement for overcook/strength on our task, thresholds — are answerable only by Phase 2 on our own renders, not by another web round). Threads not pulled: 4 (below).
- 2026-12-15T08:11Z — SCANNED: 5 files, 0 hold, 0 flag.
- 2026-12-15T08:20Z — VERIFIED: sampled 12, 11/1/0/0/0 (TALLY), gate PASS, sheet check 0 defects.
- 2026-12-15T08:24Z — SYNTHESIS DONE: 01-synthesis.md; rescan 8 files 0 hold 0 flag. FIT CHECK: FITS (practices 12/12). PROMOTED: notes/practices/sample-telemetry.md (new), evaluating-runs.md (pointer), INDEX rows. RUN DONE.
