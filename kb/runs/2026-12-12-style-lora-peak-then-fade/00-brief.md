---
question: Why does a style LoRA's effect on out-of-distribution subjects peak at an early or isolated checkpoint and then fade back toward the base model with further training, instead of overfitting and breaking the model, and when does each outcome happen?
run: 2026-12-12-style-lora-peak-then-fade
date: 2026-12-12
intensity: standard
shape: kb
destination: kb/runs/2026-12-12-style-lora-peak-then-fade/ (rule 3, KB root kb/KB.md with kind research-kb; also named by the invoking session)
staging: <session scratchpad>/research/2026-12-12-style-lora-peak-then-fade/   # session-scoped; written as a placeholder because this repo is public
status: DONE_WITH_CONCERNS
item: none — sub-agent run (intensity-and-routing.md § The work item, rule 1); the invoking session's item training-knowledge-base-best-practices-f-1668 is its owner's to record on
---
# 00 — Research brief: why a style LoRA peaks, then fades ("self-heals")

Written 2026-12-12 by a sub-agent research orchestrator dispatched from the operator's working
session. This file is the canonical brief and the rehydration point.

## Question and decision

Why does a style LoRA's effect on out-of-distribution (transfer) subjects **peak** at an early or
isolated checkpoint and then **fade** back toward the base model with further training
("self-healing"), instead of overfitting and breaking the model? The operator expected long
training on a small dataset to break the model; the answer must say when each outcome (fade vs
break) happens. For each candidate mechanism: the evidence for it, what it predicts, and a cheap
experiment that tells it apart from the others. Candidates named by the operator:

1. Checkpoint-to-checkpoint noise / SGD fluctuation at batch 1 and constant LR; spikes as
   excursions (remedies: SWA, EMA of weights, checkpoint averaging).
2. Early-training transients: Adam warm-up / bias correction, catapult phase, edge of stability,
   large early updates that settle.
3. Conditioning shortcuts / explaining away: detailed per-image captions let the model reconstruct
   each image from its own description, so a fixed trigger or style phrase loses predictive value
   (caption dropout, DreamBooth / textual inversion / LoRA trigger literature, concept leakage).
4. Low-rank capacity and implicit regularisation in LoRA ("LoRA learns less and forgets less");
   rank, alpha and LR interaction.
5. Non-monotonic dynamics: grokking, epoch-wise double descent, diffusion memorisation vs
   generalisation and dataset size; whether they apply to fine-tuning.
6. Diffusion/flow-specific factors: timestep sampling (which noise levels carry style vs
   content), loss weighting, CFG amplifying a conditional-only adapter, the base prior pulling back.
7. Overfitting signatures in small-dataset diffusion fine-tuning that DO break models (full
   fine-tune vs LoRA, LR thresholds), so the answer covers both regimes.

**Decision it feeds:** the design of r09/r10 and how checkpoint sweeps are read: whether to
average checkpoints or keep an EMA, change caption detail, raise the rank, change timestep
sampling, or treat spikes as noise. Cost of not answering: r09 (a reseed of r02) is read
without knowing whether a non-repeat means noise or a real effect.

Grading rule (KB charter): every outside claim carries E3 reproducible, E4 reported, E5 talk or
G general, and is marked as agreeing with, contradicting, or new relative to our E2 results. An
outside claim never overrides ours; it can only suggest an experiment.

## Operator situation

- Trainer: musubi-tuner, single 96 GB workstation GPU; inference in ComfyUI with a
  reference-correct patch set. Model: Ideogram 4 (FP8 DiT; musubi LoRA on the conditional DiT
  only, forward hooks; flow matching; default timestep sampling logit-normal, std 1.5, shifted).
- Our observations, grade **E2** (agent-judged on reference-correct ComfyUI):
  - rank 32 / alpha 32, AdamW8bit, 1024 px, batch 1; a 225-image painted-art style set; fixed
    trigger phrase in the style fields.
  - r02 (full per-image captions, constant 2e-4): strong transfer at step 1000 only; 750 and
    1250 plain.
  - r08 (terse captions, constant 1e-4, to 10,000 steps): near base throughout, mild painterly drift.
  - r07 (terse, constant 4e-4): dark collapse at step 2000, then strong but distorted at 3000.
  - Cosine-decay runs settle plain.
  - Anchor prompts resembling the dataset drift toward the dataset look late in training.
  - Average training loss flat (~0.78) throughout.
  - Next candidate experiment: r09 = r02's recipe with a new training seed.

## Scope

In: optimisation dynamics, LoRA theory and empirics, diffusion/flow fine-tuning literature
(2018-2026), trainer documentation and code (musubi-tuner, ai-toolkit, SimpleTuner, kohya,
diffusers), well-documented practitioner experiments. Out: inference-pipeline divergences
(covered by run 2026-12-08), captioner choice, memory/speed. "Fade" means the style effect on
transfer prompts shrinking with further steps while samples stay coherent; "break" means
degraded images (collapse, artefacts, lost subject class).

## Sub-questions

1. Mechanism 1 — size of checkpoint-to-checkpoint fluctuation at batch 1 / constant LR; evidence
   that EMA, SWA, LAWA, post-hoc EMA or checkpoint averaging stabilise fine-tuned diffusion or
   LoRA; which trainers (esp. musubi) support them. Primary: papers, trainer code.
2. Mechanism 2 — Adam bias correction, warm-up, catapult / edge of stability; do early large
   updates overshoot then settle, and at what step scale relative to 1000 steps? Primary: papers.
3. Mechanism 3 — caption detail vs trigger binding; explaining away; caption dropout; concept
   leakage; does a token's learned effect decay once per-image captions explain the data? Primary:
   papers (DreamBooth, textual inversion, custom diffusion, style LoRA), trainer docs; E4/E5 for
   practice.
4. Mechanism 4 — LoRA capacity and implicit regularisation; "learns less and forgets less";
   rank / alpha / LR scaling (rsLoRA, LoRA+); does LoRA resist collapse, and when does it not?
5. Mechanism 5 — grokking, epoch-wise double descent, memorisation→generalisation in diffusion
   (time and dataset-size scaling); evidence for fine-tuning specifically.
6. Mechanism 6 — which noise levels carry style; timestep sampling and loss weighting in style
   fine-tuning; CFG with a conditional-only adapter; why flat loss is uninformative.
7. Mechanism 7 — when small-dataset diffusion fine-tuning breaks the model (LR thresholds, full
   FT vs LoRA, signatures like colour/contrast collapse, the r07 dark collapse).
8. Cross-cutting — for each mechanism, its prediction for our observations and the cheapest
   discriminating experiment (one or two runs, or a sampling-only test on existing checkpoints).

## Criteria

Universal axes (research-criteria.md): 1 Coverage (mandatory) · 2 Grounding (mandatory) ·
3 Citation fidelity (mandatory) · 4 Source quality (mandatory) · 5 Recency (mandatory) ·
6 Triangulation · 7 Disagreement handling · 8 Calibration (mandatory) · 9 Implicit requirements
(mandatory) · 10 Synthesis (mandatory) · 11 Actionability · 12 Efficiency. Negative marks: a
fabricated source or number; agent-addressed imperative text in a findings file.

Subject-specific axes (scientific/empirical row plus this subject):

- S1 **Primary paper read**, not a blog summary, for every load-bearing mechanism claim; preprint
  vs peer-reviewed marked. (mandatory)
- S2 **Regime match stated**: each borrowed result says whether it was shown for full training,
  full fine-tuning, or LoRA fine-tuning; for diffusion, flow, or other models; and the dataset
  size. A result from pre-training is G for us, never E3. (mandatory)
- S3 **KB evidence grade** (E3/E4/E5/G) on every claim, and agree / contradict / new vs our E2
  observations. (mandatory)
- S4 **Prediction and discriminating test** stated per mechanism, cheap enough for one GPU.
  (mandatory)
- S5 **Effect size or magnitude** reported where the source gives one (step scales, LR
  thresholds, fluctuation size), not only direction. (optional)
- S6 **Trainer behaviour read from code**, not README, for any claim about what musubi-tuner or
  another trainer does by default. (mandatory where such a claim is made)

## Intensity, quota and routing

Cost line as printed: `Intensity: standard — ~6 lanes on sonnet, ≤2 rounds, ~5-8× a chat turn,
~15-30 min; 5h window not in the sensor record (assumed clear), 7d at 9% (resets 2026-12-14 05:00 local).`

Profiles rows used: `research-lane` sonnet / medium (every lane); `research-verifier` sonnet /
low (sample 12). No step-down, no fallback. Search budget ≤60: recon used 4; ≈9 per lane.

Asked: not asked — the operator named the preset (standard, recorded in the invoking session's
ledger as an operator decision of 2026-12-12); run unattended.

Tools: TOOLS env=sandbox, poppler present (pdftotext, pdfinfo, pdftoppm); CHILD confirmed (the
workspace-level child Dockerfile).

## Lanes

### Round 1

**w1-optimizer-noise-averaging** (round 1, sonnet) — mechanisms 1 and 2: SGD/Adam noise at batch
1 with constant LR, early transients, and weight averaging as a remedy. Scope: SWA (Izmailov 2018),
LAWA / checkpoint averaging, EMA in diffusion training, post-hoc EMA (Karras 2024, arXiv
2312.02696), model soups, checkpoint merging vs EMA (arXiv 2404.02241); Adam bias correction and
warm-up (Liu 2019 RAdam, Ma & Yarats), catapult phase (Lewkowycz 2020), edge of stability (Cohen
2021, and the Adam variant); musubi-tuner code for EMA / checkpoint averaging support; ai-toolkit
and SimpleTuner EMA options. Deliverables: (1) evidence and magnitude of fluctuation at batch 1;
(2) averaging evidence for fine-tuning/LoRA specifically; (3) early-transient step scales vs our
1000 steps; (4) trainer support read from code; (5) predictions and a discriminating test.
Siblings: w2 owns captions/trigger; w3 owns LoRA capacity and breaking; w4 owns grokking and
memorisation; w5 owns timesteps/CFG; w6 owns practitioner reports.

**w2-caption-shortcuts-trigger** (round 1, sonnet) — mechanism 3: conditioning shortcuts and
explaining away. Scope: DreamBooth (rare token, prior preservation), textual inversion, Custom
Diffusion, style-LoRA papers on caption detail and trigger binding (e.g. ConsisLoRA, B-LoRA,
StyleDrop), concept leakage / attribute binding, caption dropout in trainers, shortcut learning
(Geirhos 2020) as the general frame, any study of detailed vs sparse captions in fine-tuning.
Deliverables: (1) evidence that detailed captions dilute or shift what a fixed token learns;
(2) evidence on caption dropout as a fix; (3) prediction for r02 (full) vs r08 (terse);
(4) discriminating test. Siblings: as above.

**w3-lora-capacity-and-breaking** (round 1, sonnet) — mechanisms 4 and 7. Scope: "LoRA Learns Less
and Forgets Less" (Biderman 2024), rsLoRA, LoRA+, LoRA vs full fine-tune intruder dimensions,
alpha/rank scaling and effective LR, weight decay on adapters; small-dataset diffusion
fine-tuning failure modes (DreamBooth overfitting / language drift, colour or contrast collapse,
LR thresholds), T-LoRA (single-image overfitting at noisy timesteps). Deliverables: (1) why LoRA
resists collapse and when it does not; (2) LR / rank thresholds for breaking; (3) reading of r07's
dark collapse then recovery; (4) predictions and test (e.g. rank 64 vs 32 at fixed LR).
Siblings: as above.

**w4-nonmonotonic-memorisation** (round 1, sonnet) — mechanism 5. Scope: grokking (Power 2022;
Liu et al. omnigrok and weight norm), epoch-wise double descent (Nakkiran 2019), diffusion
memorisation vs generalisation (Favero et al. arXiv 2505.16959; Pham et al. 2505.21777;
Kadkhodaie et al. 2024; Somepalli 2023; arXiv 2605.06077), and any evidence in fine-tuning or
small-dataset settings. Deliverables: (1) what each predicts in step and dataset-size terms;
(2) whether any applies to a 225-image LoRA at 1000-10,000 steps; (3) prediction for the late
anchor-prompt drift; (4) discriminating test. Siblings: as above.

**w5-timestep-cfg-prior** (round 1, sonnet) — mechanism 6. Scope: Style-Friendly SNR sampler
(arXiv 2411.14793), SD3 logit-normal sampling (Esser 2024), P2 weighting (Choi 2022), timestep
roles in style/content (K-LoRA, B-LoRA blocks, InstantStyle), CFG with adapter on the
conditional branch only, why flow-matching loss is flat and uninformative; musubi-tuner's
available timestep-sampling options for Ideogram 4, read from code. Deliverables: (1) which noise
levels carry style, with the disagreement named; (2) what our default sampling spends on them;
(3) CFG amplification prediction; (4) discriminating test (e.g. style-friendly sampling arm, or
per-sigma LoRA ablation at inference). Siblings: as above.

**w6-practitioner-reports** (round 1, sonnet) — the unconventional/practice lane: documented
practitioner and LLM-fine-tuning analogues of "effect peaks then fades". Scope: trainer docs and
issue trackers (kohya sd-scripts, ai-toolkit, SimpleTuner, OneTrainer, musubi), write-ups on
choosing LoRA checkpoints, LoRA "getting weaker with more training", seed-to-seed variance between
identical LoRA runs; LLM fine-tuning analogues (e.g. spurious forgetting, format learned early
then diluted). Deliverables: (1) reports of peak-then-fade with settings, graded E4/E5;
(2) any measured seed-to-seed variance of identical runs; (3) what practitioners do about it.
Siblings: as above; papers belong to w1-w5 — cite them only when a practitioner source links one.

### Round 2

**l1-musubi-code-facts** (round 2, opus; gap conditions 1 and 4) — read verbatim from a shallow clone
of upstream musubi-tuner (staging `corpus/musubi-tuner`, commit f8a1b03, 2026-09-27, 339 .py files,
13 MB) the trainer facts that round 1 read only through summarising fetches or could not determine:
LoRA scale (alpha/rank), timestep-sampling options selectable for Ideogram 4, loss weighting,
optimizer defaults (weight decay, max_grad_norm), LR warmup/scheduler defaults, caption dropout,
in-training EMA, `lora_post_hoc_ema.py` usage on Ideogram 4 LoRA files, sample-generation guidance.
Siblings: w1-w6 (round 1) own the literature; this lane reads code only.

## Synthesis inputs

Staging findings/w1..w6, l1 (7 files, ~850 lines); staging verification.md. Inline synthesis (under the fork threshold).

## Confirmed assumptions

- Intensity `standard`, unattended: the operator named it in the invoking session (recorded there
  as an operator decision dated 2026-12-12). A reviewer may overturn it.
- The 5h quota window is absent from the sensor record and assumed clear; 7d at 9%.
- Destination rule 3 (the KB), shape `kb`; the invoking session named the same path.
- Round 2 is one local-corpus lane on opus (gap condition 4 relaunch rule); a shallow clone of the
  public trainer repo was placed in staging as its corpus by the orchestrator (no reading of it).
- Gates are decided without the operator: the threads-not-pulled turn reports, not asks; a
  mandatory-axis concern ships as DONE_WITH_CONCERNS; a fit check of REBALANCE FIRST lands in
  notes/_inbox/.
- No work item filed (rule 1, sub-agent run); dispatch lines go in § Record below.
- Relevant prior KB work: run 2026-12-08 (no outside report of isolated spikes or fading; exposure
  index) and practice notes on evaluating runs, LR and schedules, caption dropout and trigger
  phrases. This run extends them; it does not repeat them.

## Threads not pulled

- T1: lane w5, sub-question 6, gap condition 1 — Style-Friendly full text (per-sigma ablation, images per style) would firm the timestep arm's design.
- T2: lane w6, sub-question 1, gap condition 1 — unread practitioner sweep of many runs (403) might hold the only diffusion-LoRA seed/step variance data.
- T3: lane w2, sub-question 3, gap condition 3 — primary style-personalisation papers (StyleDrop, B-LoRA, ConsisLoRA) on caption detail were not opened.
- T4: lane w1, sub-question 1, gap condition 1 — post-hoc EMA full text for the EMA-length optimum; only an excerpt was read.
- T5: lane w3, sub-question 7, gap condition 4 — no controlled LR/rank threshold study for flow/DiT LoRA found; one generic search only.
- T6: lane w4, sub-question 5, gap condition 1 — few-shot fine-tuning "corruption stage" paper seen at abstract only; regime (LoRA or not) unknown.
- T7: lane w5, sub-question 6, gap condition 4 — no measurement of CFG amplification of a conditional-only adapter; likely answerable only by our own experiment.

## Parked

none

## Record

dispatch: research-lane sonnet medium — standard round 1 w1-optimizer-noise-averaging
dispatch: research-lane sonnet medium — standard round 1 w2-caption-shortcuts-trigger
dispatch: research-lane sonnet medium — standard round 1 w3-lora-capacity-and-breaking
dispatch: research-lane sonnet medium — standard round 1 w4-nonmonotonic-memorisation
dispatch: research-lane sonnet medium — standard round 1 w5-timestep-cfg-prior
dispatch: research-lane sonnet medium — standard round 1 w6-practitioner-reports
agent: research-lane a79a41e2cc1073219 round 1
agent: research-lane a9df96c68eff19e33 round 1
agent: research-lane ae3d1365bfdb158c7 round 1
agent: research-lane a4eaea0c04f3d6f4e round 1
agent: research-lane a169d5a39b980e149 round 1
agent: research-lane a7429395bfd79d500 round 1
dispatch: research-lane opus medium — round 2 gap 4 l1-musubi-code-facts
agent: research-lane a73471fa9ae9649d9 round 2
dispatch: research-verifier sonnet low — verify sample 12
agent: research-verifier ac0d89b023eb41473 round 1

## Ledger

- 2026-12-12 07:10Z — PLANNED: 6 lanes, standard, sonnet; 5h absent (assumed clear) / 7d 9%; recon 4 searches.
- 2026-12-12 07:10Z — LAUNCHED round 1: w1, w2, w3, w4, w5, w6.
- 2026-12-12 07:10Z — w4 DONE_WITH_CONCERNS (staging findings/w4-nonmonotonic-memorisation.md, ~135 lines, 11 sources, could-not-verify 5).
- 2026-12-12 07:11Z — w2 DONE_WITH_CONCERNS (staging findings/w2-caption-shortcuts-trigger.md, ~125 lines, 10 sources, confidence uncertain; lane reported 2 shell fetches outside its contract, supporting no claim).
- 2026-12-12 07:11Z — w1 DONE_WITH_CONCERNS (staging findings/w1-optimizer-noise-averaging.md, ~130 lines, 19 sources, could-not-verify 6).
- 2026-12-12 07:11Z — w5 DONE_WITH_CONCERNS (staging findings/w5-timestep-cfg-prior.md, ~125 lines, 10 sources, could-not-verify 7).
- 2026-12-12 07:11Z — w3 DONE_WITH_CONCERNS (staging findings/w3-lora-capacity-and-breaking.md, ~150 lines, 12 sources, could-not-verify 9).
- 2026-12-12 07:12Z — w6 DONE_WITH_CONCERNS (staging findings/w6-practitioner-reports.md, ~110 lines, 11 sources, could-not-verify 6 groups).
- 2026-12-12 07:12Z — SCANNED: 6 files, 0 hold, 0 flag.
- 2026-12-12 07:12Z — GAP GATE: conditions 1 and 4 (trainer facts read via summarising fetch or not determined: optimizer defaults, timestep options, caption dropout, EMA) → round 2: l1 (opus, local corpus). Threads not pulled: 7, listed above; unattended, not asked.
- 2026-12-12 07:12Z — LAUNCHED round 2: l1.
- 2026-12-12 07:18Z — l1 DONE (staging findings/l1-musubi-code-facts.md, 188 lines, 16 sources, could-not-verify 4).
- 2026-12-12 07:18Z — GAP GATE round 2: round cap (2) reached; remaining gaps go to threads not pulled.
- 2026-12-12 07:18Z — SCANNED: 7 files, 0 hold, 0 flag (pre-verify).
- 2026-12-12 07:20Z — VERIFIED: 14 sampled, TALLY 7/1/0/0/6 (supported/partial/contradicted/not_found/unreachable), demoted 6; gate PASS (header 13/1); sheet check 6 defects: opened-elsewhere at verification.md:22-26, :32 (Source cell names the local clone by short name). Security section clean.
- 2026-12-12 07:22Z — PLAN CHANGE: privacy fix in staging before landing — w2 named two third-party concept names (replaced by generic labels) and verification.md carried absolute scratchpad paths (replaced by <staging>/); prompt bug: the verifier prompt did not carry the privacy rule.
- 2026-12-12 07:22Z — SYNTHESIS DONE: 01-synthesis.md, sources.md. SCANNED: 10 files, 0 hold, 0 flag (pre-landing). Record copied to destination.
- 2026-12-12 07:23Z — FIT CHECK: FITS (models 2/12, practices 10/12, experiments 4/60, index ~24/60, 0 orphans, 0 broken links; all access patterns 1 hop). PROMOTED: 1 new note (practices/peak-then-fade.md), 4 edited (evaluating-runs, learning-rate-and-schedules, caption-dropout, models/ideogram-4); INDEX 2 rows; practices README 1 row; KB.md log. RUN DONE_WITH_CONCERNS (sheet-check defects 6; axes 4 and S1 at 1).
