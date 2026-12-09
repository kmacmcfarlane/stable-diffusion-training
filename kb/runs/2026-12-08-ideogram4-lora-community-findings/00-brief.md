---
question: What have people found when training LoRAs or finetunes on Ideogram 4 (settings, captioning, trigger binding, inference-pipeline divergences, trainer defaults), compared with our own runs?
run: 2026-12-08-ideogram4-lora-community-findings
date: 2026-12-08
intensity: standard
shape: kb
destination: kb/runs/2026-12-08-ideogram4-lora-community-findings/ (rule 3, KB root kb/KB.md with kind research-kb; also named by the invoking session)
staging: <session scratchpad>/research/2026-12-08-ideogram4-lora-community-findings/   # session-scoped; written as a placeholder because this repo is public
status: DONE_WITH_CONCERNS
item: none — sub-agent run (intensity-and-routing.md § The work item, rule 1); the invoking session's item training-knowledge-base-best-practices-f-1668 is its owner's to record on
---
# 00 — Research brief: outside experience training Ideogram 4 LoRAs

Written 2026-12-08 by a sub-agent research orchestrator dispatched from the operator's working
session. This file is the canonical brief and the rehydration point.

## Question and decision

What have people actually found when training LoRAs or finetunes on **Ideogram 4** (open
weights, released 2026-06-03; FP8 DiT with separate conditional and unconditional DiTs,
Qwen3-VL 8B text encoder, Flux2 VAE, JSON-caption schema)?

1. Settings that worked or failed for style LoRAs on small datasets (~100-300 images): LR,
   steps, rank/alpha, optimiser, scheduler, resolution, batch size.
2. Captioning: JSON schema use, trigger word vs trigger phrase, where the trigger goes, full vs
   terse captions, style fields fixed vs per image.
3. Reports of style failing to bind to the trigger, appearing only at isolated checkpoints, or
   fading with more training, and what fixed it (higher LR/rank, longer training, training the
   unconditional DiT, text-encoder training).
4. Inference-pipeline divergences, ComfyUI vs the reference: ComfyUI's Qwen3-VL path taps the
   last layer after the final norm; ComfyUI's first sigma is ~0.9999 instead of 1.004; ComfyUI
   decodes with the VAE's BN stats instead of Ideogram's LATENT_SHIFT/SCALE; LoRA bypass vs
   merge on FP8; model-drawn "Image blocked by safety filter" cards. Has anyone else reported or
   fixed these?
5. Trainers and their Ideogram 4 defaults: musubi-tuner, ostris ai-toolkit, SimpleTuner,
   diffusers, OneTrainer, kohya.

**Decision it feeds:** choosing the next LoRA experiment (r08) after r07. A correct answer lets
the operator pick r08's settings with outside evidence graded beside our own. Cost of not
answering: r08 is chosen from our results alone, possibly repeating a known failure.

Grading rule (from the KB charter): every outside claim carries E3 reproducible, E4 reported,
E5 talk or G general, and is marked as agreeing with, contradicting, or new relative to our E2
results. An outside claim never overrides ours; it can only suggest an experiment.

## Operator situation

- Trainer: musubi-tuner on a single 96 GB workstation GPU (RTX PRO 6000 class); inference in
  ComfyUI, with a reference-correct local patch set.
- Our results so far, grade **E2** (ours, agent-judged on reference-correct ComfyUI):
  - rank 32, AdamW8bit, 1024 px, a 225-image painted visionary-art style set; a trigger phrase
    in the style fields plus a trigger word with a period at the start of the
    high-level description.
  - Constant LR 1e-4 and 2e-4: mostly weak style on transfer subjects. The one strong spike was
    2e-4 at step 1000 alone; its neighbouring checkpoints were plain.
  - Terse captions bind the style to the phrase; full captions leak style into prompts without
    it. The bare trigger word carries nothing.
  - Cosine decay settles into plain output.
  - CFG 1 breaks subjects in a seed-dependent way, in both pipelines.
  - The three ComfyUI divergences in sub-question 4 were found and patched locally.
  - r07 (terse captions, constant 4e-4, 3000 steps) is training now.
- Prior work in this repo: a 2026-12-05 sidecar note on community captioning (captioners,
  ai-toolkit's Ideogram 4 captioner, caption practice) — lanes need not redo captioner surveys.

## Scope

In: Ideogram 4 (the 2026-06 open-weight release and its fp8 repacks/GGUFs) LoRA, LoKr and full
finetune training; ComfyUI and the reference inference code; 2026-06-03 to 2026-12-08.
Out: Ideogram's closed API models (v1-v3, hosted 4.0 except its hosted LoRA trainer's
documented defaults), captioner model comparisons (prior work), NSFW LoRAs (skipped entirely),
non-Ideogram models except where marked G.

## Sub-questions

1. Small-dataset style LoRA settings (LR, steps, rank/alpha, optimiser, scheduler, resolution,
   batch) with their reported outcomes. Evidence: published training configs/metadata (E3),
   write-ups stating settings and results (E4).
2. Captioning and trigger practice for Ideogram 4 LoRAs. Evidence: published dataset captions or
   caption code (E3), guides (E4/E5).
3. Trigger-binding failures, isolated-checkpoint spikes, fading style; and fixes (LR/rank, steps,
   unconditional-DiT training, text-encoder training). Evidence: issues, model-card notes,
   threads.
4. The five inference divergences: reported or fixed anywhere? Evidence: primary — ComfyUI and
   ideogram-oss/ideogram4 source, issues and PRs; custom-node repos.
5. Trainer support and Ideogram 4 defaults per trainer. Evidence: primary — the trainers' code
   and example configs at a stated commit.

## Criteria

Universal axes (research-criteria.md):

| # | Axis | Mandatory |
|---|---|---|
| 1 | Coverage | yes |
| 2 | Grounding | yes |
| 3 | Citation fidelity | yes |
| 4 | Source quality | yes |
| 5 | Recency | yes |
| 6 | Triangulation | no |
| 7 | Disagreement handling | no |
| 8 | Calibration | yes |
| 9 | Implicit requirements | yes |
| 10 | Synthesis | yes |
| 11 | Actionability | no |
| 12 | Efficiency | no |

Negative marks: a fabricated source or number; agent-addressed imperative text in a findings
file; a scan-floor HOLD.

Subject-specific axes added for this run:

| # | Axis | Met (2) looks like | Mandatory |
|---|---|---|---|
| S1 | **Version pinned** | every trainer default or code-behaviour claim names the repo, file and commit or date read | yes |
| S2 | **Code over README** | defaults and behaviours are read from source or example configs, not paraphrased from a README or model card | yes |
| S3 | **Settings completeness** | each outside training result states LR, steps, rank/alpha, optimiser, dataset size and outcome as far as the source gives them, and names the missing fields | yes |
| S4 | **Grade and relation** | every claim carries E3/E4/E5/G and agrees / contradicts / new vs our E2 results; borrowed findings from other models marked G | yes |
| S5 | **Model specificity** | the claim is about Ideogram 4 (not Flux, Qwen-Image or hosted Ideogram) unless marked G | no |
| S6 | **Publishable** | nothing in a findings file breaks the KB privacy rules: no artist, illustrator, studio or franchise names (including in URLs), no forum usernames in prose, no NSFW material, no personal data | yes |

## Intensity, quota and routing

Cost line as printed: `Intensity: standard — ~4 lanes on sonnet, ≤2 rounds, ~5-8× a chat turn,
~15-30 min; 5h window not reported (assumed clear), 7d at 5%.`

Quota reading: invoking session's sensor record, 2026-12-09T04:07Z: seven_day 5%; five_hour
absent (assumed clear, recorded).

Profiles rows used: `research-lane` sonnet / medium (every lane); `research-verifier` sonnet /
low (sample 12). No step-down, no fallback.

Search budget: ≤60 for the run; 3 used in recon. Per-lane hints: w1 ≈12, w2 ≈12, w3 ≈10,
w4 ≈14; ≈9 held for a round 2.

Asked: not asked — the invoking prompt cites an operator decision recorded under the operator's
name (the invoking session's ledger, "approved a STANDARD-intensity research run", 2026-12-08),
read and confirmed by this orchestrator.

Tools: poppler present (pdftotext, pdfinfo, pdftoppm).

## Lanes

### Round 1

**w1-trainer-code** (round 1, sonnet) — Ideogram 4 support and defaults in the trainers, from
their code. Scope: kohya-ss/musubi-tuner, ostris/ai-toolkit, bghira/SimpleTuner,
huggingface/diffusers (training examples), Nerogar/OneTrainer, kohya-ss/sd-scripts; hosted
trainers' documented defaults (fal, Replicate) as secondary. Deliverables: (1) per-trainer table
of Ideogram 4 support, default LR, rank/alpha, optimiser, scheduler, timestep sampling/shift,
resolution, which DiT(s) are trained, text-encoder training, with file and commit; (2) trainer
issues and discussions reporting training outcomes, failures or fixes on Ideogram 4 (weak style,
non-binding trigger, fading, FP8 base quality, uncond DiT); (3) whether any trainer trains the
unconditional DiT or the text encoder, and what users report. Siblings: w2 owns ComfyUI and
ideogram-oss inference code; w3 owns published LoRAs' metadata; w4 owns write-ups and forums.

**w2-inference-divergence** (round 1, sonnet) — the five ComfyUI-vs-reference divergences.
Scope: Comfy-Org/ComfyUI (Ideogram 4 support, its text-encoder, sampling and VAE code, issues and
PRs since 2026-06-03), ideogram-oss/ideogram4 (reference pipeline, issues), custom-node repos
for Ideogram 4, the musubi-tuner inference script. Deliverables: (1) for each divergence, what
the reference does vs ComfyUI, with file and commit, and any issue/PR/node that reports or fixes
it; (2) LoRA application on FP8 in ComfyUI (merge vs bypass/hook) and reports of LoRA results
differing between trainer sampling and ComfyUI; (3) reports of model-drawn safety-filter cards
and their triggers or fixes. Siblings: w1 owns trainer code; w3 published LoRAs; w4 write-ups.

**w3-published-loras** (round 1, sonnet) — published Ideogram 4 LoRAs with training metadata.
Scope: Hugging Face model repos tagged or named for Ideogram 4 (read safetensors header
metadata via the HTTP range API or the repo's config/yaml/toml and README training sections,
and sample captions where the dataset is public), Civitai listings and community mirrors.
Deliverables: (1) a table of ≥8 style or concept LoRAs: network type, rank/alpha, LR, steps,
optimiser, scheduler, resolution, dataset size, caption style, trigger, trainer, result notes;
(2) patterns across them vs our E2 results; (3) any card that reports failed attempts. Exclude
any LoRA whose name or URL names a real artist, illustrator, studio or franchise (count them,
cite none), and all NSFW LoRAs. Siblings: w1 trainer code; w2 inference; w4 write-ups.

**w4-writeups-forums** (round 1, sonnet) — write-ups, articles, Reddit and forum threads on
training Ideogram 4. Scope: blog and newsletter guides, r/StableDiffusion and similar threads,
Hugging Face discussions not attached to a single LoRA, GitHub discussions not in trainer repos,
Hacker News. Deliverables: (1) reported settings and outcomes for style LoRAs (sub-questions
1-3), each graded; (2) captioning and trigger advice specific to Ideogram 4 training
(sub-question 2), not captioner model comparisons; (3) any report of the inference divergences
or safety cards (flag to w2's territory in one line). Siblings: w1 trainer code; w2 inference
code; w3 published LoRA metadata.

### Round 2

**w5-sigma-origin** (round 2, opus; gap condition 4) — settle where the first-sigma value 1.004
comes from and how ComfyUI's two-model guider combines the DiTs. Scope: the ideogram-oss/ideogram4
tree (every inference and sampler-config file, listed through the git trees API and read raw),
musubi-tuner's Ideogram 4 sampler/generator and the change that introduced its initial-sigma
default, ComfyUI's DualModelGuider and the Ideogram 4 node code. Read first: w2's findings.
Deliverables: (1) every occurrence of 1.004 / initial sigma / t below zero in the reference, or a
complete listing showing none; (2) the musubi commit or PR and stated rationale for its default;
(3) the guider's CFG formula and any per-step guidance schedule. Siblings: w6 owns published
LoRA configs; round-1 lanes are read-only inputs.

**w6-recipe-configs** (round 2, sonnet; gap condition 1) — lift published Ideogram 4 recipes from
README text to their config files. Scope: example job configs and training-arg logs linked from
the round-1 LoRA repos, ai-toolkit and SimpleTuner Ideogram 4 example configs (corrected paths via
the git trees API), the diffusers Ideogram 4 LoRA README. Read first: w1 and w3 findings.
Deliverables: (1) per config: LR, steps, rank/alpha, optimiser, scheduler, resolution, batch,
caption handling, trigger handling, file and commit; (2) which round-1 README numbers the configs
confirm or change. Siblings: w5 owns sigma and guider code.

## Confirmed assumptions

- Intensity `standard`: the invoking prompt cites the operator's recorded approval in the
  invoking session's ledger (2026-12-08); read and confirmed. A reviewer may overturn.
- Five-hour quota window absent from the sensor record: assumed clear.
- Destination: this KB (rule 3), shape `kb`; run record under `runs/`, promotion into
  `notes/models/ideogram-4.md` and relevant practice notes per the fit check.
- Work item: this run is a sub-agent's, so it records in § Record (rule 1) and neither files
  nor closes an item; the named item stays its owner's.
- Privacy: the repo is public; lanes exclude artist/studio/franchise-named LoRAs and NSFW
  material, and the brief carries no absolute paths.
- Threads not pulled are reported, not asked (non-interactive run).
- Lanes are four, not three: the operator's code/issues lane is split into trainer code (w1) and
  inference code (w2), since sub-questions 4 and 5 each need primary-source reading.

## Threads not pulled

- T1: lane w4, sub-questions 1-3, gap condition 3 — forum threads (Reddit) are the main place user outcome reports would sit; the fetch tool refuses the domain, so it needs a host-side fetch or operator-pasted threads.
- T2: lane w3, sub-question 1, gap condition 1 — safetensors header metadata of published LoRAs would lift settings to E3; web lanes cannot send Range requests.
- T3: lane w3, sub-question 1, gap condition 3 — Civitai beyond one query's first page is unseen.
- T4: lane w2, sub-question 4, gap condition 4 — whether ComfyUI's BN running stats equal Ideogram's latent shift/scale constants numerically; a local tensor comparison on the checkpoint would settle it.
- T5: lane w1, sub-question 3, gap condition 3 — trainer Discussions boards (musubi, ai-toolkit) were not searchable.
- T6: lane w5, sub-question 4, gap condition 4 — whether the stock CFG-override node reaches the two-model guider, to reproduce the reference's late guidance drop; a local ComfyUI run would settle it.
- T7: lane w6, sub-question 1, gap condition 1 — a published style LoRA's tensorboard event log holds its args and loss; needs a local parser.

## Parked

none

## Record

dispatch: research-lane sonnet medium — standard round 1 w1-trainer-code
dispatch: research-lane sonnet medium — standard round 1 w2-inference-divergence
dispatch: research-lane sonnet medium — standard round 1 w3-published-loras
dispatch: research-lane sonnet medium — standard round 1 w4-writeups-forums
agent: research-lane a619e16c94e7dc582 round 1
agent: research-lane a012d145dadac8e9d round 1
agent: research-lane a920fbfb13fa2ceb0 round 1
agent: research-lane a48cf0fed9b666523 round 1
dispatch: research-lane opus medium — round 2 gap 4 w5-sigma-origin
dispatch: research-lane sonnet medium — standard round 2 gap 1 w6-recipe-configs
agent: research-lane a80c90f1d878d02c3 round 2
agent: research-lane a6a7eb76cd5833478 round 2
dispatch: research-verifier sonnet low — verify sample 12
agent: research-verifier a7028e1602ce17669 round 1

## Ledger

- 2026-12-09 04:08Z — PLANNED: 4 lanes, standard, sonnet; 5h absent (assumed clear) / 7d 5%.
- 2026-12-09 04:12Z — LAUNCHED round 1: w1, w2, w3, w4.
- 2026-12-09 04:15Z — w4 DONE_WITH_CONCERNS (staging findings/w4-writeups-forums.md, 91 lines, 11 sources, could-not-verify 6; reddit.com unreachable by fetch).
- 2026-12-09 04:18Z — w1 DONE_WITH_CONCERNS (staging findings/w1-trainer-code.md, ~150 lines, 27 sources, could-not-verify 7; one curl call outside the web-lane rule, no claim rests on it per the lane).
- 2026-12-09 04:19Z — w3 DONE_WITH_CONCERNS (staging findings/w3-published-loras.md, ~150 lines, 24 sources, could-not-verify 8; TOOL GAPS: safetensors header Range reads unavailable to web lanes).
- 2026-12-09 04:26Z — w2 DONE_WITH_CONCERNS (staging findings/w2-inference-divergence.md, ~150 lines, 33 sources, could-not-verify 8; one curl call outside the web-lane rule, re-confirmed by fetch per the lane).
- 2026-12-09 04:28Z — SCANNED (round 1): 4 files, 0 hold, 1 flag (w2-inference-divergence.md:38 special-token).
- 2026-12-09 04:29Z — GAP GATE: conditions 4 (w2 could not determine a reference-wide sigma search; bears on E2 attribution) and 1 (published recipes rest on README text) → round 2: w5 (opus), w6 (sonnet). Threads not pulled: 5, listed above; reported, not asked (non-interactive).
- 2026-12-09 04:31Z — LAUNCHED round 2: w5 (opus), w6.
- 2026-12-09 04:35Z — w6 DONE (staging findings/w6-recipe-configs.md, ~110 lines, 19 sources, could-not-verify 7).
- 2026-12-09 04:40Z — w5 DONE (staging findings/w5-sigma-origin.md, 195 lines, 27 sources, could-not-verify 5).
- 2026-12-09 04:41Z — GAP GATE (round 2): round cap reached; no further round. Threads not pulled: 7 total, listed above.
- 2026-12-09 04:41Z — SCANNED (pre-verify): 6 files, 0 hold, 1 flag (w2-inference-divergence.md:38 special-token).
- 2026-12-09 04:52Z — VERIFIED: TALLY sampled 15, supported 11, partial 2, contradicted 0, not_found 0, unreachable 2 (sheet-check demoted 2: opened-elsewhere at verification.md:24, :34); gate CONCERNS (S6 at 0; axes 1, 9, S1 at 1); security clean, flag w2:38 benign mention.
- 2026-12-09 04:55Z — PLAN CHANGE: privacy fix (prompt bug: lane prompts banned forum usernames but not repo-owner handles in prose). Orchestrator replaced one franchise name, one listing name, a person-named dataset URL and account handles in prose with neutral descriptions, by fixed-string script: w2 4 lines, w3 21, w4 4, w6 16, verification.md 1; URLs in Sources kept. Rescan clean of HOLD.
- 2026-12-09 05:05Z — SYNTHESIS DONE: 01-synthesis.md, sources.md (152 source lines). SCANNED (pre-land, whole record): 9 files, 0 hold, 1 flag (w2:38, adjudicated benign).
- 2026-12-09 05:10Z — FIT CHECK: FITS (models 2/12, practices 9/12, experiments 2026 4/60, index rows ~22/60, 0 orphans, all access patterns ≤2 hops). PROMOTED: 4 notes edited (models/ideogram-4, practices/evaluating-runs, learning-rate-and-schedules, trigger-words-and-phrases); INDEX run row and model row updated; KB.md fit-check line. RUN DONE_WITH_CONCERNS (verifier gate CONCERNS on S6, fixed before synthesis and not re-scored; sheet check 2 defects).
