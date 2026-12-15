---
lane: w1-practice
run: 2026-12-15-sample-telemetry
date: 2026-12-15
sources: 17
confidence: well-supported
---
# w1-practice: what trainers and practitioners track or automate to pick LoRA checkpoints

## TL;DR
- No trainer in scope ships an automatic per-checkpoint metric summary of rendered images. Every tool does the same thing: periodic sample images at a fixed prompt and seed, plus a scalar loss curve. Checkpoint choice is by eye on fixed-seed grids. (well-supported; read from source/docs of 6 tools)
- Only SimpleTuner has a rendered-image metric hook: CLIP score (`clip/mean`, `clip/min`, `clip/max`). Its own docs say CLIP measures prompt alignment, not quality, is noisy per image, and "a model at 0.33 can outperform one at 0.36 in human evaluation". (E3, primary docs)
- Held-out validation loss with fixed noise and timesteps exists in kohya sd-scripts, SimpleTuner, OneTrainer and ai-toolkit (fixed sigmas 1.0/0.75/0.5/0.25). musubi-tuner (v0.3.6, the operator's trainer) has none: no validation code found in its trainer source. (E3, source read)
- Practitioners who write about it say loss is a weak proxy. They keep every checkpoint, render fixed prompts and seeds, and judge by eye. Loss is used mainly to spot divergence. (E4/E5, several independent write-ups agree)
- The one found community "auto-pick" tool (BRISQUE lowest wins, plus SSIM vs the base render) reports no validation against human raters. Treat as "proposed", not "validated". (E4, single source)
- Dashboard pattern worth copying: metric vs step with the human-picked checkpoint marked; one fixed prompt/seed set shown across steps via a step slider (W&B media panels). Musubi already logs trainer samples to W&B as `sample_<idx>`. (G/E3)
- Pipeline telemetry in the trainers is thin: ai-toolkit has an OOM flag and a `timer('validate')`; musubi has optional grad-norm logging. No tool does black/refusal/failed-image detection. Practitioners treat black images as a NaN/VAE-precision problem found by inspection. (E3 source, E5 community)
- Biggest gap: nobody automates image-side per-checkpoint metrics beside strength/CFG, nor correlation of metrics with human verdicts. That correlation (Phase 2 in the brief) is novel, not copyable.

## Findings

### 1. Tool table (deliverable 1)

Retrieved 2026-12-15. "Source read" means I opened the code or doc file named.

| Tool (version/date) | Validation / sample images | Validation loss | Metric hooks on renders | Logging backends | Source (tier) |
|---|---|---|---|---|---|
| **musubi-tuner** v0.3.6 (2026-09-27 release, main read) | `--sample_prompts`, `--sample_every_n_steps/epochs`, `--sample_at_first`; samples logged to W&B as `sample_<idx>` images (`trainer_base.py` ~L1080-1098) | None found. `grep` of `training/trainer_base.py`, `parser_common.py`, `docs/dataset_config.md` for "validation" returned nothing | None | `--log_with tensorboard\|wandb\|all`, `--wandb_run_name`; `loss/current`, `loss/average`, `loss/epoch`, `lr/*`; optional `--log_grad_metrics` -> `grad/norm`, `grad/mean_norm`, `grad/max` (pre-clip, small per-step GPU sync) | primary: raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/training/{trainer_base,parser_common}.py, docs/sampling_during_training.md |
| **kohya sd-scripts** (main, read 2026-12-15) | `--sample_prompts`, `--sample_every_n_steps/epochs`, `--sample_at_first`, `--sample_sampler` | Yes. `--validation_split` or `validation_split` per dataset subset (1.0 = whole subset); `--validate_every_n_steps/epochs`, `--max_validation_steps`, `--validation_seed`. Deterministic: same seed for noise and timestep each run. Logs `loss/validation/{step,epoch}_average` and `..._divergence` (PR #1903) | None | tensorboard, wandb | primary: docs/validation.md; train_network.py L930-950, L2296-2315; docs/train_README-ja.md |
| **SimpleTuner** v5.1.0 (2026-12-09) | `--validation_*` family: prompt library `--validation_prompt_library`, external script `--validation_external_script`, preview streaming to webhooks, adapter strength options | Yes, experimental. A dataset with `dataset_type: "eval"` (not trained on); `--eval_steps_interval`, `--eval_epoch_interval` (decimal), `--num_eval_images`; based on spacepxl "Demystifying SD fine-tuning". Full charting needs W&B, other trackers get only the mean | **CLIP score**: `"evaluation_type": "clip"`, model e.g. openai/clip-vit-large-patch14-336; logs `clip/mean`, `clip/min`, `clip/max`. `--eval_loss_disable` lets you run CLIP only | tensorboard, wandb; `--webhook_config` (Discord or custom) with `job_id` from `SIMPLETUNER_JOB_ID` | primary: documentation/evaluation/CLIP_SCORES.md, EVAL_LOSS.md, documentation/OPTIONS.md |
| **ai-toolkit** (ostris; main commit 2026-12-11) | `sample:` block, `sample_every`, sampler/guidance/steps; `save_every`, `max_step_saves_to_keep` (config examples, secondhand via search) | Yes, recent: `validation_config` with `validation_items` (image+prompt), `validate_every_n_steps` (default 10), `validation_sigmas` default [1.0, 0.75, 0.5, 0.25]; caches latents, prompt embeds and fixed noise once; logs `val/loss` = mean over sigmas | None | `use_wandb`, `log_every`, TensorBoard writer; `loss/*`, `learning_rate`; steps timed with `self.timer('validate')`; an `did_oom` flag skips the validation and logging for that step | primary: toolkit/config_modules.py L346-360; jobs/process/BaseSDTrainProcess.py L1581-1700, L2684-2810 |
| **OneTrainer** (wiki, undated) | "Sampling" wiki page (not opened) | Yes. Validation concept (held-out images, same concept), batch size 1, no bucketing, loss averaged per concept, separate TensorBoard graph per validation concept; suggests 5-10% held out, averaging over epochs for noise; advice "best checkpoint is just before validation loss starts rising" citing BFL studies | None found | TensorBoard | primary (wiki): github.com/Nerogar/OneTrainer/wiki/How-Validation-works. Timestep handling NOT described on the page |
| **diffusers LoRA examples** (scripts seen via mirrors, not main) | `--validation_prompt`, `--num_validation_images` (default 4), validation every N epochs; images logged as `wandb.Image` with prompt caption | None in the LoRA scripts seen | None | tensorboard, wandb | secondhand: HF-hosted mirrors of `train_dreambooth_lora*.py` via search; not verified against upstream main |

Notes on the table:
- musubi's lack of validation loss was found by grep, not by a "not supported" statement. Absence of evidence in code at the main commit; a branch or PR could differ. (E3 for the code state)
- OneTrainer wiki: I did not open its Sampling or Tools pages, so sampling-time metrics are "not checked".
- w2 owns the validity of CLIP/CSD/DINO etc.; w5 owns held-out loss mechanics and costs. Not repeated here.

### 2. What practitioners report helps, and what numbers miss (deliverable 2)

| Claim | Source (tier, date) | Grade |
|---|---|---|
| Fixed prompts and fixed seeds across saved checkpoints, judged by eye, is the working method. Loss "tells how training is going"; validation samples "tell whether the LoRA is any good". | LoRA Atelier training chapter, lora-atelier.vercel.app/learn/inside-the-training-run (community; opened only via search snippet, `secondhand`) | E5 |
| Total loss can keep falling while fine detail stalls or worsens. The author logs loss per timestep range (high/mid/low) in TensorBoard (`log_timestep_loss`) as "an extra reference" but still compares images at the same prompts and seeds. One run, "a possibility, not an established correlation". | civarchive.com/articles/37807 (community, opened 2026-12-15, dated 2026-11-01) | E4 |
| Fixed-noise validation loss gives a U-shaped curve; minimum is near "good likeness" at 2000 steps in one example, but mild over-training "could actually improve" the images, so the minimum is not necessarily the best-looking checkpoint. Author calls it "a ruler to measure progress". | github.com/spacepxl/demystifying-sd-finetuning (community/secondary, opened) | E4 |
| Choose the checkpoint just before validation loss turns up. | OneTrainer wiki (primary doc, but cites unnamed "BFL studies", unverified) | E4 |
| CLIP score does not track quality; individual scores noisy, "some poor-quality images score high"; needs ~5,000 prompts for meaning. | SimpleTuner CLIP_SCORES.md (primary doc) | E3 (for the trainer's own stated position) |
| "Low loss is not the be-all end-all." Loss curve of a Flux LoRA never flattened, epoch 6 still best by testing on a fixed prompt set, with a check that the LoRA still works outside the training set. | civitai.com/articles/6697; a Reddit comment (both via search snippets only) | E5 |
| Automatic selection by BRISQUE (lowest wins) and SSIM vs a no-LoRA control render, per epoch and per strength. Author calls it alpha and a "starting point". No validation against human raters is reported. | civarchive.com/articles/14941 (community, opened; published 2025-05-19) | E4 for "this exists", nothing for "this works" |
| Outside images: for LLM agent fine-tuning, lowest validation loss was usually epoch 1 and cost 2.1-6.7 points vs best task checkpoint; "validation criterion should match the goal". Different domain; only supporting. | arxiv 2607.04574, 2602.22107 (search snippets, not opened) | G |

What numbers miss, per these sources: loss lacks the visual failure modes (over-bake, copying, text damage); CLIP is prompt-alignment only; BRISQUE is unvalidated for stylised art. Disagreement: OneTrainer says stop at the loss minimum; spacepxl says slight over-training can look better. They differ on intent (generalisation vs likeness) and I see no data settling it. For a style LoRA where "overbaked" is a human verdict, the operator's own correlation is the arbiter.

Search limits: I found no Civitai or Reddit write-up of a numeric image-metric workflow beyond the BRISQUE analyzer. That is absence of evidence from ~12 searches, not evidence of absence.

### 3. Dashboard and per-checkpoint summary patterns (deliverable 3)

Patterns that exist in sources (not hypothetical):
1. **Metric against step, one line per run, tracker-native.** All trainers above. SimpleTuner `clip/min|mean|max` is the only "spread band" style: logging min and max beside the mean is cheap and shows noise. (primary docs)
2. **Fixed prompt/seed image panels across steps.** W&B media panels with a step slider: "How To Sample From a Generative AI Model During Training" (wandb.ai/capecape/stacking_tables, sprite model, community/secondary, seen in search snippet only). Diffusers and musubi both log `wandb.Image` per validation prompt. This is the closest to the operator's checkpoint-sampler grids and is already in W&B.
3. **W&B Tables for prompts × settings.** A DreamBooth journal report logs a table of images with prompt and guidance scale (wandb.ai/morgan/hf-dreambooth, snippet only). A W&B community post says older Table APIs did not stream per epoch (add rows, log once; "may be outdated"). Implication: a per-study table is better logged once at study end than per step.
4. **Per-timestep-range loss** (civarchive 37807) and **per-sigma validation** (ai-toolkit logs only the mean as `val/loss`; the per-sigma values are in the code but only the mean is logged: from reading L1700-1735). SimpleTuner's eval-loss doc says the W&B charting is the fuller view; other trackers get only the mean.
5. **Human-choice overlay** (not found in any tool). No tool marks the chosen checkpoint on curves; this would be the operator's own addition and is what lets thresholds be calibrated.

Pipeline telemetry practice found:
- Time per phase: ai-toolkit `self.timer('validate')`. Not exposed as a dashboard in what I read. (source)
- OOM handling: ai-toolkit skips logging when a step OOMs (`did_oom`). musubi `--log_grad_metrics` documents a per-step GPU sync cost. (source)
- Webhooks: SimpleTuner `--webhook_config` pushes training events (Discord or custom) with `job_id`; the closest thing to run-level pipeline telemetry. (primary doc)
- VRAM per job: no tool in scope logs peak VRAM as a metric (not found in the files grepped; W&B's own system metrics panel records GPU memory by default when used, which I did not verify here: not verified).
- Black/NaN images: guides on ComfyUI black output give causes (fp16 SDXL VAE overflow, wrong VAE, extreme CFG, 16-series GPUs, NaN latents) and inspection nodes (VAE Latent Inspector flags NaN/Inf; HALO Debug Pack Latent Debug node between sampler and VAE). No batch detector is described. A trivial pixel-max or variance check is my suggestion, not from a source. (community: dev.to, runaihome, comfy.icu snippets; E5)
- Safety-checker / refusal-card detection: diffusers `nsfw_content_detected` flag was not documented in what I fetched; a forum thread on all-black LoRA DreamBooth outputs blamed learning rate or Adam8bit, with disputed claims about the safety checker. (community, E5, snippet only). Refusal-card (a model's text card replacing an image) has no found prior art in trainer tooling.

### 4. Gaps: what nobody automates (deliverable 4)
Evidence = absence in the files and docs read, E3 for those tools; "not found" elsewhere.
- Per-image metrics on rendered samples with strength/CFG axes. SimpleTuner CLIP is the only hook and runs on trainer-side generation, not on external-UI renders.
- A per-checkpoint summary table joining loss, held-out loss and image metrics.
- Base-relative metrics (excess over the no-LoRA render at the same seed). The BRISQUE/SSIM analyzer is the only one using a base render, and only for SSIM.
- Overbaking, copying, face drift, text damage detectors: not present in any trainer.
- Correlating any metric with human verdicts: none of the tools or write-ups report it (the analyzer explicitly reports none).
- Failed/black/refusal image detection and per-job VRAM/time as dashboard series.
- LoRA weight statistics (delta norm, SVD per save): not in the trainers read; musubi logs only gradient norms (w5 covers).
- musubi-tuner held-out validation loss.

## Implications (ranked)
1. **Add the metric pass as a companion, not a selector.** The practice record says nobody trusts a single auto-selecting number; the only auto-picker has no human validation. Needs to be wrong: published human-agreement for specific metrics (w2-w4 lanes) overturning this.
2. **Log per-study summary to W&B as one Table plus a fixed prompt/seed image panel**, keyed by checkpoint step, with the operator's verdict as a column once recorded. This copies the W&B media-slider and Table patterns and is the missing "human-choice overlay". Wrong if W&B Table size or API limits bite at ~200 images (not verified here).
3. **Pipeline telemetry is cheap and unoccupied; build it.** Per-job wall time, peak VRAM, NaN/black/blank-image flag (pixel max/variance, plus fixed-seed base comparison), refusal-card flag. No prior art to copy, so expect to define it. Wrong if the checkpoint-sampler already records time/VRAM in sidecar JSON (not checked in this lane).
4. **Training-side: musubi supports `--log_grad_metrics` now; enable it** (small sync cost) and treat held-out loss as a custom addition (w5). The ai-toolkit design (cache fixed noise once, several sigmas, mean logged; log per-sigma too) and SimpleTuner's separate eval dataset are the templates. Wrong if the operator's verdicts show loss uncorrelated with "best" (likely, given the practitioner record), in which case the cost is not justified.
5. **Do not set thresholds from any trainer-doc numbers** (e.g. SimpleTuner CLIP 0.30-0.39 band). They concern prompt alignment on 5,000-prompt base-model runs, not style LoRAs.

## Could not verify
- OneTrainer Sampling and Tools wiki pages (not opened); OneTrainer validation timestep handling is undocumented on the page I read.
- ai-toolkit upstream docs on sample/save config: only secondhand config examples via search.
- diffusers upstream main scripts (only mirrors seen); the safety-checker `nsfw_content_detected` behaviour.
- LoRA Atelier, civitai 6697, the Reddit comment, W&B report pages and ComfyUI black-image guides: seen only as search-result summaries.
- That W&B logs peak GPU memory by default in these runs.
- The raw `OPTIONS.md` for SimpleTuner was grepped, not read end to end; its `--validation_steps` etc. was not confirmed by the grep (not found under that name).
- BFL studies cited by OneTrainer.

## Open questions
- Does the checkpoint-sampler sidecar JSON already hold wall time, VRAM, and the ComfyUI error status? (read the sampler repo.)
- What W&B Table / media panel limits apply on the self-hosted instance for ~200-image studies?
- Is there any group that compared BRISQUE or CLIP trends against human-chosen epochs for style LoRAs? (w2/w3 papers lane.)

## Sources
- <staging>/ (this lane's raw copies under scratchpad/w1raw, read only)
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/training/trainer_base.py · primary · 2026-12-15 · logging keys, sample logging, no validation
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/training/parser_common.py · primary · 2026-12-15 · log flags, grad metrics
- https://github.com/kohya-ss/musubi-tuner/blob/main/docs/dataset_config.md and docs/advanced_config.md · primary · 2026-12-15 · no validation options; log_with
- https://api.github.com/repos/kohya-ss/musubi-tuner/releases/latest · primary · 2026-12-15 · v0.3.6
- https://raw.githubusercontent.com/kohya-ss/sd-scripts/main/docs/validation.md · primary · 2026-12-15 · validation loss
- https://raw.githubusercontent.com/kohya-ss/sd-scripts/main/train_network.py · primary · 2026-12-15 · val log keys, options
- https://github.com/kohya-ss/sd-scripts/blob/main/docs/train_README-ja.md · primary · 2026-12-15 · sample options
- https://raw.githubusercontent.com/bghira/SimpleTuner/main/documentation/evaluation/EVAL_LOSS.md · primary · 2026-12-15
- https://github.com/bghira/SimpleTuner/blob/main/documentation/evaluation/CLIP_SCORES.md · primary · 2026-12-15
- https://raw.githubusercontent.com/bghira/SimpleTuner/main/documentation/OPTIONS.md · primary · 2026-12-15 · webhook, eval options
- https://api.github.com/repos/bghira/SimpleTuner/releases/latest · primary · v5.1.0, 2026-12-09
- https://raw.githubusercontent.com/ostris/ai-toolkit/main/toolkit/config_modules.py and jobs/process/BaseSDTrainProcess.py · primary · 2026-12-15
- https://github.com/Nerogar/OneTrainer/wiki/How-Validation-works · primary (wiki) · 2026-12-15
- https://github.com/spacepxl/demystifying-sd-finetuning · secondary · 2026-12-15 · fixed-noise validation loss
- https://civarchive.com/articles/37807/anima-loss-lora-analyzing-lora-training-results-with-timestep-loss · community · 2026-12-15
- https://civarchive.com/articles/14941/optimizing-lora-performance-introducing-alpha-versions-of-epoch-and-strength-analyzer-scri · community · 2026-12-15
