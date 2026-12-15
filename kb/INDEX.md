# Index — image-model training knowledge base

Start here. Charter and rules: [KB.md](KB.md).

## Models and trainers
See [notes/models/README.md](notes/models/README.md).

- [Qwen-Image](notes/models/qwen-image.md): musubi-tuner full finetune, LR band, keys, memory
- [Ideogram 4](notes/models/ideogram-4.md): JSON caption schema and verifier, musubi LoRA gotchas, reference vs ComfyUI vs musubi inference, outside training evidence, memory/speed, pitfalls
- [Ideogram 4.6 Dev](notes/models/ideogram-4-6.md): single DiT, CFG-free 12 steps, reference editing + Snapback, same JSON captions; trainers (no musubi yet), official vs community recipe, training adapter, license

## Practices
See [notes/practices/README.md](notes/practices/README.md).

- [Learning rate and schedules](notes/practices/learning-rate-and-schedules.md)
- [Trigger words and phrases](notes/practices/trigger-words-and-phrases.md)
- [Captioning](notes/practices/captioning.md) (tags and structured JSON) · [Caption dropout](notes/practices/caption-dropout.md)
- [Comparing captioners](notes/practices/comparing-captioners.md) · [Measuring prompt leakage](notes/practices/measuring-prompt-leakage.md)
- [Evaluating runs](notes/practices/evaluating-runs.md) (CFG 1, checkpoints, seeds, prompting in the dataset's voice)
- [Memory and speed](notes/practices/memory-and-speed.md)
- [Dataset size and regularization](notes/practices/dataset-size-and-regularization.md)
- [Sample and training telemetry](notes/practices/sample-telemetry.md): which automatic metrics to test (paired deltas vs base), what to drop, training-side stats; none validated for checkpoint choice yet
- [Peak then fade](notes/practices/peak-then-fade.md): why style spikes then fades instead of breaking; fade vs copy vs break; mechanisms with cheap tests

## Experiments
See [notes/experiments/README.md](notes/experiments/README.md) (dated log, newest first). Latest:

- [2026-12-15 Sample telemetry Phase 2](notes/experiments/2026/2026-12-15-sample-telemetry-phase2.md): no single metric picks checkpoints; CSD kNN (CFG 7), face drift and saturation loss (CFG 1) track verdicts best (E2)
- [2026-12-15 Ideogram 4 LoRA series r11-r15](notes/experiments/2026/2026-12-15-ideogram4-lora-series-r11-r15.md): cosine minima repeatable; keeper 1.2e-4 / 4×400 / floor 1% / 1456 / step 1650 (E1)
- [2026-12-12 Ideogram 4 LoRA series r02-r10](notes/experiments/2026/2026-12-12-ideogram4-lora-series-r02-r10.md): prompt in the dataset's voice; best so far 2e-4 @1000, strength 0.75-1.0 (E2)
- [2026-12-07 Ideogram 4 LoRA r01](notes/experiments/2026/2026-12-07-ideogram4-lora-r01.md)
- [2026-12-07 Ideogram 4 caption prompt series, v1 → v3.2](notes/experiments/2026/2026-12-07-ideogram4-caption-prompt-series.md)
- [2026-12-07 Qwen-Image full-finetune series, 225-image set](notes/experiments/2026/2026-12-07-qwen-image-full-finetune-series.md)
- [2026-12-07 Qwen-Image full-finetune series, 7-image set](notes/experiments/2026/2026-12-07-qwen-image-small-set-full-finetune-series.md)

## Runs (research records)
Immutable source records under [runs/](runs/), one directory per run.

- [2026-12-15 Sample telemetry](runs/2026-12-15-sample-telemetry/01-synthesis.md) · no metric validated for picking style-LoRA checkpoints; shortlist of paired-vs-base metrics for a Phase 2 correlation; musubi has no val loss · well-supported (landscape), uncertain (which metrics track us) · 2026-12-15 · standard run
- [2026-12-15 Ideogram 4.6 Dev](runs/2026-12-15-ideogram-4-6/01-synthesis.md) · new model, not a drop-in: retrain (ai-toolkit/diffusers; musubi none), adapter A/B, edit for local fixes only · well-supported (what it is), uncertain (recipe) · 2026-12-15 · standard run
- [2026-12-15 EMA and timestep bias](runs/2026-12-15-ema-timestep-bias/01-synthesis.md) · EMA: no shown gain for diffusion style LoRAs, no-op at an LR minimum (ours); timestep bias: style-at-high-noise evidence contested, ai-toolkit's 'style' is a low-noise bias; one logsnr arm proposed · well-supported (EMA), contested (timesteps) · 2026-12-15 · standard run
- [2026-12-12 Style LoRA peak then fade](runs/2026-12-12-style-lora-peak-then-fade/01-synthesis.md) · why transfer spikes then fades: content-bound learning, batch-1 noise read through ~7x asymmetric CFG, bounded LoRA reach; musubi code facts · well-supported (frame, code), uncertain (cause of our spike) · 2026-12-12 · standard run
- [2026-12-08 Ideogram 4 LoRA community findings](runs/2026-12-08-ideogram4-lora-community-findings/01-synthesis.md) · outside settings (no outcomes), trainer defaults, reference vs ComfyUI vs musubi inference; 1.004 start is musubi's, not the reference's · well-supported (code), uncertain (settings) · 2026-12-08 · standard run
- [2026-12-07 small-dataset training sources](runs/2026-12-07-small-dataset-training-sources/00-brief.md) (operator's Qwen-Image run log + chatbot conversation)
