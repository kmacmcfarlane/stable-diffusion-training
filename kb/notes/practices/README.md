# Practices (topic notes)

One note per practice topic, model-independent where possible, with per-model specifics
linked to `../models/`. Limit: 12 notes, then split into sub-areas.

| Note | What |
|---|---|
| [learning-rate-and-schedules.md](learning-rate-and-schedules.md) | Narrow LR band with a sharp edge; constant LR for discovery, warmup 1-2%, budget in steps; numbers on record |
| [trigger-words-and-phrases.md](trigger-words-and-phrases.md) | Slug + fixed descriptive phrase beats a bare slug; wording, placement, slug-only curriculum; trigger placement in JSON captions |
| [captioning.md](captioning.md) | Shared style prefix + terse content tags; VLM-paragraph clean-up rules; structured JSON lessons (no prompt examples, no boxes on abstract art, gist not inventories) |
| [comparing-captioners.md](comparing-captioners.md) | Field-by-field rating method; Claude Opus vs local VLMs on JSON captions |
| [measuring-prompt-leakage.md](measuring-prompt-leakage.md) | Ablation, neutral arm, canary phrase, stock-word gate (≥ 40%); v2 → v3.2 numbers |
| [caption-dropout.md](caption-dropout.md) | 0 while finding the LR band; ≤ 0.15 later; why it hurts CFG 1 |
| [evaluating-runs.md](evaluating-runs.md) | CFG 1 as the overfit indicator, step-0 samples, fixed seeds, checkpoint cadence, prompt types, prompting in the dataset's voice, strength sweeps, stop rule, naming |
| [memory-and-speed.md](memory-and-speed.md) | Memory/speed knobs (block swap, fused backward, bf16, FP8, gradient checkpointing); measured 24 GB and 96 GB examples incl. Ideogram 4 LoRA; checkpoint and cache disk use |
| [dataset-size-and-regularization.md](dataset-size-and-regularization.md) | Small vs ~225-image sets; when reg images help, how to make and mix them |
| [peak-then-fade.md](peak-then-fade.md) | Why a style LoRA peaks then fades instead of breaking; fade vs copy vs break; ranked mechanisms with cheap tests; sweep-reading rules |
| [sample-telemetry.md](sample-telemetry.md) | Automatic image and training metrics for style LoRAs: shortlist to test as paired deltas vs base, what to drop, training-side stats, licences; none validated yet |
