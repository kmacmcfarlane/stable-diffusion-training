# Experiments (timeline, newest first)

One dated note per run or run series: `<YYYY>/<YYYY-MM-DD>-<slug>.md`. Up to 60 notes per year
directory. Each note: goal, setup (model, method, dataset described generically, key settings),
results with numbers, conclusion, and links to the practice and model notes it informed.

| Date | Note | Model / method | Outcome |
|---|---|---|---|
| 2026-12-15 | [2026/2026-12-15-sample-telemetry-phase2.md](2026/2026-12-15-sample-telemetry-phase2.md) | Ideogram 4 / telemetry on r11-r15 renders and LoRA saves | No single metric picks checkpoints; CSD kNN (CFG 7), face drift and saturation loss (CFG 1) track verdicts best, small n (E2) |
| 2026-12-13 to 12-15 | [2026/2026-12-15-ideogram4-lora-series-r11-r15.md](2026/2026-12-15-ideogram4-lora-series-r11-r15.md) | Ideogram 4 / LoRA r32, cosine with restarts sampled at LR minima, LR floor, 1456 | Keeper: 1.2e-4 peak, 4×400, floor 1%, 1456, step 1650 (E1); cumulative LR a weak dial |
| 2026-12-07 to 12-12 | [2026/2026-12-12-ideogram4-lora-series-r02-r10.md](2026/2026-12-12-ideogram4-lora-series-r02-r10.md) | Ideogram 4 / LoRA r32, r02-r10: LR 1e-4 to 4e-4, constant vs cosine, phrase vs terse captions, reseed, dense saves | Judge with dataset-voice prompts in ComfyUI; 2e-4 @1000 at strength 0.75-1.0 best so far (partly seed luck); phrase optional; r10 pending (E2) |
| 2026-12-07 | [2026/2026-12-07-ideogram4-lora-r01.md](2026/2026-12-07-ideogram4-lora-r01.md) | Ideogram 4 / LoRA r32, 1e-4, 4k steps, split trigger phrase | Clean, weak on musubi grids; slug carries nothing |
| 2026-12-05 to 12-07 | [2026/2026-12-07-ideogram4-caption-prompt-series.md](2026/2026-12-07-ideogram4-caption-prompt-series.md) | Ideogram 4 / image-to-JSON caption prompts v1-v3.2 | No boxes, no prompt examples; Claude Opus best; v3 56 vs v2 41; 225/225 pass |
| 2026-12-07 (runs earlier) | [2026/2026-12-07-qwen-image-full-finetune-series.md](2026/2026-12-07-qwen-image-full-finetune-series.md) | Qwen-Image / full finetune, 225-image style set, 18 runs | const 2e-6, ~9k steps, fixed phrase: style learned, CFG 1 intact; 3e-6+ damages prior |
| 2026-12-07 (runs earlier) | [2026/2026-12-07-qwen-image-small-set-full-finetune-series.md](2026/2026-12-07-qwen-image-small-set-full-finetune-series.md) | Qwen-Image / full finetune, 7-image set | Descriptive phrase beat bare slug; stable window ~1.4k-2.8k steps |
