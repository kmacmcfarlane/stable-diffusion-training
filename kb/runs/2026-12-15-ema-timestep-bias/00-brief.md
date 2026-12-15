---
run: 2026-12-15-ema-timestep-bias
status: DONE
intensity: standard
staging: <scratchpad>/research/2026-12-15-ema-timestep-bias
item: none (operator-asked parallel research; recorded here)
---
# Brief: EMA and timestep bias for a style LoRA (Ideogram 4, musubi-tuner)

**Question.** Would (a) EMA of LoRA weights and (b) biasing training timesteps toward style-forming noise levels improve our Ideogram 4 style LoRA (cleaner landing checkpoints, less face/identity drift, less murky CFG 1, less over-fitting to one artist's look), and how do we do each with musubi-tuner?
**Decision it feeds.** Whether the next training plan adds EMA (in-training or post-hoc over saves) and/or a timestep option, and with which settings.
**Operator situation.** musubi-tuner on a 96 GB GPU; Ideogram 4 FP8 LoRA r32, AdamW8bit, batch 1, 1456 buckets, cosine with hard restarts + 1% floor (custom scheduler), saves every 50 steps; judged in ComfyUI at CFG 7→3. A how-to guide (ai-toolkit) uses EMA 0.99 and a content_or_style option (E5).
**Prior work.** kb/notes/practices/peak-then-fade.md (EMA/averaging as diagnostics; musubi post-hoc EMA script traps; timestep mechanism 3 contested), kb/notes/models/ideogram-4.md § musubi-tuner.
**Sub-questions.** 1 EMA: in-training vs post-hoc over checkpoints; decay choice vs save spacing; evidence for diffusion LoRAs (outcomes, not configs); musubi support and traps. 2 Timestep bias: what "style" vs "content" timestep sampling means in ai-toolkit/SimpleTuner/musubi; evidence that style lives at high vs low noise; musubi flags and Ideogram 4's resolution shift interplay.
**Criteria.** Universal axes (sourced, dated, primary over secondary, grades E3-E5/G) + subject-specific: evidence on diffusion/flow LoRAs (not LLMs), outcome shown (images/metrics) not just a config, applicable to musubi + Ideogram 4.
**Lanes.** e1 EMA (sub-q 1); e2 timestep bias (sub-q 2).
## Ledger
- 2026-12-15T06:32:01Z LAUNCHED e1, e2 (research-lane, sonnet)
- 2026-12-15T06:38:06Z e2 DONE_WITH_CONCERNS staging e2-timestep.md ~215 lines 16 sources; 9 could-not-verify
- 2026-12-15T06:39:41Z e1 DONE_WITH_CONCERNS staging e1-ema.md ~190 lines 22 sources; 7 could-not-verify. GAP GATE: none
- 2026-12-15T06:41:12Z SCANNED 0 hold 1 flag (e1:137 judged benign); VERIFIED gate PASS 15 sampled 13/2/0/0/0. dispatch: synthesis general-purpose opus
- 2026-12-15T06:46:04Z SYNTHESIS DONE; LANDED kb (8 note edits: peak-then-fade mechanism 3 + averaging + open + history; ideogram-4 timesteps + EMA traps + outside evidence + history)
