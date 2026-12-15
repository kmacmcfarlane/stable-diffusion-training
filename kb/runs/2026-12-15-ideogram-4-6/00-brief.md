---
run: 2026-12-15-ideogram-4-6
status: DONE
intensity: standard
staging: <scratchpad>/research/2026-12-15-ideogram-4-6
item: spike-evaluate-ideogram-4-6-dev-as-the-l-9f6f
---
# Brief: Ideogram 4.6 Dev — how it works, new techniques, and what it means for customisation and training

**Question.** What is Ideogram 4.6 Dev technically (architecture, distillation, guidance-free sampling, editing/reference conditioning, magic-prompt rewriter, snapback), what new techniques does it use relative to Ideogram 4, and how can it help the operator create and customise (style LoRAs, editing workflows, reference-based styling)?
**Decision it feeds.** Whether and how to move the psyart style-LoRA work from Ideogram 4 to 4.6 (trainer, data/caption format, evaluation), and which 4.6 capabilities to adopt in the operator's workflow.
**Operator situation.** Trained Ideogram 4 style LoRAs with musubi-tuner (no 4.6 support in musubi as of 2026-12-14); ComfyUI on a 96 GB GPU; downloading 4.6 int8 + bf16 (Comfy) and the diffusers repo. Operator composes in Ideogram, restyles/refines with a Qwen-Image fine-tune via img2img.
**Prior work.** kb/notes/models/ideogram-4.md; work item spike-evaluate-ideogram-4-6-dev-as-the-l-9f6f; ComfyUI 4.6 tutorial (12 steps euler, mu 1.25 std 2.25 alpha 0.25; magic-prompt LoRA on Qwen3-VL; Set Reference Multi Latent; Snapback).
**Sub-questions.** 1 Architecture and new techniques (model card, tech report/blog, diffusers/ComfyUI code). 2 Training ecosystem: official LoRA scripts, DiffSynth-Studio, ai-toolkit, SimpleTuner, musubi status; any published LoRA outcomes; edit LoRAs; caption format. 3 Customisation uses: editing with reference latents, style via references, LoRA + edit combinations, community experience and limits; license terms.
**Criteria.** Universal axes + subject-specific: primary sources (Ideogram docs/code/model card) over news; distinguish hosted 4.6 vs open 4.6 Dev; version-dated; outcomes shown vs claims.
**Lanes.** i1 architecture/techniques; i2 training ecosystem; i3 customisation workflows and limits.
## Ledger
- 2026-12-15T06:32:01Z LAUNCHED i1, i2, i3 (research-lane, sonnet)
- 2026-12-15T06:35:25Z i1 DONE_WITH_CONCERNS staging i1-architecture.md ~115 lines 15 sources; 5 could-not-verify
- 2026-12-15T06:35:47Z i3 DONE_WITH_CONCERNS staging i3-customisation.md ~135 lines 15 sources; 7 could-not-verify
- 2026-12-15T06:39:13Z i2 DONE staging i2-training.md ~200 lines 22 sources; 8 could-not-verify. All 3 lanes in. GAP GATE: none launched (gaps noted: adapter construction, raw code line refs) — threads not pulled reported to operator
- 2026-12-15T06:40:43Z SCANNED 0 hold 1 flag (i1:87 judged benign); VERIFIED gate PASS, 13 sampled 11/2/0/0/0
- 2026-12-15T06:40:47Z sheet check: TALLY sampled 13, supported 9, partial 2, contradicted 0, not_found 0, unreachable 2 (demoted 2: opened-elsewhere); gate PASS. dispatch: synthesis general-purpose opus
- 2026-12-15T06:46:42Z SYNTHESIS DONE; LANDED kb: run record + new model note notes/models/ideogram-4-6.md
