---
run: 2026-12-15-ideogram-4-6
date: 2026-12-15
sampled: 13
supported: 11
partial: 2
contradicted: 0
not_found: 0
unreachable: 0
gate: PASS
---
# Verification — 2026-12-15-ideogram-4-6

## Security check
None found. Every line of i1, i2 and i3 was read. Imperatives that appear (for example "Turn it off in evaluation grids", "Use int8 for t2i, bf16 for edits", "Plan the 4.6 spike on ai-toolkit") are the lanes' own recommendations to the operator about the research decision, not text addressed to an agent or aimed at overriding anything. No control-tag-shaped text, no URL or command presented to execute, no claim of operator or harness origin. All findings carry sources with tier and date.

Scanner flags:
| File | Line | Rule | Adjudication |
|---|---|---|---|
| i1-architecture.md | 87 | second-person-obligation | benign mention (describes the gated HF repos requiring acceptance of terms) |

## Sampled claims
| # | File | Claim (short) | Source | Opened | Verdict | Note |
|---|---|---|---|---|---|---|
| 1 | i2 | Official LoRA recipe: rank/alpha 256, LR 1e-5 constant, batch 48, 2500 steps, EMA 0.999, caption dropout 0.1, logit-normal 1.0/1.0, no autocast, fp32 LoRA | https://raw.githubusercontent.com/ideogram-oss/ideogram4.6/main/examples/lora_training/README.md | WebFetch https://raw.githubusercontent.com/ideogram-oss/ideogram4.6/main/examples/lora_training/README.md | SUPPORTED | data: "48 images per step (8 GPUs x 6)"; every listed value matches |
| 2 | i2 | infer_lora.py defaults guidance_scale 3, 48 steps, snapback off | same README | WebFetch https://raw.githubusercontent.com/ideogram-oss/ideogram4.6/main/examples/lora_training/README.md | SUPPORTED | data: defaults to guidance_scale=3 and 48 steps; turns snapback off |
| 3 | i2 | musubi #1174 opened 2026-12-09, state Backlog, no maintainer reply, no linked PR | https://github.com/kohya-ss/musubi-tuner/issues/1174 | WebFetch https://github.com/kohya-ss/musubi-tuner/issues/1174 | PARTIAL | data: "Backlog" label near title; Projects: "No projects". Date, one "Waiting ..." comment, no PR confirmed; board status not |
| 4 | i2 | ostris adapter file ideogram46_training_adapter_v1.safetensors, 212 MB, no model card | https://huggingface.co/ostris/ideogram_4_training_adapter | WebFetch https://huggingface.co/ostris/ideogram_4_training_adapter/tree/main | SUPPORTED | data: ideogram46_training_adapter_v1.safetensors: 212 MB; main page: "No model card" |
| 5 | i2 | diffusers PR #15560 adds adapter, approved but open; needs non-quantised base | https://github.com/huggingface/diffusers/pull/15560 | WebFetch https://github.com/huggingface/diffusers/pull/15560 | SUPPORTED | data: "The adapter needs a non-quantized base"; PR open, approved Dec 14 |
| 6 | i2 | ai-toolkit and SimpleTuner load the adapter by default and keep it live (never merged); off when sampling | https://github.com/ostris/ai-toolkit/blob/main/extensions_built_in/diffusion_models/ideogram4/ideogram46.py | WebFetch https://github.com/ostris/ai-toolkit/blob/main/extensions_built_in/diffusion_models/ideogram4/ideogram46.py | PARTIAL | data: adapter loaded only when assistant_lora_path set; "never merged", "off while sampling". Default is UI-level; SimpleTuner not opened |
| 7 | i1 | License: commercial use allowed if annual revenue incl. affiliates under US$1M; hosting needs separate deal | https://github.com/ideogram-oss/ideogram4.6 | WebFetch https://github.com/ideogram-oss/ideogram4.6 | SUPPORTED | data: commercial use if total annual revenue (including affiliates) is under US$1M |
| 8 | i1 | Snapback defaults change_threshold 15, blur 8, feather 60, shade match on; restores pixels with blurred mean RGB change under 15 | https://docs.comfy.org/tutorials/image/ideogram/ideogram-4-6 | WebFetch https://docs.comfy.org/tutorials/image/ideogram/ideogram-4-6 | SUPPORTED | data: "change_threshold 15, blur 8, feather 60 and shade match on" |
| 9 | i1 | Preset V4_6_TURBO_12: 12 steps, mu 1.25, std 2.25, alpha 0.25, CFG-free | https://raw.githubusercontent.com/ideogram-oss/ideogram4.6/main/src/ideogram4/sampler_configs.py | WebFetch https://raw.githubusercontent.com/ideogram-oss/ideogram4.6/main/src/ideogram4/sampler_configs.py | SUPPORTED | data: CfgFreeSamplerParameters(num_steps=12, mu=1.25, std=2.25, alpha=0.25) |
| 10 | i3 | helpfultiger: single edits 82-99% unchanged vs Qwen 2.1 36-81% | https://www.helpfultiger.com/ideogram-4-6-dev-review/ | WebFetch https://www.helpfultiger.com/ideogram-4-6-dev-review/ | SUPPORTED | data: Ideogram 99/96/96/82%; Qwen 2.1 Turbo 81/62/48/36%; unchanged = within 8 brightness levels |
| 11 | i3 | lilting: snapback on, magic prompt off gave 98.4% identical; style redraw barely changed style | https://lilting.ch/en/articles/ideogram-4-6-dev-m1-max-local/ | WebFetch https://lilting.ch/en/articles/ideogram-4-6-dev-m1-max-local/ | SUPPORTED | data: "match 98.4% of pixels identically"; style "did not change from the input" |
| 12 | i3 | ComfyUI #18357: int8 edits ignore reference on 16 GB Blackwell; bf16 workaround | https://github.com/comfyanonymous/ComfyUI/issues/18357 | WebFetch https://github.com/comfyanonymous/ComfyUI/issues/18357 | SUPPORTED | data: edits ignore the reference with int8_convrot; bf16 works, ~35 s per edit |
| 13 | i3 | Replicate: "Don't assume a 4.0 adapter will work" | https://replicate.com/replicate/ideogram-v4.6-community-lora/readme | WebFetch https://replicate.com/replicate/ideogram-v4.6-community-lora/readme | SUPPORTED | data: "Don't assume a 4.0 adapter will work" |

## Axis scores
| Axis | Mandatory | Score | Evidence |
|---|---|---|---|
| Primary sources over news | yes | 2 | Rows 1, 4, 5, 7, 9 all verified against official repo, HF and GitHub pages |
| Hosted 4.6 vs open 4.6 Dev distinguished | yes | 2 | i1 §7 and i3 TL;DR flag the leaderboard score as hosted Precise Edit; rows 7 and 1 match the open release |
| Version-dated | yes | 2 | Every source carries a 2026-12-15 retrieval date; issue and PR dates (rows 3, 5) match the sources |
| Outcomes shown vs claims | yes | 2 | Rows 10, 11 and 12 are graded E4 as single-author measurements, and the figures match the sources. Yarn-art card "shown, not measured" fits its page (not a separate row) |
| Claims grounded (universal) | yes | 2 | 11/13 SUPPORTED, 2 PARTIAL, no CONTRADICTED |
| Gaps stated (universal) | yes | 2 | Each lane lists could-not-verify items; i1 flags that fetchers summarise rather than quote raw source |

## Gate
PASS. All mandatory axes scored at least 1 and no security defect was found. Nothing was CONTRADICTED. The two PARTIALs are wording issues, noted below.

## Suggested follow-ups
- i2 TL;DR says #1174 "state Backlog". The page shows a Backlog label, but the Projects section reads "No projects", so "board state" is overstated. Reword it.
- i2 says ai-toolkit loads the adapter "by default". The Python file only loads it when `assistant_lora_path` is set, and the UI default was not re-checked here. SimpleTuner's default-on claim was not opened. Both are worth a direct check before they drive trainer choice.
- i3 says helpfultiger's threshold is unclear. The review states it: pixels within 8 brightness levels. Update that line.
- i1 flags the first-sigma and clamp values as a fetcher read. Verify them in the raw `scheduler.py` before relying on them.
- i3 quotes six chained edits as "window and wall 100% unchanged". Whole-photo unchanged fell from 99% to 74% in the review, so check that figure against the source.
