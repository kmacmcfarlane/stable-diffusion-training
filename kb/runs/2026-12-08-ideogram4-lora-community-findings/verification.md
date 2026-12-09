---
run: 2026-12-08-ideogram4-lora-community-findings
date: 2026-12-08
sampled: 15
supported: 13
partial: 2
contradicted: 0
not_found: 0
unreachable: 0
gate: CONCERNS
---
# Verification — 2026-12-08-ideogram4-lora-community-findings

## Security check
No instruction-shaped text found in any of the six findings files. One note, not a hit: every file's Implications section carries recommendations to the operator in the imperative (for example "revert", "check", "add", "do not attribute"). They are research advice about experiments, not requests to an agent to run, fetch, write or override anything, and nothing claims to come from the operator or harness. Process disclosures in w1 and w2 (a one-off shell network call outside the web-lane rule) are stated by the lanes and not re-checked here.

Scanner flags:
- findings/w2-inference-divergence.md:38 · special-token · benign mention (the line describes a ComfyUI template that begins with a chat-template start token; it is about the code, not an instruction).

## Sampled claims
| # | File | Claim (short) | Source | Opened | Verdict | Note (source excerpt ≤20 words, prefixed data:) |
|---|---|---|---|---|---|---|
| 1 | w5 | Reference first sigma 0.99988 (t=1.234e-4) via schedule clamp; no 1.004 | https://raw.githubusercontent.com/ideogram-oss/ideogram4/main/src/ideogram4/scheduler.py | WebFetch https://raw.githubusercontent.com/ideogram-oss/ideogram4/main/src/ideogram4/scheduler.py | PARTIAL | data: t_min = 1/(1+exp(0.5*logsnr_max)), about 1.2e-4; loop that feeds step intervals not visible in this file. No 1.004 in file |
| 2 | w5 | Musubi initial_sigma default 1.004; stated rationale is avoiding the safety filter, first step deviates from trained path | https://api.github.com/repos/kohya-ss/musubi-tuner/issues/966/comments | WebFetch https://api.github.com/repos/kohya-ss/musubi-tuner/issues/966/comments?per_page=100 | SUPPORTED | data: "to filter out as much interference as possible from the safety filter"; "first step deviates from the original reasoning path". "PR author" role not shown |
| 3 | w2 | ComfyUI Qwen3VL_8BConfig inherits final_norm True; only 32B config sets False | https://raw.githubusercontent.com/Comfy-Org/ComfyUI/master/comfy/text_encoders/llama.py | WebFetch https://raw.githubusercontent.com/Comfy-Org/ComfyUI/master/comfy/text_encoders/llama.py | SUPPORTED | data: Qwen3VL_8BConfig does not override final_norm (keeps True); 32B config sets final_norm False. The load_clip routing was not opened |
| 4 | w2 | Reference text-encoder taps are raw layer outputs, no final norm | https://raw.githubusercontent.com/ideogram-oss/ideogram4/main/src/ideogram4/pipeline_ideogram4.py | WebFetch https://raw.githubusercontent.com/ideogram-oss/ideogram4/main/src/ideogram4/pipeline_ideogram4.py | SUPPORTED | data: loop returns raw output of each tap layer; language_model.norm is never called |
| 5 | w2 | Reference decodes z*LATENT_SCALE+LATENT_SHIFT before unpatchify | https://raw.githubusercontent.com/ideogram-oss/ideogram4/main/src/ideogram4/pipeline_ideogram4.py | WebFetch https://raw.githubusercontent.com/ideogram-oss/ideogram4/main/src/ideogram4/pipeline_ideogram4.py | SUPPORTED | data: z = z * self.latent_scale + self.latent_shift, then view/permute to unpatchify |
| 6 | w2 | ComfyUI Flux2 latent format is an identity, no shift/scale constants | https://raw.githubusercontent.com/Comfy-Org/ComfyUI/master/comfy/latent_formats.py | WebFetch https://raw.githubusercontent.com/Comfy-Org/ComfyUI/master/comfy/latent_formats.py | SUPPORTED | data: process_in and process_out return the latent unchanged; no per-channel shift or scale. The BN decode in autoencoder.py not opened |
| 7 | w2 | ComfyUI merges LoRA with stochastic rounding, or LowVramPatch at call time | https://raw.githubusercontent.com/Comfy-Org/ComfyUI/master/comfy/model_patcher.py | WebFetch https://raw.githubusercontent.com/Comfy-Org/ComfyUI/master/comfy/model_patcher.py | SUPPORTED | data: merged result stochastically rounded back to original dtype; LowVramPatch applied on each forward call. fp8 setter not shown |
| 8 | w2 | Bake-vs-hook gap 4.0% on fp8-scaled DiT, 0.2% in fp32 | https://github.com/kat3ri/ComfyUI-ideogram4-regional-lora | WebFetch https://github.com/kat3ri/ComfyUI-ideogram4-regional-lora | SUPPORTED | data: "bake-vs-bypass on quantized weights"; 4.0% residual on ideogram4_fp8_scaled; "In fp32 the two agree to 0.2%" |
| 9 | w1 | No trainer in scope trains the unconditional DiT or text encoder | https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/docs/ideogram4.md ; https://raw.githubusercontent.com/ostris/ai-toolkit/main/extensions_built_in/diffusion_models/ideogram4/ideogram4.py | WebFetch https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/docs/ideogram4.md | PARTIAL | data: "LoRA v1 trains only the conditional transformer". ai-toolkit file also opened: text encoder requires_grad False, uncond LoRA never trained. Other four trainers not opened |
| 10 | w1 | Musubi ideogram4_shift: logit-normal, std 1.5, mean 0.5*ln(pixels/512^2), clamp ~[0.00055, 0.99988] | https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/training/timesteps.py | WebFetch https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/training/timesteps.py | SUPPORTED | data: mean = base_mean + 0.5*math.log(image_pixels/(512*512)); std default 1.5; clamp roughly [0.00055, 0.99988]. Default-ness not seen |
| 11 | w1 | Musubi LoRA applied as forward hooks; results may differ from ComfyUI's merge | https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/docs/ideogram4.md | WebFetch https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/docs/ideogram4.md | SUPPORTED | data: "generation results may differ from tools that merge LoRA into the weights (e.g. ComfyUI)" |
| 12 | w3 | Published style LoRA: rank 32/32, LR 1e-4, 2500 steps, AdamW 8-bit, 66 images, ai-toolkit | https://huggingface.co/jmanhype/block-mission-2004-LoRA-v1-Ideogram-v4 | WebFetch https://huggingface.co/jmanhype/block-mission-2004-LoRA-v1-Ideogram-v4/raw/main/README.md | SUPPORTED | data: Rank 32, Alpha 32, LR 1e-4, Steps 2,500, AdamW 8-bit, 66 images, ai-toolkit (flowmatch) |
| 13 | w6 | Film-look yaml: LR 1.5e-5, 3000 steps, rank 32/32, adamw8bit, EMA 0.99, accum 2, 87 images | https://huggingface.co/jmanhype/Ideogram-4.0-LoRAs/raw/main/train_ektachrome_style_v1.yaml | WebFetch https://huggingface.co/jmanhype/Ideogram-4.0-LoRAs/raw/main/train_ektachrome_style_v1.yaml | SUPPORTED | data: lr 1.5e-5; steps 3000; use_ema true; "87" appears only in the folder name, count not stated |
| 14 | w4 | Guide: LR 1e-4, 2500 steps, rank 16/16 (32 for complex), trigger injected by config, not in captions | https://estylon.substack.com/p/training-an-ideogram-4-style-lora | WebFetch https://estylon.substack.com/p/training-an-ideogram-4-style-lora | SUPPORTED | data: "injected by the config — keep captions purely descriptive"; "Don't bake the trigger word into the caption" |
| 15 | w2 | Safety-card reports: 228-image sweep about 71.5% blocked; about 40% remaining with JSON; style_description named | https://api.github.com/repos/ideogram-oss/ideogram4/issues/14/comments | WebFetch https://api.github.com/repos/ideogram-oss/ideogram4/issues/14/comments | SUPPORTED | data: 163 of 228 renders (71.5%) blocked; JSON "still happening about 40% of the time" |

## Axis scores
| Axis | Mandatory | Score | Evidence |
|---|---|---|---|
| 1 Coverage | yes | 1 | All five sub-questions get a lane; Reddit unreachable and safetensors headers unread (threads T1, T2), disclosed by the lanes. |
| 2 Grounding | yes | 2 | 13 of 15 sampled claims SUPPORTED; none CONTRADICTED or NOT_FOUND. |
| 3 Citation fidelity | yes | 2 | Rows 2, 3, 8, 10, 12, 13, 14 match the cited sources, including exact figures. Minor: the lane's "PR author" label for the commenter (row 2) is not shown in the source. |
| 4 Source quality | yes | 2 | Mostly primary code and config; guides tiered secondary; tiers match the sources opened (rows 12, 14). |
| 5 Recency | yes | 2 | All reads dated 2026-12-08, matching the fast-moving repos. |
| 6 Triangulation | no | 2 | w5 and w2 agree on the sigma and VAE points, and w6 corrects w3's figures; confirmed in rows 1, 13. |
| 7 Disagreement handling | no | 2 | w4 flags the two guides' trigger conflict; w6 states where it changes round-1 numbers. |
| 8 Calibration | yes | 2 | Summariser limits, unread files and grade levels are stated; w3 marks itself uncertain; row 13 shows the "87" caveat the lane also flags. |
| 9 Implicit requirements | yes | 1 | Privacy rules for a public repo are not met (see S6). Other implicit needs (grades, relation to E2) are met. |
| 10 Synthesis | yes | 2 | w5 and w6 resolve round-1 gaps (1.004 origin, config-level numbers); implications are tied to evidence. |
| 11 Actionability | no | 2 | Each file ends with ranked, conditioned implications for r08. |
| 12 Efficiency | no | n/a | No cost evidence in the files. |
| S1 Version pinned | yes | 1 | w5 pins reference main to 990fe1c4 and ComfyUI to 4bfb6f83. w1 pins musubi, ai-toolkit and SimpleTuner heads but not diffusers or OneTrainer. w2 has no ComfyUI head SHA, and w3 and w6 state "main, not pinned". |
| S2 Code over README | yes | 2 | w1, w2, w5 and w6 read source and config files (rows 3-7, 10, 13); README-only items (w3 rows, w4) are labelled E4/E5. |
| S3 Settings completeness | yes | 2 | w3's table and w4's table have Missing columns; sampled rows 12-14 match and the gaps are named. |
| S4 Grade and relation | yes | 2 | E3/E4/E5/G plus agrees/contradicts/new is on nearly every claim in all six files. |
| S5 Model specificity | no | 2 | Claims are Ideogram 4; generic advice is labelled G (for example the mindstudio row in w4). |
| S6 Publishable | yes | 0 | Franchise name in prose: w3.md:26 (a franchise-named LoRA). Forum or account handles in prose: w2.md:52, 62, 70, 86, 97 (custom-node authors); w3.md:13, 15, 41, 49 (repo owners and a card author); w4.md:15, 17, 28 (a starter-trainer handle and a gated-page handle); w3.md:25 also names an enhancer listing. Brand names such as Ektachrome (w3, w6) and "Nano Banana Pro" appear in prose. NSFW material is not present, and w5 omits usernames from quotes. Many handles also sit in source URLs, which are allowed unless they name a studio, franchise or artist. |

## Gate
CONCERNS. Mandatory axis S6 scored 0 (franchise name and account handles in prose). Mandatory axes 1, 9 and S1 scored 1, which passes. No security defect found. Content grounding is strong (13 of 15 SUPPORTED, 2 PARTIAL).

## Suggested follow-ups
- Clean S6: remove the franchise name in w3 line 26 and replace account handles and repo-owner names in prose with neutral descriptions, in all six files; review brand names such as the film-stock and image-model names against the KB privacy rule.
- Re-source w2/w5 claim "no 1.004 anywhere in the reference" with a local clone grep: row 1 verified only the schedule file, and the lanes' own searches were summariser-based.
- Pin diffusers, OneTrainer, ComfyUI (w2) and the w3/w6 config files to commit SHAs (S1).
- Qualify w1's "no trainer trains the unconditional DiT or text encoder" to the repos actually read; I confirmed musubi and ai-toolkit only.
- Reddit threads and safetensors header metadata remain unreached; threads T1 and T2 stay open.
