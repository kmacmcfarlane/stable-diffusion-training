---
lane: i1
run: 2026-12-15-ideogram-4-6
date: 2026-12-15
sources: 12
confidence: well-supported
---
# Ideogram 4.6 Dev: architecture and new techniques

Method note: WebFetch returns a model-summarised page, not raw text. Every number below is therefore the fetcher's reading of the page, and I did not see source code lines directly. Grades: E3 = checkable in the cited code or card (the page was opened), E4 = named-source report, E5 = news or opinion.

## TL;DR
- **Ideogram 4.6 Dev is a different model, not a finetune of the Ideogram 4 checkpoint.** It is a 9.3B single-stream DiT with 34 layers, built for editing first and text-to-image second. It has no unconditional DiT and no CFG: 12 Euler steps, one forward pass per step. [E3, official repo docs and card]
- **How guidance was removed is not published.** No page mentions distillation or any other method, so "CFG-distilled" is an inference. The only hint is in the LoRA example: a LoRA trained with caption dropout "can also use classifier-free guidance", and `infer_lora.py` defaults to `guidance_scale=3`, 48 steps. So an unconditional (null-caption) path still works in the diffusers pipeline. [E3 for the facts, inference for the interpretation]
- **Sampler:** preset `V4_6_TURBO_12` = 12 steps, mu 1.25, std 2.25, alpha 0.25. The schedule is logit-normal with a resolution shift: mean = mu + alpha * ln(pixels / 512^2). [E3]
- **Text encoder:** still Qwen3-VL-8B-Instruct with 13 concatenated intermediate layers (layers 0,3,...,33 and 35). The 2048 text-token limit is unchanged. [E3]
- **Reference conditioning is new.** Reference images go through the same VAE (distribution mean) into 4x4 latent patches, 512 channels per token, via a dedicated `ref_latent_proj`. They sit in the same sequence between text and output tokens, with 3D MRoPE positions anchored after the text. The budget is 20,480 reference tokens. [E3]
- **JSON caption schema:** the same family and verifier as Ideogram 4, with bbox still `[ymin,xmin,ymax,xmax]` on 0-1000. 4.6 adds a second schema for edits (`instruction_caption`). The `style_description` rules are slightly looser: `high_level_description` and `style_description` are optional. [E3]
- **License:** the weights are non-commercial, with a revenue carve-out. Commercial use is allowed if total annual revenue including affiliates is under US$1M. This is a change from Ideogram 4, which our KB records as plain non-commercial. Hosting or API offering needs a separate agreement. [E3, card and README]
- **Official LoRA recipe exists** (`examples/lora_training`): rank 256/256 for big restyles, LR 1e-5 constant, batch 48, 2500 steps, logit-normal mean 1.0 std 1.0, caption dropout 0.1, EMA 0.999, bf16 base with fp32 LoRA, and `--disable_training_autocast` required ("Autocast corrupts this model's forward pass"). This belongs to lane i2, but it changes the decision, so I flag it here. [E3]

## Findings

### 1. Architecture vs Ideogram 4 (deliverable 1)
| Item | Ideogram 4 (our KB) | Ideogram 4.6 Dev | Source / grade |
|---|---|---|---|
| Params | ~9.3B conditional DiT, plus a second unconditional DiT | 9.3B, one DiT | KB note; model_architecture.md and README. E3 |
| Layers | 34, single-stream | 34, single-stream | E3 |
| Width / heads | not in KB | emb_dim 4608, 18 heads (head dim 256 derived, not stated), SwiGLU 12288, QK-RMSNorm, 3D MRoPE (rope_theta 5e6, mrope_section 24/20/20), AdaLN dim 512 | model_architecture.md. E3 |
| Unconditional DiT | yes, separate (asymmetric CFG 7 then 3) | not mentioned; "no unconditional branch and no guidance weight" | pipeline.md. E3 |
| Text encoder | Qwen3-VL-8B, 13 layers concatenated (53,248 channels) | Qwen3-VL-8B-Instruct, 13 layers: 0,3,...,33,35 (my count) | E3 |
| Text limit | 2048 | 2048 | E3 |
| VAE | Flux2 VAE, 16x total downsample | same-family VAE: 8x spatial plus 2x2 patch for outputs (128 ch tokens), 32 latent channels. ComfyUI loads `flux2-vae.safetensors`. | E3 |
| Resolution | native ~2K | T2I up to 4096x4096 total pixels, sides multiple of 16, at least 256, aspect up to 6:1 | inference.md. E3 |
| Weights | FP8 only | bf16 base, plus fp8 and nf4 (official), int8-convrot (Comfy repo) | E3 |

- Inconsistency: the README and card say output sides are multiples of 16, and references are snapped to multiples of 32. The README does not reconcile the two. One page also says 8192 per side for references, with a 4096x4096 area cap. [E3]
- The card says weights are "9.3B parameters (HF metadata lists 9B, BF16)". [E3]
- Not found: a layer-by-layer diff against Ideogram 4 weights, and the latent shift/scale constants (the docs say they are applied but do not list values). Not checked: whether 4.6's timestep convention or text-tap normalisation matches the Ideogram 4 issues recorded in our KB (raw last tap, no final norm). The ComfyUI Qwen3-VL final-norm divergence may well recur and needs checking in code.

### 2. Guidance and sampler (deliverable 2)
- No CFG: "12 steps with one transformer pass per step". The only preset is `V4_6_TURBO_12`; the sampler_configs.py comment reads "Ideogram 4.6 dev runs CFG-free in 12 steps, so its only preset carries no guidance schedule". [E3, repo]
- Preset values: `CfgFreeSamplerParameters(num_steps=12, mu=1.25, std=2.25, alpha=0.25)`. Source: `src/ideogram4/sampler_configs.py` [E3]. The ComfyUI tutorial matches and notes the node defaults differ, so the values must be set by hand. [E3 docs.comfy.org, E5 comfyui-wiki]
- Meaning (from `scheduler.py` and `pipeline.md`): the timestep distribution is logit-normal, with `mean = mu + alpha * ln(H*W / 512^2)`. `std` is the logit-normal width. At 1024^2 the mean shift is alpha*ln4 = 0.347 (the fetcher printed 0.693 using alpha 0.5, which is the wrong alpha for 4.6; I recompute 0.25*1.386 = 0.347). The schedule is `sigmoid(-(mean + std*probit(t)))` over `linspace(0,1,steps+1)`. Euler: `z += v*(s - t)`. [E3 for the formula; the arithmetic is mine]
- Clamps as read by the fetcher: t_min ≈ 1.23e-4 (logsnr_max 18) and t_max ≈ 0.99945 (logsnr_min -15). Our KB records the Ideogram 4 first sigma as 0.99988. If both are right, 4.6's first sigma differs. This is a fetcher read, so verify in code. [E3 unverified]
- Why guidance-free: unknown. No document says distillation. The Ideogram 4 repo's foundation-model line does not cover 4.6. The training tie-in is the caption-dropout note: the LoRA example says dropping the caption and input image together "so guidance works at inference", and `infer_lora.py` runs `guidance_scale=3`, 48 steps, with "try both and keep what looks best". So the pipeline can do CFG on a LoRA that has seen dropout. Whether the base weights give a good unconditional output is not stated. [E3 facts, inference]
- The release says it is a "turbo" preset by name: `V4_6_TURBO_12` suggests step distillation, but this is a name only, not a statement. [inference]

### 3. Editing and reference conditioning (deliverable 3)
- Injection (pipeline.md, model_architecture.md) [E3]:
  - each reference is resized to multiples of 32 and an area at most 4096^2;
  - it is encoded with the VAE (distribution mean), normalised with the same latent stats;
  - latents are patched 4x4 into 512-channel tokens, one token per 32x32 pixels;
  - the tokens go through `ref_latent_proj` and are summed into the sequence with `llm_cond_proj` and `input_proj`, and are tagged with `INPUT_IMAGE_LATENT_INDICATOR`;
  - positions are 3D MRoPE anchored after text, with references offset so they do not overlap;
  - the transformer predicts velocity on the output tokens only.
- Multi-reference: yes. Total budget 20,480 reference tokens, and 2048 text tokens. Prompts name references by position ("image 1", "image 2"). [E3]
- Edit prompts use a second caption form: `{"instruction_caption": {high_level_instruction, content_change_instructions, content_that_stay_the_same, style_change_instructions, style_that_stay_the_same}}`. List entries have `type` and `desc` (e.g. `object_add`, `style_transfer`, `character_reference:character_modify`). Instruction captions have no bboxes. [E3 prompting.md]
- Snapback: described in the docs as restoring input pixels that an edit left unchanged. The ComfyUI node settings are change_threshold 15, blur 8, feather 60, shade match on. Pixels whose blurred mean RGB changes by less than 15 levels are restored to the original. Its input is the edited image, with the original as `reference`. It is a post-process in pixel space, not part of the model. In the diffusers LoRA example it is off by default, because it "can undo parts of a whole-image restyle". [E3 docs.comfy.org; ideogram LoRA README] The ComfyUI node source was not opened.
- "Set Reference Multi Latent" (ComfyUI): takes an ordered image list plus the VAE and sets reference latents on the conditioning. References are silently ignored without the VAE connected. Resize to a 32 px grid first. [E3 docs.comfy.org; node code not opened]
- Magic prompt:
  - A Qwen3-VL-8B LoRA (0.8 GB in Comfy; the 2.9 GB in the zoo is not explained) rewrites the prompt into the JSON caption. T2I takes two LLM calls (prompt to brief, brief to caption) with `text_to_image_v1.txt` and `image_to_image_v1.txt` system prompts. The edit variant sees the reference images because Qwen3-VL is multimodal. [E3 prompting.md]
  - It runs on the pipeline's own encoder, or on a vLLM server serving the adapter as `magic-prompt-llm`. The output is sampled, so reproducibility needs a seed (in ComfyUI the same seed does not reproduce, per the tutorial). Invalid JSON or hitting the token limit raises an error. Hosted alternatives: `claude-opus-v1` and `gemini-flash-v1` via OpenRouter, which send prompts and images off-box. [E3]
  - Comfy usage: apply the LoRA to the encoder with a Load LoRA node to get the caption, then encode the caption with the encoder without the LoRA. [E3 Comfy HF card]
  - The local magic prompt differs from the production one at ideogram.ai, so results vary. [E3]

### 4. Prompt format and verifier (deliverable 4)
- Same family. Top level: `high_level_description` (optional, recommended), `style_description` (optional), `compositional_deconstruction` (required). `style_description` needs exactly one of `photo` / `art_style`, plus `aesthetics`, `lighting`, `medium`; `color_palette` is optional and last. Photo key order is aesthetics, lighting, photo, medium, color_palette. Non-photo is aesthetics, lighting, medium, art_style, color_palette. [E3 prompting.md]
- Element key order: `obj` = type, bbox, desc, color_palette. `text` = type, bbox, text, desc, color_palette. Palettes: up to 16 colours in style, up to 5 per element, uppercase `#RRGGBB`. [E3]
- Differences from our KB's Ideogram 4 schema: the KB lists `high_level_description` and `style_description` as fixed keys, while 4.6 calls them optional, and the KB puts `bbox` in the element list without an order. 4.6 puts `bbox` right after `type`, and I cannot tell from the page whether Ideogram 4 did the same. A diff of the two `caption_verifier.py` files is needed. The docs do not compare the two versions.
- bbox is `[y_min,x_min,y_max,x_max]` on 0-1000, optional. Minified with `separators=(",", ":")` and `ensure_ascii=False`; the verifier warns on `\uXXXX` escapes. `CaptionVerifier` is `src/ideogram4/caption_verifier.py` and raises `ValueError` unless `raise_on_caption_issues=False`. [E3]
- Plain prompts work ("plain natural language works, but structured JSON gives the best results"). This is a softening against Ideogram 4, where plain text was described as off-distribution. [E3 card vs KB]
- Safety: Hive text/image/output filters; the code skips them with a warning when no key is set. The Ideogram 4 "image blocked" card behaviour is not discussed. [E3 safety.md]

### 5. Precision variants (deliverable 5)
| Variant | Source | Size | Hardware | Stated trade-off |
|---|---|---|---|---|
| bf16 | `Ideogram-4.6-dev` (diffusers) | 38 GB incl. text encoder, VAE, 2.9 GB LoRA | all | none (reference) |
| fp8 | `-fp8` | 21 GB | all; not in diffusers | "trade some image quality for memory" |
| nf4 | `-nf4` | 14 GB | CUDA, ROCm | same sentence; fits 24 GB |
| bf16 Comfy | `-dev-Comfy`: `ideogram_4.6_bf16`, `qwen3vl_8b_bf16` | 80 GB GPU per the tutorial | | |
| int8 convrot | `-dev-Comfy`: `ideogram_4.6_int8_convrot` (8.9 GB), `qwen3vl_8b_int8_convrot` (8.7 GB) | | 24 GB GPU | not described |
- No page quantifies quality loss for any variant. [absence, E3] The loader detects quantization from the checkpoint. The Comfy card lists the int8-convrot files without any trade-off statement. The tutorial sizes (8.9 / 8.7 GB) differ from comfyui-wiki's (9.6 / 9.4 GB); I trust the tutorial. "ConvRot" is not explained anywhere I opened.
- The Comfy tutorial: "swap both together" (DiT and text encoder). [E3]

### 6. License (deliverable 6)
- Code: Apache-2.0 (including the magic-prompt system prompts, per a news summary). Weights: "Ideogram 4.6 Non-Commercial". Card wording (via fetcher): non-commercial use is allowed, and commercial use if "total annual revenue (including affiliates) is under US$1M"; "Offering the model to others as an API or hosting service is not covered" and needs a separate agreement; contact sales@ideogram.ai for anything else. The Comfy card adds that the license also governs what you can do with generated images. The repos are gated, and you must accept the terms. [E3 README and both HF cards; the license text itself was not opened]
- Contrast: our Ideogram 4 KB records plain non-commercial (including outputs and LoRAs). For 4.6 the sub-US$1M commercial carve-out is new. [E3 vs KB; I did not re-verify Ideogram 4's license text]
- A LoRA trained on these weights presumably inherits the license, but the pages do not say so. [inference]

### 7. Hosted vs open
- The README says the hosted API "behaves differently from this open-source code". The leaderboard claim (first on Rapidata multi-step edit, as of 9 Dec 2026) refers to the hosted model in Precise Edit mode, which includes systems not in the open release. Marketing, out of scope. [E3 README; E5 secondary search summaries]
- The repo has three repos in `ideogram-oss`: ideogram4.6 (updated 2026-12-09), ideogram4, ComfyUI-Ideogram4 (4.0 only). [E3]

## Implications (ranked)
1. **4.6 is not a drop-in checkpoint swap for the existing pipeline.** There is a single DiT with no unconditional branch, different sampler (12 steps, mu/std/alpha), a different default prompt path (magic prompt) and editing tokens. Plan musubi/trainer support separately (lane i2). Wrong if musubi already ships 4.6 support with identical conventions.
2. **For a style LoRA, the official trainer recipe differs a lot from ours** (LR 1e-5, rank 256, batch 48, mean 1.0 std 1.0 timesteps, caption dropout 0.1, EMA 0.999, fp32 LoRA, no autocast). The "no autocast" warning in particular means a bf16 autocast LoRA run may silently be broken. Wrong if the warning only applies to the diffusers path.
3. **Guidance: test both.** The official default is guidance-free, but a caption-dropout LoRA supports guidance_scale 3 at 48 steps. That reopens the Ideogram 4 question "does a conditional-only LoRA bend under CFG" and may remove the 7x multiplication of the LoRA delta. Wrong if the base model does not give a sane unconditional output.
4. **Keep JSON captions, but validate against the 4.6 `caption_verifier.py`.** Mostly compatible, so existing captions probably pass. Run the verifier over our caption set before assuming that. The trigger-in-JSON rule still applies, since plain prefixes are not documented.
5. **Magic prompt adopts as a data tool, not a training tool.** It is T2I-to-JSON only, and an image captioner is still unpublished. It randomises output, so it is bad for A/B comparison. Turn it off in evaluation grids.
6. **Licence is more permissive than 4** for small businesses; check the full text before any commercial use.

## Could not verify
- Whether 4.6 is distilled (CFG- or step-distilled) and how guidance was removed: no statement found in the README, card, docs, or searches. A tech report or blog was not found.
- Source code of the DiT, `scheduler.py` clamps (seen only through a summariser), and the ComfyUI implementation: model detection, Snapback and Set Reference Multi Latent node code. GitHub code search needed auth (401), and the diffusers pipeline path guessed returned 404.
- The raw HF model card (README.md raw returned 401, gated); the card was read through the rendered page only. The exact license file text (`LICENSE` path 404; `model_licenses/` not opened).
- Qwen3-VL tap 35's normalisation, latent shift/scale constants, int8-convrot method and quality, the 2.9 GB vs 0.8 GB LoRA difference.
- A diff against the Ideogram 4 verifier and DiT configuration.

## Open questions
- Does the 4.6 base weight produce usable output with `guidance_scale` > 1 and a null caption? (Run `infer_lora.py` defaults without a LoRA.)
- Is 4.6 initialised from Ideogram 4 (shape match: 34 layers, 9.3B)? A safetensors header diff would settle it.
- Does the Ideogram 4 first-sigma / final-norm divergence recur in ComfyUI for 4.6?

## Sources
- https://docs.comfy.org/tutorials/image/ideogram/ideogram-4-6 · secondary (official Comfy docs) · 2026-12-15 · sampler values, nodes, snapback params, int8/bf16 file list
- https://huggingface.co/ideogram-ai/Ideogram-4.6-dev · primary (rendered card, gated) · 2026-12-15 · architecture, zoo, license
- https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy · primary · 2026-12-15 · Comfy files, license, magic prompt use
- https://github.com/ideogram-oss/ideogram4.6 · primary · 2026-12-15 · README, repo layout
- https://raw.githubusercontent.com/ideogram-oss/ideogram4.6/main/README.md · primary · 2026-12-15 · model zoo, precision, license sentences
- https://raw.githubusercontent.com/ideogram-oss/ideogram4.6/main/docs/model_architecture.md · primary · 2026-12-15 · dims, taps, reference projection
- https://raw.githubusercontent.com/ideogram-oss/ideogram4.6/main/docs/pipeline.md · primary · 2026-12-15 · schedule, reference handling
- https://raw.githubusercontent.com/ideogram-oss/ideogram4.6/main/docs/inference.md · primary · 2026-12-15 · constraints, presets
- https://raw.githubusercontent.com/ideogram-oss/ideogram4.6/main/docs/prompting.md · primary · 2026-12-15 · schema, verifier, magic prompt, edit captions
- https://raw.githubusercontent.com/ideogram-oss/ideogram4.6/main/src/ideogram4/sampler_configs.py and scheduler.py · primary · 2026-12-15 · preset, schedule
- https://raw.githubusercontent.com/ideogram-oss/ideogram4.6/main/examples/lora_training/README.md · primary · 2026-12-15 · LoRA recipe, guidance with caption dropout
- https://raw.githubusercontent.com/ideogram-oss/ideogram4.6/main/docs/safety.md · primary · 2026-12-15 · safety filters
- https://comfyui-wiki.com/en/news/2026-12-09-ideogram-4-6-dev · secondary · 2026-12-15 · Ideogram 4 vs 4.6 table (its "native 2K / NVFP4" claims for Ideogram 4 not checked)
- web search summaries (dealroom, ai-tldr, etc.) · community/news · 2026-12-15 · hosted vs open caveat only
- kb/notes/models/ideogram-4.md · internal · 2026-12-15 · Ideogram 4 baseline
