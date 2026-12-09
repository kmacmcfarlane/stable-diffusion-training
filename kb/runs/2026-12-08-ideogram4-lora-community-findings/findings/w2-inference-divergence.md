---
lane: w2-inference-divergence
run: 2026-12-08-ideogram4-lora-community-findings
date: 2026-12-08
sources: 33
confidence: well-supported
---
# ComfyUI vs reference Ideogram 4 inference divergences

Method note: code was read through WebFetch of raw.githubusercontent.com and the GitHub REST API. WebFetch returns a model-written summary, not raw bytes, so line numbers marked "~" are approximate and quotes are short. Verbatim-confirmed blocks are marked (verbatim). ComfyUI "master" means the branch as fetched 2026-12-08; no head SHA was captured. File-history SHAs below come from the commits API. One early listing (the commit lists for nodes_ideogram4.py and the reference repo) was fetched with curl from Bash, which the lane rules do not allow for a web lane; those two lists were later re-confirmed through WebFetch.

Grades: E3 reproducible (read in source, anyone can re-read), E4 reported, E5 talk, G general. "vs E2" = relation to the operator's local findings: agrees / contradicts / new.

## TL;DR

- (b) first sigma: the reference code gives a first sigma of about 0.99988 (t = 1.23e-4), the same as ComfyUI's Ideogram4Scheduler (~0.9999). No `1.004` occurs in the reference pipeline, scheduler or docs. `1.004` is the default of `--initial_sigma` in musubi-tuner's own sampler and generator (a third implementation that overrides step 0 to t = -0.004). E3, contradicts the E2 attribution "reference = 1.004". Moderate-high confidence: the reference was read through summaries, but a literal-string search of the pipeline file returned no hit.
- (a) text encoder: ComfyUI has two Ideogram 4 TE paths. The text-only Qwen3-8B path sets `final_norm: False` and matches the reference (raw layer-35 output). The full Qwen3-VL-8B path (added 2026-06-17, `te_qwen3vl`) inherits `final_norm=True` from `Qwen3VL_8BConfig`, so the last tap goes through the final RMSNorm. That reproduces E2 (a) for users who load the full VL checkpoint. E3, agrees, with a refinement: it depends on which text-encoder file is loaded. I did not find a fix or an issue.
- (c) VAE: the reference decodes with `z * LATENT_SCALE + LATENT_SHIFT` (128 fixed per-channel constants) before unpatchify. ComfyUI's `Flux2` latent format is an identity, and its VAE applies BN running stats inside `AutoencodingEngineLegacy.decode` (`z*sqrt(var+eps)+mean`). No Ideogram shift/scale exists in ComfyUI master. E3, agrees. No issue, PR or custom node found for it.
- No issue, PR, or custom-node README anywhere found reports or fixes (a), (b) or (c) as divergences from the reference. One custom node (scheduler-fixed) treats the ~0.9999 start as a flaw but never compares it to the reference. Absence of evidence in the repos searched, not proof.
- LoRA on FP8: ComfyUI's native path merges LoRA deltas into weights and writes them back with stochastic rounding, or applies them at runtime through `LowVramPatch` when the model is offloaded. The trainer, musubi-tuner, refuses to merge ("re-quantizing the merged delta would weaken it") and keeps runtime branches, and its docs warn that results "may differ" from ComfyUI. One custom node measured the bake-vs-hook gap at 4.0% on an FP8-scaled DiT versus 0.2% in fp32. E3 for code, E4 for the 4.0% (single source), agrees with the open item.
- Trainer-side sampling and ComfyUI differ in more than the merge: musubi samples the LoRA with the conditional DiT also standing in for the unconditional branch (zero text features) unless `--use_unconditional_dit_for_lora_sampling` is set. ComfyUI's two-model path uses the base unconditional DiT. New vs E2.
- Safety card: the reference code only calls external Hive moderation APIs that reject prompts and images; it contains no placeholder string. The grey "Image blocked by safety filter" card is therefore image content the model learned to draw (E4, one community node plus one open reference issue). Reports: seed-dependent, 71.5% blocked in one 228-image sweep, about 40% remaining with JSON prompts, `style_description` named as a trigger by one commenter. No fix besides abort-and-retry. New vs E2.
- Other style-relevant differences: reference presets use guidance 7.0 with 3.0 on the last polish steps and std 1.5-1.75; ComfyUI's scheduler node matches mu/std defaults but the node carries no per-step guidance; the sampler ends at sigma 0 rather than 5.5e-4 (new, small).

## Findings

### 1. Divergence (a): Qwen3-VL text-encoder tap

Reference (ideogram-oss/ideogram4, main, last commit 990fe1c4e9 of 2026-06-30; tier primary, retrieved 2026-12-08):
- `src/ideogram4/constants.py` ~L11: `QWEN3_VL_ACTIVATION_LAYERS = (0, 3, 6, ..., 33, 35)` (verbatim). Layer *outputs*, 13 taps, 36-layer model.
- `src/ideogram4/pipeline_ideogram4.py` ~L437-451 (`_get_qwen3_vl_embeddings`): runs `language_model.layers` by hand, captures `hidden_states` after each tapped layer, returns the captured list. No call to `language_model.norm`. So tap 35 is the raw output of the last layer. (E3)
- `docs/pipeline.md` states 13 layers 0,3,...,35, text up to 2048 tokens.

ComfyUI (Comfy-Org/ComfyUI; tier primary, retrieved 2026-12-08):
- `comfy/text_encoders/ideogram4.py`, introduced in 24f9a020ce (2026-06-03, "Support Ideogram4 #14259"): `IDEOGRAM4_TAP_LAYERS = [1, 4, ..., 34, 36]` with the comment that ComfyUI captures layer inputs, so indices are +1 (L14-15, verbatim at that commit). The text-only class `Qwen3VL8BModel` uses `QWEN3VL_8B_CONFIG = {"rope_theta": 5000000.0, "final_norm": False, "lm_head": False}` (verbatim). `Llama2_.forward` in `comfy/text_encoders/llama.py` appends the last tap after the loop and after `if self.norm is not None: x = self.norm(x)`; with `final_norm False`, `self.norm` is None, so the last tap is raw. This path matches the reference. (E3)
- Commit fc964047e7 (2026-06-17, "Support text generation with Qwen3-VL (CORE-276) #14298") appended to `ideogram4.py` a second variant: `Ideogram4Qwen3VLClipModel` (subclass of `qwen3vl.Qwen3VLClipModel`, same tap list, model_type `qwen3vl_8b`) and `te_qwen3vl`. `comfy/sd.py` `load_clip` selects it when `clip_type == IDEOGRAM4` and the loaded TE is the full Qwen3-VL-8B (comment: "Ideogram4 reuses the full Qwen3-VL-8B"). The Qwen3-8B branch still uses the text-only `te()` class. (E3)
- `comfy/text_encoders/llama.py` (master): `Qwen3VL_8BConfig(Qwen3_8BConfig)` overrides rope and positions but inherits `final_norm: bool = True`. Only `Qwen3VL_32BConfig` sets `final_norm = False`, with a source comment that it uses the unnormalised hidden state. The Ideogram class passes no config dict to the VL path (`Qwen3VLClipModel.__init__` passes `textmodel_json_config={}` and `layer_norm_hidden_state=False`). So the last tap on the VL path is `norm(x)` — the E2 (a) divergence. (E3 by reading; the exact config object consumed was inferred from the class chain and not run.)
- Later changes: the TE file's history is 24f9a020ce (06-03), 8ed7f458d0 (06-09, custom templates accepted: text that begins with `<|im_start|>` is used as-is), fc964047e7 (06-17), ce1e922d86 (2026-10-17, Qwen think-block templates fix). None touches the tap list or `final_norm`. `Qwen3VL_8BConfig.final_norm` was not changed in anything I could see. Not fixed as of master. (E3)
- Reports/fixes: none found in ComfyUI issues (search "ideogram"), the reference repo issues (first ~50 fetched), or custom-node READMEs read. Relation to E2: agrees, with the refinement that a text-only TE file avoids it.
- Sibling note: whether a given `qwen3vl_8b` file in the operator's loader is the text-only or full variant is for the operator to check; the code cannot say.

### 2. Divergence (b): first sigma

Reference: `src/ideogram4/scheduler.py` (verbatim L1-45). `LogitNormalSchedule.__call__` maps u through ndtri, expit, `1 - t`, then clamps to `[t_min, t_max] = [1/(1+e^9), 1/(1+e^-7.5)] = [1.234e-4, 0.99945]`. `make_step_intervals(n) = linspace(0,1,n+1)`. Pipeline loop (`for i in range(num_steps-1, -1, -1)`): `t_val = schedule(step_intervals[i+1])`, `s_val = schedule(step_intervals[i])`, `z = z + v*(s_val - t_val)`. First step: `t_val = schedule(1.0)` = clamped 1.234e-4 (time convention 0 = noise). A literal search of the pipeline file for `1.004`, `initial_sigma`, `sigma` and `safety` found none; there is no first-step override. `docs/pipeline.md` gives no first-step value either. (E3; the pipeline read was summarised.)

ComfyUI: `comfy_extras/nodes_ideogram4.py` (added in 24f9a020ce; last touched by ca1622ca24 on 2026-06-17, a categories chore). `_logit_normal_schedule` (L14-20, verbatim) is the same formula with the same clamps; `ideogram4_sigmas` (L23-32, verbatim) builds sigmas `1 - t`, flipped, and sets `sigmas[-1] = 0.0` ("clamp leaves ~6e-4; force full denoise"). Node defaults: steps 20, 1024x1024, mu 0.0, std 1.75, which equal the reference `V4_DEFAULT_20` (`sampler_configs.py`: 20 steps, mu 0.0, std 1.75). First ComfyUI sigma = 1 - 1.234e-4 = 0.99988. The model code (`comfy/ldm/ideogram4/model.py`, `_forward` ~L310) flips `timesteps = 1.0 - timesteps` back to reference time, so the model sees t = 1.23e-4 on step 0, identical to the reference. (E3)

So: with the Ideogram4Scheduler node, ComfyUI and the reference start at the same point. The only schedule difference I can derive is the last sigma: reference ends at 5.5e-4 (the final Euler step lands at s_val = 0.99945 in t, never exactly clean); ComfyUI forces 0, so its last step is a slightly longer Euler step. (E3, new, probably tiny.)

Where 1.004 does appear: musubi-tuner `src/musubi_tuner/ideogram4_generate_image.py` `--initial_sigma` (type float, default 1.004, help "override the first denoising sigma"; verbatim), consumed in `ideogram4/ideogram4_utils.py` ~L646: `if i == 0 and initial_sigma is not None: t_val = 1.0 - float(initial_sigma)` (so t = -0.004 on step 0 only). `docs/ideogram4.md` lists `initial_sigma` 1.004 as a default and uses `--initial_sigma 1.004` in the example. The default entered with the merged musubi PRs of June 2026 (#966 FP8 support 06-11, #975 followup 06-18); I did not establish which. (E3.) Relation to E2: contradicts the attribution "reference's 1.004"; agrees that a first-sigma difference between trainer sampling and ComfyUI exists, but it is musubi's choice, not the reference's. If the operator derived 1.004 from the reference somewhere I could not read (a different branch, the hosted model), that source is not in the public repo at main.

Other: a custom node, comfyui-ideogram4-scheduler-fixed, calls ComfyUI's start at sigma ~0.9999 an "extreme first sigma" that causes graininess, and replaces the schedule with one that drops both endpoints (start ~0.94-0.97 at 20 steps). It makes no claim about the reference and gives no benchmarks (README only; E5). It is a non-reference schedule, so it would also differ from the trainer. A second node, ComfyUI-Ideogram4-Enhanced (blurb only, README not read), lists scheduler presets, guidance ramp, PAG, noise rescale (E5).

Reports of the 1.004 vs 0.9999 difference as a divergence: none found.

### 3. Divergence (c): latent shift/scale vs BN running stats

Reference: `src/ideogram4/latent_norm.py` (excerpt): `LATENT_SHIFT` and `LATENT_SCALE`, two 128-float tuples (L5-133, L136-264), `get_latent_norm()` returns float32 tensors of shape (128,). `pipeline_ideogram4.py` `_decode`: `z = z * self.latent_scale + self.latent_shift`, then view/permute to unpatchify 2x2 patches into 32-channel latents, `autoencoder.decoder(z)`, clamp to [-1,1]. `autoencoder.py` defines `self.bn = BatchNorm2d(..., track_running_stats=True)` (L318-323) but its decoder forward (L261-290) never uses it. `docs/pipeline.md`: "per-channel shift and scale". (E3)

ComfyUI: `comfy/supported_models.py` class `Ideogram4`: `latent_format = latent_formats.Flux2`, `sampling_settings = {"multiplier": 1.0, "shift": 1.0}`, `supported_inference_dtypes = [bfloat16, float32]`. `comfy/latent_formats.py` `Flux2` (~L198-246): `process_in` and `process_out` return the latent unchanged; no shift/scale; no "LATENT_SHIFT" string anywhere in the file. `comfy/sd.py` builds the VAE with `batch_norm_latent = True` when `bn.running_mean` is in the state dict. `comfy/ldm/models/autoencoder.py` `AutoencodingEngineLegacy.decode` computes `s = sqrt(running_var + bn_eps)` (bn_eps 1e-4), `z = z*s + running_mean`, unpatchifies, then decodes. `latent_formats.py` commits since 2026-06-03 are all for other models. (E3) Relation to E2: agrees. Not changed since release.

Open point: whether the Ideogram checkpoint's `bn.*` running stats equal the reference constants (and eps) is not something I could settle from the code; the operator's own measurement is the evidence. Reports/fixes: none found (no issue, no node README mentions it). The `Ideogram4OptimizationsKJ` node is referenced by another node's README but was not read.

### 4. LoRA on the FP8 DiT in ComfyUI

- Default path (E3; `comfy/model_patcher.py` master, summarised): LoRA deltas live in `ModelPatcher.patches`. If the module fits in VRAM, `patch_weight_to_device` computes the patched weight in a temporary dtype (`lora_compute_dtype`), dequantises through the op's `convert_func`, and writes it back, using `comfy.float.stochastic_rounding(out_weight, weight.dtype, seed=string_to_seed(key))` when the op has no `set_func`. If the module does not fit (low-VRAM), a `LowVramPatch` is attached to `weight_function` and the delta is applied at every call to a temporary copy, never written back. `force_patch_weights` forces the merge. The two paths are chosen by memory pressure, not by a user option I could find.
- I found no "LoRA bypass" node or toggle in `nodes.py` (first ~100k characters: `LoraLoader` and `LoraLoaderModelOnly` only; the last ~10k not read, so absence is not proven). The operator's "bypass" may be a different thing in their setup.
- Reference-wise, ComfyUI's Ideogram 4 model uses the ordinary op stack; PR #14291 (06-05, "Fix ideogram if model dtype gets set to fp8") and #14436 (06-12) are dtype fixes. Open ComfyUI issues touch FP8 LoRA generally (15311, stochastic FP8 rounding stall on cu128 without the kitchen backend; open since 2026-08-05; not Ideogram-specific, G).
- Trainer side (E3, musubi-tuner `ideogram4_generate_image.py` comment above `attach_lora_weights`, verbatim): the DiT "is a frozen pre-quantized FP8 base that cannot have LoRA merged into it (re-quantizing the merged delta would weaken it), so the LoRAs stay runtime branches". `docs/ideogram4.md`: "generation results may differ from tools that merge LoRA into the weights (e.g. ComfyUI)"; "Merging the trained LoRA back into the FP8 base is not supported"; v1 trains the conditional transformer only.
- Measured gap (E4, one source, README of a regional-LoRA custom node, ComfyUI-ideogram4-regional-lora): its hook-applied LoRA vs the stock bake differ by 4.0% on a full-image box on `ideogram4_fp8_scaled`, 0.2% in fp32; the author attributes the gap to bake-vs-bypass on quantized weights. Method and metric not stated in the README. That node applies LoRAs as forward hooks, which mirrors musubi's training-time sampling. Relation to E2: new as a magnitude estimate; agrees with the open LoRA item.
- Uncond handling (E3 + E4): in the same node's README, leaving the unconditional model unwired keeps it at base weights, "which amplifies the delta under CFG". Reference semantics are the same (the unconditional DiT is a separate model; LoRAs touch the conditional one).
- No issue found in ComfyUI or musubi-tuner that reports a measured trainer-sampling vs ComfyUI LoRA mismatch for Ideogram 4. Searching musubi-tuner issues for "ideogram" returned 15 items; the relevant ones: #978 (training OOM/resume troubles, w1 territory), #1171 (open PR, 2026-11-22: sample generation during training did not put the LoRA network in eval mode, so dropout was applied to samples), #1139 (merged 2026-09-27: fixed an uninitialised Ideogram 4 rotary embedding; re-caching recommended), #975 (merged 2026-06-18: bf16 MRoPE accuracy, FP8 linear removed). The #1171 and #1139 items matter if r01-r07 samples used dropout or a stale rotary embedding; that is for w1 to weigh. (E4; titles and gists only, bodies not read.)

### 5. Trainer sampling vs ComfyUI, other differences (third implementation)

musubi-tuner (`ideogram4_utils.py` main, ~L599-675; E3, summarised):
- TE taps: same as reference (manual layer loop, no `language_model.norm`). Latents: `tokens * scale + shift` with `get_latent_norm`, then unpatchify. CFG `v = gw*pos + (1-gw)*neg`. So musubi sampling agrees with the reference on (a) and (c) and differs on the first sigma (1.004).
- Unconditional branch: if `unconditional_transformer` is None, the same conditional DiT (with the LoRA attached) runs the negative pass on zero text features, i.e. the LoRA also shapes the unconditional velocity. If provided, a separate DiT runs image-only. `sampling_policy.py` `should_use_unconditional_dit_for_lora_sampling` returns True only when `--unconditional_dit` and `--use_unconditional_dit_for_lora_sampling` are both set (docs: ignored for training samples otherwise). ComfyUI's two-model setup uses the base unconditional DiT, so with default flags trainer samples and ComfyUI samples differ in the negative branch. (E3, new vs E2.) Direction of effect unknown.
- `--negative_prompt` is ignored per the docs when the asymmetric CFG path is used (the generator help says it is used only when `--unconditional_dit` is omitted; the doc and the help text read differently, unresolved).
- Sampler preset default `V4_DEFAULT_20` (docs: 18 main steps plus 2 polish steps).

### 6. Safety-filter card

- Reference code (E3, `src/ideogram4/safety.py` main): two functions calling Hive moderation endpoints (`moderate_prompt`, `moderate_image`), thresholds `HIVE_TEXT_THRESHOLD = 1`, `HIVE_VISUAL_THRESHOLD = 0.9`; no placeholder string, no on/off switch in the file. `docs/safety.md`: flagged prompts and images are rejected, training data filtered, post-training reduces NSFW "including for prompts that explicitly request it". It does not describe a drawn placeholder. The pipeline file has no call to the filters (literal search for "safety": none). So the card seen in ComfyUI is not generated by this code; it is what the model draws. Source for "model-drawn": inference from absence in the repo plus the community node below.
- Reports (E4): reference issue #14 "Image blocked by safety filter" (open, created 2026-06-05, 6 comments, 4 thumbs-up; title and first post say images containing words are always blocked). Comments: one used the hosted magic prompt route and said it worked; one ran a ComfyUI sweep of 228 images, about 71.5% blocked, with the same prompt blocked or passing depending on seed and LoRA choice, and benign prompts without people or text blocked; a 16-render matrix showed "mountain lake" blocked on all four seeds and "robot" flipping by seed; one commenter said switching to JSON input reduced blocks but about 40% remained; one (2026-07-23) said `style_description` in the prompt "very easily" triggers it. No maintainer reply. All comment-level evidence, single reporters, not reproduced by me (E4 for the sweep and matrix, E5 for the field claim).
- Community detector (E4/E5, README only): ComfyUI-BlockGuard, a post-CFG hook that watches the spatial std of the denoised latent (x0); if it stays below 0.75 for 3 consecutive checks (default, starting after step 3) it aborts sampling. README calls the placeholder a flat neutral-grey image from the model's "baked-in safety refusal", says partial blocks (some content through the grey) are not caught, gives no rate, and attributes no cause.
- Triggers/fixes summary: seed-dependent; plain-text prompts worse than JSON; `style_description` suspected; LoRA changes the rate (reported once, direction not given); mitigation is abort early and re-seed. Whether our style LoRAs raise or lower the rate is unmeasured here. Relation to E2: new (the operator listed the card as an open item).
- Related reference issues: #35 transparent backgrounds yield a faked checkerboard (E4, not a divergence); #29 "broken inference example" (caption-verifier error on invalid JSON); #33 asks which JSON format is right because docs and the magic-prompt system prompt differ. These bear on caption format (w1/w4).

### 7. Other inference differences that change how a style LoRA looks

- Guidance (E3): reference presets (`sampler_configs.py`): `V4_DEFAULT_20` guidance 3.0 on the last 2 loop-index steps and 7.0 on the rest, mu 0.0, std 1.75; `V4_QUALITY_48` 48 steps (3.0 x3, 7.0 x45), std 1.5; `V4_TURBO_12` 12 steps, mu 0.5, std 1.75. `run_inference.py`-level default is `num_steps=128, guidance_scale=7.0` in the pipeline `__call__` signature (~L510-511). ComfyUI's scheduler node supplies sigmas only; its CFG comes from the guider (DualModelGuider, commits f69225df24, 5aa71b9bc2 "cfg1 optimization" of 2026-06-05). I did not read the guider, so whether ComfyUI can run the 3.0-polish schedule is unverified. PR #14399 (open since 2026-06-10) proposes scheduler presets (E4). A constant CFG of 7 on all steps would differ from the reference on the last two steps.
- CFG 1: reference formula `v = gw*pos + (1-gw)*neg` reduces to the conditional velocity at gw=1; ComfyUI has a CFG-1 optimisation that skips the unconditional DiT. Both pipelines skip or neutralise the negative branch at CFG 1, consistent with E2 that CFG 1 behaves badly in both; no source in these repos says why subjects break seed-dependently (G/E5: the model was trained with guidance distilled schedules around 3-7, inference documentation never recommends 1).
- MRoPE precision (E4): reference issue #24 (open, 2026-06-07; one comment) says the FP8/NF4 loading path casts `inv_freq` to bf16 so neighbouring tokens can share positions, giving spatial artifacts, and proposes recomputing it in float32. It is about the reference loader; whether ComfyUI is affected is not stated. musubi #975 (merged 2026-06-18, bf16 MRoPE accuracy) and #1139 (rotary embedding was uninitialised) show the trainer had related fixes. ComfyUI's model file history has "Fix potential dtype issue with ideogram 4" (02656ea0bb, 2026-06-12) and "Optimize ideogram model using comfy kitchen rms rope" (f966a2b38c, 2026-07-25); I did not read the diffs, so no claim about whether they change numerics.
- Reference issue #21 (open): ComfyUI default template 16:9 output rotated into portrait (E4, one report, 1 comment).
- Reference text prompt fidelity: musubi docs say flash/sage/xformers attention numerics differ slightly from torch SDPA (G for style impact).
- Custom-node repos found (names only, READMEs mostly unread; E5): ideogram-oss/ComfyUI-Ideogram4 (official; wraps the reference pipeline with NF4/FP8 loader and presets; README does not discuss any divergence, so it is a way to run the reference pipeline inside ComfyUI rather than a fix), comfyui-ideogram4-scheduler-fixed, ComfyUI-Ideogram4-Enhanced (PAG, guidance ramp, latent sharpen), ComfyUI-Spectrum-Ideogram4, Ideogram4-Debanner (README names no cause; says it is experimental), ComfyUI-BlockGuard, regional-LoRA, an fp16 workaround node. None of the READMEs read claim to fix (a), (b) or (c).

## Divergence table (all graded against E2)

| Item | Reference | ComfyUI | Fixed since? | Reports | Grade | vs E2 |
|---|---|---|---|---|---|---|
| (a) last TE tap | raw layer-35 output, no final norm (`pipeline_ideogram4.py` ~L437-451) | text-only path raw (final_norm False); full VL path normed (`llama.py` Qwen3VL_8BConfig inherits True; added fc964047e7) | no change to master | none | E3 | agrees, path-dependent |
| (b) first sigma | t = 1.23e-4, sigma 0.99988; no 1.004 | same, sigma 0.99988; last sigma 0 vs 5.5e-4 | no | one node calls 0.9999 a flaw; none cites reference | E3 | contradicts "reference 1.004"; 1.004 is musubi's default |
| (c) latent de-norm | `z*LATENT_SCALE + LATENT_SHIFT` | Flux2 identity; VAE BN running stats | no | none | E3 | agrees |
| LoRA on FP8 | n/a | merge + stochastic rounding, or runtime LowVramPatch | not applicable | 4.0% bake-vs-hook gap, one README | E3 / E4 | agrees |
| Safety card | filters call Hive and reject; no card in code | model draws it | n/a | ref issue #14, one detector node | E4 | new |

## Implications

1. Check which TE file the operator's ComfyUI loads. If it is the full Qwen3-VL-8B checkpoint, divergence (a) is real and present in current master; with the text-only Qwen3-8B file ComfyUI already matches the reference. Wrong if the operator's local patch tests showed a difference with the text-only file (then the cause lies below the config line I read).
2. Re-derive the "1.004": it is musubi's default first-sigma override, not the reference's. A trainer-vs-ComfyUI sample comparison is then trainer(1.004 first step) vs ComfyUI(0.9999) for r01-r07; the "reference-correct" label for the 1.004 patch should be dropped or sourced. Wrong if the operator has a reference source outside the public main branch.
3. Trainer-side sampling and ComfyUI evaluation differ by design on two axes beyond sigma: runtime-branch LoRA vs merged-with-stochastic-rounding (or LowVramPatch), and zero-feature negative through the conditional+LoRA DiT vs base unconditional DiT. r08 conclusions should come from ComfyUI samples with the unconditional model wired separately; spikes seen only in trainer samples should be rechecked. Wrong if the operator already ran trainer sampling with `--unconditional_dit` plus the opt-in flag.
4. A LoRA that looks weak in ComfyUI may be partly merge loss: the only magnitude estimate is 4.0% on a full-image box (one README, method unstated), too small to explain "weak style", so do not attribute weakness to FP8 merge without a hook-based ComfyUI run (the regional-LoRA node, or musubi's own generator) on the same seed.
5. Count safety-card renders per checkpoint: seed-dependent block rates up to ~70% in one report mean a "strong-style checkpoint" count can be confounded. BlockGuard-style latent-std detection or a flat-grey pixel test would separate blocks from style failure. Wrong if the operator's cards are rare.
6. The unmatched ComfyUI guidance handling (no per-step 3.0 polish found in the scheduler node, guider unread) is a possible small style-sharpness difference; worth a one-seed A/B before r08 if the operator uses constant CFG.

## Could not verify

- Whether the reference repo contains `1.004` anywhere beyond the three files read (pipeline, scheduler, docs/pipeline.md). GitHub code search needs authentication (HTTP 401), so I could not grep the whole tree; `run_inference.py`, `sampler_configs.py`, `modeling_ideogram4.py` and the other docs were not searched literally.
- ComfyUI master head SHA, and the exact diff of f966a2b38c / 02656ea0bb / 8d534945eb on Ideogram numerics.
- `DualModelGuider` source: whether ComfyUI supports a per-step guidance schedule, and the exact CFG formula at CFG != 1.
- Whether ComfyUI has a LoRA "bypass" mode: `nodes.py` last ~10k characters unread, `comfy_extras/` not searched for a bypass loader.
- Whether the Ideogram checkpoint's `bn.*` buffers equal LATENT_SHIFT/SCALE (the numbers were not compared).
- The text of musubi-tuner PR/issue bodies (#975, #1139, #1171) and which PR introduced the 1.004 default.
- README contents of Spectrum, Enhanced, Cales, fp16, KJ optimisation nodes; the 17 further repos beyond the first page of the repository search.
- Reference issue #14 comments are as summarised by WebFetch; usernames omitted, wording not verified.
- ComfyUI issue search for "ideogram" returned 22+ hits but only the first ~18 were read; nothing about LoRA-vs-trainer, TE tap or VAE appeared there.

## Open questions

- Does the operator's ComfyUI run the text-only or the VL text encoder, and does a patched text-only path still differ from the reference (check by dumping the last tap norm)?
- What exactly does musubi's `initial_sigma=1.004` aim at (t = -0.004: slight over-noise on step 0)? Probably in the musubi-tuner PRs #966/#975 discussions or Ideogram's training schedule.
- Safety card rate with and without the style LoRA at fixed seeds, JSON vs plain, `style_description` present or absent (our own experiment; w4 may find Reddit reports).
- Would a hook-based LoRA run in ComfyUI reproduce trainer samples? Test with the regional-LoRA node at full-image box versus the stock loader.

## Sources

- https://api.github.com/repos/Comfy-Org/ComfyUI/commits?path=comfy_extras/nodes_ideogram4.py · primary · 2026-12-08 · file history (24f9a020ce, ca1622ca24)
- https://api.github.com/repos/Comfy-Org/ComfyUI/commits/24f9a020ce · primary · 2026-12-08 · files in the Ideogram 4 support commit
- https://raw.githubusercontent.com/Comfy-Org/ComfyUI/master/comfy_extras/nodes_ideogram4.py · primary · 2026-12-08 · scheduler node
- https://raw.githubusercontent.com/Comfy-Org/ComfyUI/24f9a020ce0c0f6966fcb79e5580afbee5706904/comfy_extras/nodes_ideogram4.py · primary · 2026-12-08 · verbatim L1-35
- https://raw.githubusercontent.com/Comfy-Org/ComfyUI/master/comfy/text_encoders/ideogram4.py · primary · 2026-12-08 · TE taps, both variants
- https://raw.githubusercontent.com/Comfy-Org/ComfyUI/24f9a020ce0c0f6966fcb79e5580afbee5706904/comfy/text_encoders/ideogram4.py · primary · 2026-12-08 · initial TE
- https://api.github.com/repos/Comfy-Org/ComfyUI/commits?path=comfy/text_encoders/ideogram4.py · primary · 2026-12-08 · TE history
- https://api.github.com/repos/Comfy-Org/ComfyUI/commits/fc964047e7f6e837eca776e7c34706c04690ecfd · primary · 2026-12-08 · adds VL variant
- https://api.github.com/repos/Comfy-Org/ComfyUI/commits/8ed7f458d055b565d063343bf94dab99f10f649a · primary · 2026-12-08 · custom templates
- https://raw.githubusercontent.com/Comfy-Org/ComfyUI/master/comfy/text_encoders/llama.py · primary · 2026-12-08 · final_norm, intermediate taps, Qwen3VL configs
- https://raw.githubusercontent.com/Comfy-Org/ComfyUI/master/comfy/text_encoders/qwen3vl.py · primary · 2026-12-08 · VL clip model
- https://raw.githubusercontent.com/Comfy-Org/ComfyUI/master/comfy/sd.py · primary · 2026-12-08 · load_clip selection, VAE BN flag
- https://raw.githubusercontent.com/Comfy-Org/ComfyUI/master/comfy/supported_models.py · primary · 2026-12-08 · Ideogram4 model config, Flux2 latent format
- https://raw.githubusercontent.com/Comfy-Org/ComfyUI/master/comfy/latent_formats.py · primary · 2026-12-08 · Flux2 identity
- https://api.github.com/repos/Comfy-Org/ComfyUI/commits?path=comfy/latent_formats.py · primary · 2026-12-08 · history
- https://raw.githubusercontent.com/Comfy-Org/ComfyUI/master/comfy/ldm/models/autoencoder.py · primary · 2026-12-08 · BN decode
- https://raw.githubusercontent.com/Comfy-Org/ComfyUI/master/comfy/ldm/ideogram4/model.py · primary · 2026-12-08 · timestep flip, uncond branch
- https://api.github.com/repos/Comfy-Org/ComfyUI/commits?path=comfy/ldm/ideogram4/model.py · primary · 2026-12-08 · model history
- https://api.github.com/repos/Comfy-Org/ComfyUI/commits?path=comfy_extras/nodes_custom_sampler.py · primary · 2026-12-08 · DualModelGuider history
- https://raw.githubusercontent.com/Comfy-Org/ComfyUI/master/comfy/model_base.py · primary · 2026-12-08 · Ideogram4 wrapper class
- https://raw.githubusercontent.com/Comfy-Org/ComfyUI/master/comfy/model_patcher.py · primary · 2026-12-08 · LoRA merge vs LowVramPatch
- https://raw.githubusercontent.com/Comfy-Org/ComfyUI/master/nodes.py · primary · 2026-12-08 · LoRA loaders
- https://api.github.com/search/issues?q=ideogram+repo:Comfy-Org/ComfyUI · primary · 2026-12-08 · issue/PR scan
- https://api.github.com/search/issues?q=lora+bypass+repo:Comfy-Org/ComfyUI+fp8 · primary · 2026-12-08 · FP8 LoRA issues
- https://raw.githubusercontent.com/ideogram-oss/ideogram4/main/src/ideogram4/scheduler.py · primary · 2026-12-08 · schedule (verbatim)
- https://raw.githubusercontent.com/ideogram-oss/ideogram4/main/src/ideogram4/pipeline_ideogram4.py · primary · 2026-12-08 · TE, loop, CFG, decode
- https://raw.githubusercontent.com/ideogram-oss/ideogram4/main/src/ideogram4/latent_norm.py · primary · 2026-12-08 · shift/scale
- https://raw.githubusercontent.com/ideogram-oss/ideogram4/main/src/ideogram4/constants.py · primary · 2026-12-08 · tap layers
- https://raw.githubusercontent.com/ideogram-oss/ideogram4/main/src/ideogram4/sampler_configs.py · primary · 2026-12-08 · presets
- https://raw.githubusercontent.com/ideogram-oss/ideogram4/main/src/ideogram4/autoencoder.py · primary · 2026-12-08 · BN unused in decoder
- https://raw.githubusercontent.com/ideogram-oss/ideogram4/main/src/ideogram4/safety.py · primary · 2026-12-08 · Hive moderation
- https://raw.githubusercontent.com/ideogram-oss/ideogram4/main/docs/pipeline.md and docs/safety.md · primary · 2026-12-08 · pipeline and safety docs
- https://api.github.com/repos/ideogram-oss/ideogram4/issues (list, #14, #14/comments, #21, #24) · primary for existence, community for content · 2026-12-08
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/ideogram4_generate_image.py · primary · 2026-12-08 · initial_sigma, LoRA comments
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/ideogram4/ideogram4_utils.py and sampling_policy.py · primary · 2026-12-08 · sampler internals
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/docs/ideogram4.md · primary · 2026-12-08 · LoRA, sampling docs
- https://api.github.com/search/issues?q=ideogram+repo:kohya-ss/musubi-tuner · primary for titles · 2026-12-08
- https://api.github.com/search/repositories?q=ideogram4+comfyui · secondary · 2026-12-08 · custom-node inventory
- https://github.com/Dragon7108/ComfyUI-BlockGuard · community · 2026-12-08 · safety card detector
- https://github.com/Alexdnk/comfyui-ideogram4-scheduler-fixed · community · 2026-12-08 · schedule claim
- https://github.com/kat3ri/ComfyUI-ideogram4-regional-lora · community · 2026-12-08 · bake vs hook measurement
- https://github.com/ideogram-oss/ComfyUI-Ideogram4 · primary (official org) · 2026-12-08 · README
- https://github.com/MrJackSpade/Ideogram4-Debanner · community · 2026-12-08 · README
- https://github.com/DanrisiUA/ComfyUI-Ideogram4-Enhanced · community · 2026-12-08 · blurb only
