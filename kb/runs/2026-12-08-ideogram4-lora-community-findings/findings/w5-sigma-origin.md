---
lane: w5-sigma-origin
run: 2026-12-08-ideogram4-lora-community-findings
date: 2026-12-08
sources: 27
confidence: well-supported
---
# Origin of the Ideogram 4 first sigma 1.004, and ComfyUI's two-model guider

Method note: every file was read through WebFetch of raw.githubusercontent.com or the GitHub REST API. WebFetch returns a model-written summary, so "literal search" results below are the summariser's answer to a literal-string question, not a byte-level grep. That is the main residual uncertainty (see Could not verify). Reference repo pinned to its only branch, `main` = commit 990fe1c4e950bb9e9dc90e01c0ad98ba434f83c2 (2026-06-30). ComfyUI pinned to master head 4bfb6f835adb046b3759a8cf7d1049f1bd07eb66 (2026-12-09T03:50Z UTC, as fetched 2026-12-08 local). musubi-tuner read at `main` (2026-12-08) and at the introducing commit. Grades: E3 = read in source, anyone can re-read. "vs E2" = relation to the operator's local claim.

## TL;DR

- The reference starts at sigma 0.99988 (model time t = 1/(1+e^9) = 1.234e-4), not 1.004. No `1.004`, `0.004`, `initial_sigma` or first-step override exists in any of the 14 text files on the sampling and docs path of the reference tree at 990fe1c4 (the only branch). E3, contradicts the E2 claim "reference first sigma is 1.004". High confidence; residual risk is the summariser-based search.
- 1.004 is musubi-tuner's own default. It came in as commit 4e0b45dd "add init sigma" (2026-06-11, no message body), part of PR #966 "Add Ideogram 4 FP8 support", merged 2026-06-17 as 513b689e. It is the default in both `ideogram4_generate_image.py` and `ideogram4_train_network.py` (training samples), still on main. E3.
- The stated reason is getting past the safety filter, not matching the reference. In the PR #966 thread the PR author wrote (2026-06-14) "To filter out as much interference as possible from the safety filter, I changed the init sigma to 1.004", then "I modified the init sigma step by step to bypass the built-in censorship weights", and (2026-06-17) "--initial_sigma=1.004(avoid safety filter)". The same thread admits a cost: "the first step deviates from the original reasoning path". Neither the docs nor the code comments give a reason. E3 for the quotes (one thread, one author).
- musubi's override is not a clean "sigma 1.004" either. It sets only step 0's `t_val = 1.0 - 1.004 = -0.004`, keeps unit-variance noise, and so lengthens the first Euler step by 0.0041. A ComfyUI patch that sets `sigmas[0] = 1.004` also scales the starting noise by 1.004 (`CONST.noise_scaling`). So the local patch probably matches neither the reference nor musubi exactly. E3 for the code, derived for the comparison.
- ComfyUI's guider (`DualModelGuider` / `Guider_DualModel`, `comfy_extras/nodes_custom_sampler.py`) combines the two DiTs as `uncond + (cond - uncond) * cfg`, which is algebraically the reference's `gw*pos + (1-gw)*neg`. The unconditional DiT runs image-only on a null conditioning. The cfg default is 4.0, and cfg 1 skips the unconditional pass. E3.
- The guider itself takes one constant cfg. Per-step guidance is still possible natively: the `CFGOverride` node (same file) sets `guider.cfg` over an inclusive sigma range given in percent. With shift 1.0 that range is sigma = 1 - percent. For V4_DEFAULT_20 at 1024², the two polish steps start at about sigma 0.175 and 0.101, and the last main step at about 0.246. So a cfg-3.0 override with start_percent of about 0.80 and end_percent 1.0 reproduces the 7→3 schedule (my arithmetic, E3-derived).
- ComfyUI's `Ideogram4Scheduler` uses the same formula and clamps as the reference, including the 0.5·ln(pixels/512²) resolution shift. Its first sigma is 0.99988. Its last sigma is forced to 0.0, where the reference ends at t = 0.99945 (sigma 5.5e-4). E3, agrees with round-1 w2.
- Doc drift inside the reference: `docs/pipeline.md` describes noise at t=1, with polish steps "near t=0" and the unconditional pass as `dit(zeros, …)`. The code uses the opposite time convention (t≈0 is noise; ComfyUI's comment "Reference time (0=noise..1=clean)") and a separate `unconditional_transformer`. The code is authoritative; the docs are not a basis for a first-sigma claim. E3.

## Findings

### D1. Reference tree: every occurrence of 1.004 / initial sigma / t<0 / sigma>1

Tree listing (https://api.github.com/repos/ideogram-oss/ideogram4/git/trees/main?recursive=1; primary; retrieved 2026-12-08): `truncated: false`, 46 entries. `/branches` lists one branch, `main` at 990fe1c4e950bb9e9dc90e01c0ad98ba434f83c2 (latest commit "Misc docs cleanup and corrections to text prompting (#34)", 2026-06-30). The summariser reported the tree's own `sha` as that same commit SHA. A tree SHA normally differs from the commit SHA, so I rely on the commit SHA only.

Files checked at 990fe1c4, each asked for the literal strings `1.004`, `0.004`, `initial_sigma`/`initial`, `sigma`:

| File | 1.004 | 0.004 | initial_sigma | Notes |
|---|---|---|---|---|
| `src/ideogram4/pipeline_ideogram4.py` | none | none | none | no "sigma" at all; no three-decimal literal; first-step special case: none; t clamp/offset: none |
| `src/ideogram4/scheduler.py` | none | none | none | only the logit-normal schedule (below) |
| `src/ideogram4/sampler_configs.py` | none | none | none | presets set num_steps, guidance_schedule, mu, std only |
| `run_inference.py` | none | none | none | no "sigma", "initial", "timestep"; default preset `V4_QUALITY_48` |
| `src/ideogram4/modeling_ideogram4.py` | none | none | none | t embedded as `1e4 * t`, no offset or clamp |
| `src/ideogram4/constants.py` | none | none | none | 5 constants, none time-related |
| `src/ideogram4/latent_norm.py` | none (incl. inside longer numbers) | none | none | 2×128 floats |
| `src/ideogram4/quantized_loading.py` | none | none | none | NF4/FP8 loaders |
| `src/ideogram4/__init__.py` | none | none | none | imports only |
| `docs/pipeline.md` | none | none | none | "sigma" only as the logit-normal (mu, sigma) parameter name |
| `docs/inference.md` | none | none | none | presets and guidance only |
| `docs/model_architecture.md` | none | none | none | "Euler flow-matching, logit-normal schedule, asymmetric CFG" |
| `docs/development.md`, `docs/prompting.md`, `README.md` | none | none | none | — |

Not literally searched: `autoencoder.py`, `caption_verifier.py`, `magic_prompt.py`, `safety.py`, `magic_prompt_system_prompts/v1.txt`, `pyproject.toml`, `.pre-commit-config.yaml`, licences, images. None is imported into the denoising loop (the loop's inputs come from `scheduler.py` and `sampler_configs.py`; round-1 w2 read `autoencoder.py` and `safety.py` for other reasons). Absence on the sampling path is evidence of absence; absence in those last files is untested.

How the reference first step is built (E3, quoted from source):
- `scheduler.py` `LogitNormalSchedule`: `logsnr_min: float = -15.0`, `logsnr_max: float = 18.0`. `__call__` computes `z = ndtri(t)`, `t_ = expit(mean + std*z)`, `t_ = 1 - t_`, `t_min = 1/(1+exp(0.5*logsnr_max))`, `t_max = 1/(1+exp(0.5*logsnr_min))`, `return t_.clamp(t_min, t_max)`. So t_min = 1/(1+e^9) = 1.234e-4 and t_max = 1/(1+e^-7.5) = 0.99945.
- `get_schedule_for_resolution`: `mean = known_mean + 0.5*log(num_pixels/known_pixels)` with known 512×512; the pipeline calls it with `known_mean=mu, std=std`.
- `make_step_intervals`: `torch.linspace(0.0, 1.0, num_steps + 1)`.
- Loop (`pipeline_ideogram4.py`): `for i in range(num_steps - 1, -1, -1)`, `t_val = schedule(step_intervals[i + 1])`, `s_val = schedule(step_intervals[i])`, `z = z + v * (s_val - t_val)`, starting from `z = torch.randn(...)` (unit variance).
- First step: `t_val = schedule(1.0)`. ndtri(1) = +inf, so expit = 1, t_ = 0, clamped to 1.234e-4. In sigma terms (sigma = 1 - t) that is 0.99988. No t below 0 or sigma above 1 can arise: the clamp bounds every value to [1.234e-4, 0.99945].

Time convention: the code has t≈0 at noise (the loop integrates t upward from 1.2e-4 to 0.99945). `docs/pipeline.md` says "we start from pure Gaussian noise `z_1` and integrate backward to `z_0` (the clean image)" and puts polish steps "near `t=0`". The docs are inverted relative to the code. The docs pseudocode also writes the unconditional pass as `v_uncond = dit(zeros, z, t)`, while the code calls a separate `self.unconditional_transformer`. E3; a docs-vs-code disagreement, and the code wins.

### D2. musubi-tuner's `--initial_sigma` default: origin and rationale

- Current code (kohya-ss/musubi-tuner main, retrieved 2026-12-08; primary): `ideogram4_train_network.py` has `parser.add_argument("--initial_sigma", type=float, default=1.004, help="override the first denoising sigma for sampling")`, passed as `initial_sigma=args.initial_sigma`. No per-sample-prompt override exists (`do_inference` reads only `sampler_preset` and `seed` per prompt). `ideogram4_generate_image.py` has the same default (help "override the first denoising sigma"). E3.
- Mechanism (`src/musubi_tuner/ideogram4/ideogram4_utils.py`, main): `generate_images(..., initial_sigma: Optional[float] = None)`. In the loop, `if i == 0 and initial_sigma is not None: t_val = 1.0 - float(initial_sigma)`. The Euler update `z = z + v * (s_val - t_val)` uses the overridden t_val, and `s_val` is unchanged. Initial `z = torch.randn(...)` is not scaled. So on step 0 the model sees t = -0.004, the time embedding sees 1e4·t = -40 instead of +1.23, and the step is 0.0041 longer. CFG is the reference formula `v = gw_i*pos_v + (1.0 - gw_i)*neg_v`; per-step guidance is taken from the preset (`guidance_schedule[num_steps - 1 - step]`). There is no code comment giving a reason. E3.
- Introducing commit: 4e0b45ddfaebe44ea5128b522aa222aff4b13e55, message "add init sigma" with no body, authored 2026-06-11. It changes 8 files and adds the `initial_sigma` argument (default 1.004) to the generator and the trainer, the step-0 override in utils, the doc lines, and a unit test `test_generate_images_initial_sigma_overrides_first_timestep`. It is commit 21 of 30 on PR branch `codex/ideogram4-fp8-adaptation`. PR #966 "Add Ideogram 4 FP8 support" was merged 2026-06-17T11:59:21Z as 513b689e09b0788df862fa9861e1d5fb6f7da025. The squash message lists the bullet "add init sigma" next to "Match official Ideogram 4 sampling decode". The init-sigma bullet itself makes no "official" claim. Later commits to `ideogram4_utils.py` (3647b20d #975, a167bf62 #977, b3f3d65d 2026-09-27) did not change the default (the main file still shows it). E3.
- Stated rationale (PR #966 issue comments, 37 in total; primary for the record, community-grade as an argument; retrieved 2026-12-08). Usernames are omitted; "PR author" is the account that opened the PR, inferred by the summariser from context:
  - 2026-06-14T12:09Z, PR author: "To filter out as much interference as possible from the safety filter, I changed the init sigma to 1.004"
  - 2026-06-14, PR author (summarised quote, exact position not verified): "The downside is that the first step deviates from the original reasoning path."
  - 2026-06-14T15:34Z, PR author: "I modified the init sigma step by step to bypass the built-in censorship weights."
  - 2026-06-15, a non-member commenter: says bypassing safety filters this way "is based on community testing".
  - 2026-06-16, PR author: "Now even natural language can be trained correctly, even with init_sigma=1.004."
  - 2026-06-17T12:01Z, PR author: "--initial_sigma=1.004(avoid safety filter)"
  - The PR body does not mention sigma. `docs/ideogram4.md` (main) states only that `--initial_sigma` "overrides the first denoising sigma (default `1.004`)", with no reason given, in English or Japanese.
- Reading: 1.004 is a heuristic meant to avoid the model drawing its learned "blocked" card (see w2 § safety card). It was tuned by hand, and its author says it moves step 0 off the model's trained path. No measurement of the effect on block rate or image quality appears in what I read. E3 for what was said; E5 for whether it works.

### D3. ComfyUI's guider and schedule for Ideogram 4 (at 4bfb6f83)

- `comfy_extras/nodes_ideogram4.py` defines only `Ideogram4Scheduler` (steps 20, 1024×1024, mu 0.0, std 1.75). It has no guider and no per-step guidance, and `1.004` does not occur. `ideogram4_sigmas`: `mean = mu + 0.5*log(w*h/(512*512))`, `u = linspace(0,1,n+1)`, `sigmas = (1 - _logit_normal_schedule(u, mean, std)).flip(0)`, `sigmas[-1] = 0.0  # clamp leaves ~6e-4; force full denoise`. The schedule function carries the comment "Reference time (0=noise..1=clean)" and uses the same clamp form as the reference. Round-1 w2 recorded the constants as equal. So the first sigma is 0.99988 and the last is 0.0, where the reference's last is 5.5e-4. E3.
- `comfy/ldm/ideogram4/model.py`: `timesteps = 1.0 - timesteps`, and both branches return the negated backbone output. There is no clamp or offset. With CONST `calculate_denoised = x - out*sigma` and Euler `x + d*(sigma_next - sigma)`, the step is algebraically the reference's `z + v*(s - t)` (my derivation). E3.
- `DualModelGuider` node (`nodes_custom_sampler.py`, `is_experimental=True`, display "Dual Model CFG Guider"): inputs `model` (positive), optional `model_negative`, `positive`, `cfg` (default 4.0, 0-100), optional `negative`. A missing negative becomes `[[None, {}]]` with the source comment "null cond -> no cross_attn -> model runs image-only". If no `model_negative` is wired, it falls back to a plain `CFGGuider(model)`, so the same (LoRA'd) model does both passes. E3.
- `Guider_DualModel.predict_noise`: the cond pass runs on the main model. If `uncond_inner is None` or (cfg ≈ 1 and `disable_cfg1_optimization` is not set), it returns cond (the "cfg1 optimization", 5aa71b9b, 2026-06-05). Otherwise it runs the uncond pass on the negative model and calls `cfg_function(..., self.cfg, ...)`, reading `self.cfg` on every call. The uncond model is only prepared in `outer_sample` when cfg is not ≈1. E3.
- CFG formula (`comfy/samplers.py` `cfg_function`, default branch): `cfg_result = uncond_pred + (cond_pred - uncond_pred) * cond_scale`, applied to denoised predictions. Because it is affine with weights summing to 1, it equals the reference's velocity-space `gw*pos + (1-gw)*neg`. Custom `sampler_cfg_function` and post-cfg hooks can change it. E3.
- Per-step guidance: the guider holds one float. The `CFGOverride` node (same file; "Override cfg to a fixed value over a [start, end] percent (sigma) range. With multiple overrides, the one nearest the sampler wins on overlap.") registers a `WrappersMP.PREDICT_NOISE` wrapper. That wrapper takes `guider = executor.class_obj` and sets `guider.cfg` while `sigma_lo <= sigma <= sigma_hi`, where `sigma_hi = percent_to_sigma(start_percent)` and `sigma_lo = percent_to_sigma(end_percent)`. It restores the value afterwards. `ModelSamplingDiscreteFlow.percent_to_sigma` returns `time_snr_shift(shift, 1 - percent)`, which is 1 - percent at shift 1.0 (round-1 w2: Ideogram4 `sampling_settings` shift 1.0, multiplier 1.0). E3. Whether CFGOverride was tested with `Guider_DualModel` is not stated. It should work by construction, because it mutates `.cfg` and that guider reads `self.cfg` per call, but I did not run it. One edge: if the guider's own cfg is 1.0, the uncond model is never loaded, and an override to 3.0 would then return cond only.
- Polish-step sigmas for V4_DEFAULT_20 at 1024² (mean = 0 + 0.5·ln 4 = 0.693, std 1.75; hand arithmetic, about ±0.001). A step is evaluated at its starting sigma. The step starting at sigma(u=0.15) ≈ 0.246 is the last gw-7 step. The steps starting at sigma(u=0.10) ≈ 0.175 and sigma(u=0.05) ≈ 0.101 are the two gw-3 polish steps. A `CFGOverride` with cfg 3.0, start_percent between about 0.76 and 0.82 (sigma 0.18-0.24), and end_percent 1.0 reproduces the reference schedule on the DualModelGuider set to cfg 7.0. Derived, not run.
- Noise scaling (`comfy/model_sampling.py` `CONST.noise_scaling`): `sigma*(s*noise) + (1-sigma)*latent_image`. With an empty latent and a patched first sigma of 1.004, the starting latent is 1.004·noise, whereas musubi starts from unit noise at t = -0.004. This holds if the patch replaces `sigmas[0]`; how the operator's patch was written is not known to me. Whether Ideogram4 uses the CONST/flow sampling class was taken from round-1 w2's reading of `supported_models.py`, not re-read here.

### D4. Verdict

The reference starts at sigma 0.99988 (t = 1.234e-4), the same as stock ComfyUI with `Ideogram4Scheduler`. 1.004 is a musubi-tuner choice, introduced in commit 4e0b45dd and argued in PR #966 as a way to get past the safety filter. **E3, contradicts** the E2 claim "reference first sigma is 1.004". This confirms round-1 w2's attribution, and now also gives the commit and the stated rationale.

Sibling: w6-recipe-configs owns published training configs, including any `--initial_sigma` set in them. Not covered here.

## Implications

1. **Revert the local 1.004 patch, or relabel it.** The "reference-correct" ComfyUI pipeline should start at 0.99988, which is stock behaviour. As patched, it matches neither the reference nor musubi exactly: noise is scaled by 1.004, and musubi uses unit noise. This is wrong only if a non-public Ideogram build uses 1.004, and no public evidence of one exists.
2. **Treat r01-r07 trainer samples as a different sampler.** They were drawn with t = -0.004 on step 0, a mechanism tuned to dodge the blocked card, which its author says departs from the trained path. On top of that, trainer samples use the LoRA'd DiT for the negative pass by default (w2). For r08, judge style on reference-schedule ComfyUI renders. If training samples are kept, set `--initial_sigma` to 0.99988 or compare both. This is wrong if 1.004 turns out to improve fidelity rather than just reduce block rate, which nobody has measured.
3. **Add the polish steps to the evaluation graph.** Use DualModelGuider at cfg 7.0, with `model_negative` wired to the base unconditional DiT, plus `CFGOverride` cfg 3.0 at start_percent of about 0.8 and end_percent 1.0. A constant cfg differs from the reference on the last two steps. This is wrong if CFGOverride does not reach `Guider_DualModel` in practice; check that with one seed and the per-step cfg logged.
4. **If the blocked card is a problem in evaluation, a first-sigma tweak is an option rather than a reference behaviour.** Measure block rate and style at 0.99988 against 1.004 on fixed seeds before adopting it. The only support for it is one PR thread.
5. **The last-sigma difference (0 against 5.5e-4) is a small divergence.** Leave it unless A/B evidence says otherwise.

## Could not verify

- A byte-level grep of the reference tree. GitHub code search needs auth, and WebFetch returns summaries. `autoencoder.py`, `caption_verifier.py`, `magic_prompt.py`, `safety.py`, `v1.txt`, `pyproject.toml` and `.pre-commit-config.yaml` were not literally searched. They are not on the sampling path.
- The exact position and author of the PR #966 comment "The downside is that the first step deviates from the original reasoning path": the summariser listed it in the first pass but not in the second, structured pass.
- Whether `CFGOverride` has been exercised with `Guider_DualModel`; the commit that introduced `CFGOverride` (5aa71b9b mentions "Fix CFG Override tooltip", so it predates 2026-06-05).
- Ideogram4's ComfyUI model-sampling class (CONST/flow), taken from round-1 w2.
- Any measurement of what 1.004 does to block rate or image quality.

## Open questions

- Does 1.004 actually lower the blocked-card rate, and at what style cost? This needs our own fixed-seed A/B, because no source measures it.
- How exactly does the operator's ComfyUI patch set 1.004 (sigma list edit, or model-time offset)? That decides whether the starting noise was also scaled.
- Is a reference-faithful `sigmas[-1] = 5.5e-4` ending worth testing? Probably not.

## Sources

- https://api.github.com/repos/ideogram-oss/ideogram4/git/trees/main?recursive=1 · primary · 2026-12-08 · full tree listing (46 entries, not truncated)
- https://api.github.com/repos/ideogram-oss/ideogram4/branches · primary · 2026-12-08 · single branch main at 990fe1c4
- https://api.github.com/repos/ideogram-oss/ideogram4/commits?per_page=5 · primary · 2026-12-08 · head commit and date
- https://raw.githubusercontent.com/ideogram-oss/ideogram4/990fe1c4e950bb9e9dc90e01c0ad98ba434f83c2/src/ideogram4/pipeline_ideogram4.py · primary · 2026-12-08 · loop, CFG, noise init, literal search
- https://raw.githubusercontent.com/ideogram-oss/ideogram4/990fe1c4e950bb9e9dc90e01c0ad98ba434f83c2/src/ideogram4/scheduler.py · primary · 2026-12-08 · schedule, clamps, resolution shift
- https://raw.githubusercontent.com/ideogram-oss/ideogram4/990fe1c4e950bb9e9dc90e01c0ad98ba434f83c2/src/ideogram4/sampler_configs.py · primary · 2026-12-08 · presets (verbatim)
- https://raw.githubusercontent.com/ideogram-oss/ideogram4/990fe1c4e950bb9e9dc90e01c0ad98ba434f83c2/run_inference.py · primary · 2026-12-08 · CLI defaults, literal search
- https://raw.githubusercontent.com/ideogram-oss/ideogram4/990fe1c4e950bb9e9dc90e01c0ad98ba434f83c2/src/ideogram4/modeling_ideogram4.py · primary · 2026-12-08 · timestep embedding
- https://raw.githubusercontent.com/ideogram-oss/ideogram4/990fe1c4e950bb9e9dc90e01c0ad98ba434f83c2/src/ideogram4/constants.py · primary · 2026-12-08 · literal search
- https://raw.githubusercontent.com/ideogram-oss/ideogram4/990fe1c4e950bb9e9dc90e01c0ad98ba434f83c2/src/ideogram4/latent_norm.py · primary · 2026-12-08 · literal search
- https://raw.githubusercontent.com/ideogram-oss/ideogram4/990fe1c4e950bb9e9dc90e01c0ad98ba434f83c2/src/ideogram4/quantized_loading.py · primary · 2026-12-08 · literal search
- https://raw.githubusercontent.com/ideogram-oss/ideogram4/990fe1c4e950bb9e9dc90e01c0ad98ba434f83c2/src/ideogram4/__init__.py · primary · 2026-12-08 · literal search
- https://raw.githubusercontent.com/ideogram-oss/ideogram4/990fe1c4e950bb9e9dc90e01c0ad98ba434f83c2/docs/pipeline.md · primary · 2026-12-08 · pseudocode, doc time convention
- https://raw.githubusercontent.com/ideogram-oss/ideogram4/990fe1c4e950bb9e9dc90e01c0ad98ba434f83c2/docs/inference.md, docs/model_architecture.md, docs/development.md, docs/prompting.md, README.md · primary · 2026-12-08 · literal search (5 files)
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/ideogram4/ideogram4_utils.py · primary · 2026-12-08 · initial_sigma mechanism, CFG, Euler
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/ideogram4_train_network.py · primary · 2026-12-08 · default 1.004 for training samples
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/docs/ideogram4.md · primary · 2026-12-08 · doc wording, no rationale
- https://api.github.com/repos/kohya-ss/musubi-tuner/commits?path=src/musubi_tuner/ideogram4/ideogram4_utils.py · primary · 2026-12-08 · file history
- https://api.github.com/repos/kohya-ss/musubi-tuner/commits/513b689e09b0788df862fa9861e1d5fb6f7da025 · primary · 2026-12-08 · squash commit bullets
- https://api.github.com/repos/kohya-ss/musubi-tuner/commits/4e0b45ddfaebe44ea5128b522aa222aff4b13e55 · primary · 2026-12-08 · introducing diff
- https://api.github.com/repos/kohya-ss/musubi-tuner/pulls/966 and /pulls/966/commits · primary · 2026-12-08 · PR metadata, branch commit list
- https://api.github.com/repos/kohya-ss/musubi-tuner/issues/966/comments · primary record / community content · 2026-12-08 · stated rationale
- https://api.github.com/repos/Comfy-Org/ComfyUI/commits?per_page=1 · primary · 2026-12-08 · master head 4bfb6f83
- https://raw.githubusercontent.com/Comfy-Org/ComfyUI/master/comfy_extras/nodes_ideogram4.py · primary · 2026-12-08 · scheduler node
- https://raw.githubusercontent.com/Comfy-Org/ComfyUI/4bfb6f835adb046b3759a8cf7d1049f1bd07eb66/comfy_extras/nodes_custom_sampler.py · primary · 2026-12-08 · DualModelGuider, Guider_DualModel, CFGOverride
- https://raw.githubusercontent.com/Comfy-Org/ComfyUI/4bfb6f835adb046b3759a8cf7d1049f1bd07eb66/comfy/samplers.py and comfy/model_sampling.py · primary · 2026-12-08 · cfg_function, cfg1 skip, percent_to_sigma, CONST
- https://raw.githubusercontent.com/Comfy-Org/ComfyUI/4bfb6f835adb046b3759a8cf7d1049f1bd07eb66/comfy/ldm/ideogram4/model.py and https://api.github.com/repos/Comfy-Org/ComfyUI/commits?path=comfy_extras/nodes_custom_sampler.py · primary · 2026-12-08 · timestep flip, guider history
