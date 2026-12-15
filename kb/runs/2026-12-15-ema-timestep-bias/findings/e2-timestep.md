---
lane: e2
run: 2026-12-15-ema-timestep-bias
date: 2026-12-15
sources: 14
confidence: well-supported (code facts); contested (which noise levels carry style)
---
# e2: timestep and noise-level bias for style LoRAs

Grades: E3 code/config checkable, E4 reported outcome by a named source, E5 opinion, G general theory.
Line numbers: the fetch tool returned file text without line numbers, so code is cited by file and
function, with "approximate" lines only where the tool gave them. Exact lines: not obtained (see Could not verify).
All code was read on the `main` branch on 2026-12-15.

## TL;DR
- **ai-toolkit "style" biases toward LOW noise; "content" toward HIGH noise.** The cubic sampler
  (`u^3` or `1-u^3`, times the step count) indexes a scheduler whose index 0 is the noisiest step. This is the
  opposite of the Style-Friendly paper's recipe, which pushes style training to HIGH noise. [E3; one read of the
  code, high confidence on the formula, medium on the index direction under non-"linear" timestep types]
- ai-toolkit "balanced" is a uniform draw over indices (plain, no cubic). With timestep_type "linear" that is
  uniform t; no loss weighting is applied in that function. The "style if content bleeds" advice in the how-to
  has no evidence behind it (the post shows no images or metrics). [E3 + E5]
- musubi's Ideogram 4 default `ideogram4_shift` is logit-normal on t with std 1.5 and mean
  `0.5*ln(pixels/512^2)`. At a 1456 px square bucket that is log-SNR about N(-2.1, 3^2): 75.7% of draws at t>0.5 and
  9.6% at log-SNR < -6 (computed). `--discrete_flow_shift` and `--sigmoid_scale` do not apply. [E3 + computed]
- The only direct published evidence for a style-specific noise bias is Style-Friendly SNR Sampler
  (Choi et al., WACV 2026): log-SNR ~ N(-6, 3^2) for FLUX, 300-step rank-32 LoRAs, DINO 0.373 -> 0.478 on FLUX. It
  is a style-transfer benchmark (18 styles, mostly single-reference), not a many-image art LoRA. [E4]
- The literature **contradicts itself on direction**: Style-Friendly says style forms at high noise; a cited
  "three-stage" view (SPAST, secondhand) says low noise "primarily impacts style patterns"; T-LoRA says
  training on the noisiest steps memorises poses and backgrounds. Same word, different meaning (colour and lighting
  vs. texture and brushwork). [E4, contested]
- No source shows timestep biasing fixing identity drift or text damage. For those two problems the evidence is
  absent, not negative. [absence]
- One cheap arm: `--timestep_sampling logsnr --logit_mean -6 --logit_std 3` (Style-Friendly, FLUX setting) against the
  `ideogram4_shift` control, same seed and data. Risk is a composition or background copy, per T-LoRA. Details in 5.

## Findings

### 1. What ai-toolkit and SimpleTuner do in code

**ai-toolkit `content_or_style`** (file `jobs/process/BaseSDTrainProcess.py`, function `process_general_training_batch`,
subsection that picks timestep indices). Source: https://raw.githubusercontent.com/ostris/ai-toolkit/main/jobs/process/BaseSDTrainProcess.py
(primary, 2026-12-15). Only the first 100,000 of 143,417 characters were read; the branch was inside that.
- Config: `content_or_style` default `'balanced'`; `timestep_type` default `'sigmoid'`; `linear_timesteps` default
  False; `min_denoising_steps` 0, `max_denoising_steps` 999. `content_or_style_reg` reads the key
  `'content_or_style'`, so it always equals it. Source: `toolkit/config_modules.py` (primary). [E3]
- Branch `elif content_or_style in ['style','content']`: code comment says "Cubic sampling for favoring later or
  earlier timesteps; for content / structure, it is best to favor earlier timesteps; for style, it is best to
  favor later timesteps" and "this is from diffusers training code". `u = torch.rand(batch)`;
  content: `idx = u**3 * num_train_timesteps`; style: `idx = (1 - u**3) * num_train_timesteps`; then `value_map`
  into `[min_noise_steps, max_noise_steps]` and a clamp to that range. [E3]
- Branch `balanced`: `torch.randint(min_idx, max_idx, (batch,))`; for flowmatch `min_idx = min_noise_steps`,
  `max_idx = max_noise_steps`. Uniform over scheduler indices. [E3]
- Index to timestep: `timesteps = self.sd.noise_scheduler.timesteps[timestep_indices.long()]`. [E3]
- Distribution shape in t: `u^3` has density ~ x^(-2/3)/3 on [0,1]; median of `u^3` is 0.125, so "content" puts
  half of draws in the first 12.5% of indices and "style" half in the last 12.5%. [G, computed]
- Direction: the flowmatch scheduler (`toolkit/samplers/custom_flowmatch_sampler.py`, `set_train_timesteps`) builds
  `timesteps = torch.linspace(1000, 1, N)` for `linear` and `weighted` (descending, index 0 = t 1000 = pure noise).
  So **content = high-noise draws, style = low-noise draws** under `linear`. For `sigmoid` the timesteps are
  `sigmoid(randn)` values mapped to `(1-t)*1000` and sorted descending, so the same direction holds but the
  `u^3` draw now indexes quantiles of that bell, not uniform t. [E3; I did not run it; the tool's summary
  of the scheduler file is the evidence, approximate lines L110-143]
- `timestep_type` options in the scheduler file: `linear`, `weighted`, `sigmoid`, `flux_shift`, `lumina2_shift`,
  `shift` (static `shift*s/(1+(shift-1)*s)` or dynamic mu from sequence length), `lognorm_blend` (75% log-normal
  toward high noise, 25% linear). `fixed_train_sigmas` (step-distilled models) overrides all. [E3]
- Weighting: `get_weights_for_timesteps` exists in the same file with a 1000-entry bell (centre 500) table
  (`linear_timesteps_weights`) and a half-bell variant; `weighted` uses external weight lists. The tool's reading
  of the trainer found no call from `process_general_training_batch`; I did not trace the loss path
  (`linear_timesteps` flag default False). So treat "balanced + linear" as unweighted uniform, unconfirmed. [E3, partial]
- Ideogram 4 in ai-toolkit uses shift 1.0 per `kb/notes/models/ideogram-4.md` (E3 there); not re-checked here.
- The how-to (estylon Substack, community/secondary, 2026-12-15) calls `balanced` "appropriate for a style LoRA that
  still needs to respect composition" and says to lean to `style` if subjects bleed through or lighting flattens.
  It lists `timestep_type: linear` without explanation and shows no images or metrics. [E5]
  https://estylon.substack.com/p/training-an-ideogram-4-style-lora
- **Implication of the code for that advice:** "lean to style" means more low-noise training (fine detail),
  which is not the Style-Friendly direction. Whether it reduces content bleed is unmeasured. [E3 fact, E5 advice]

**SimpleTuner** (primary files, 2026-12-15; only parts of two large files were readable).
- `simpletuner/helpers/training/custom_schedule.py`, `apply_flow_schedule_shift`: static shift if
  `flow_schedule_shift > 0`, else if `flow_schedule_auto_shift` a resolution-dependent `shift = exp(mu)` with mu from
  `calculate_shift_flux`; remap `sigmas*shift / (1 + (shift-1)*sigmas)`. [E3]
- `generate_timestep_weights` (same file): the bias knobs. `timestep_bias_strategy` in {earlier, later, range, none};
  `num_to_bias = int(timestep_bias_portion * num_timesteps)`; biased indices multiplied by
  `timestep_bias_multiplier` (must be > 0); weights normalised to a probability. `earlier` = first indices. [E3]
- `simpletuner/helpers/models/common.py` (the part that was readable, diffusion-blocks helpers): default branch is
  `sigmoid(flow_sigmoid_scale * normal)`; alternatives `flow_use_uniform_schedule`, `flow_use_beta_schedule`
  (Beta with `flow_beta_schedule_alpha/beta`), `flux_fast_schedule`, explicit `flow_custom_timesteps`; shift applied
  after unless custom timesteps. The main `sample_flow_sigmas` and any loss weighting were in unread text. [E3, partial]
- SimpleTuner has no "style/content" switch; the closest are the beta and shift flags and `timestep_bias_*`. Its
  `OPTIONS.md` guidance on style vs content was not retrievable. [absence of what I could read]
- OneTrainer, kohya sd-scripts and DiffSynth: not read. Search results only showed an sd-scripts fork noting
  ai-toolkit's defaults are equivalent to sigmoid sampling (secondhand, unopened). See Could not verify.

### 2. musubi-tuner timestep options for Ideogram 4
Files (primary, `kohya-ss/musubi-tuner` main, 2026-12-15): `src/musubi_tuner/training/trainer_base.py` (functions
`sample_timesteps`, `get_noisy_model_input_and_timesteps`), `training/timesteps.py`, `training/parser_common.py`,
`ideogram4_train_network.py`, `docs/ideogram4.md`.
- `--timestep_sampling` choices: `sigma` (default in the parser; weighting-scheme path), `uniform`, `sigmoid`,
  `shift`, `flux_shift`, `flux2_shift`, `qwen_shift`, `krea2_shift`, `ideogram4_shift`, `logsnr`, `qinglong_flux`,
  `qinglong_qwen`. Ideogram 4 sets `parser.set_defaults(timestep_sampling="ideogram4_shift")`. [E3]
- Flow convention: `noisy = (1 - t)*latents + t*noise`, t=1 is pure noise; target `noise - latents`. The Ideogram 4
  transformer wants the inverse, so `call_dit` maps `model_t = ((1001 - raw_timestep)/1000).clamp(0,1)` for
  `ideogram4_shift` and `logsnr` (set `NOISE_COEFFICIENT_TIMESTEP_SAMPLINGS`). [E3]
- `ideogram4_shift` (`compute_ideogram4_shift_timestep`, `timesteps.py`, approximate lines 12-33): uniform u clamped
  to [1e-7, 1-1e-7], `z = ndtri(u)`, `mean = base_mean(0) + 0.5*ln(pixels/512^2)` with `pixels = (H*16)*(W*16)` from the
  latent grid (`image_patch_size` 16), `std = 1.5`, `t = expit(mean + std*z)`, clamped to about [0.00055, 0.99988]. [E3]
  This is the "resolution shift". Higher resolution raises mean, so more noise.
- Computed from that formula (Python `statistics.NormalDist`, 2026-12-15; it reproduces the KB's 67.8% and 6.2% at
  1024 px):

| bucket (square) | mean | P(t>0.5) | P(log-SNR < -6) | median t |
|---|---|---|---|---|
| 1024 | 0.693 | 67.8% | 6.2% | 0.667 |
| 1456 | 1.045 | 75.7% | 9.6% | 0.740 |

  Log-SNR = -2x where t = sigmoid(x), so default is log-SNR ~ N(-2*mean, 3^2). [G + computed; assumes square bucket]
- `logsnr`: `logsnr ~ N(logit_mean, logit_std^2)`, `t = sigmoid(-logsnr/2)`. Parser defaults `--logit_mean 0.0`,
  `--logit_std 1.0`, so the flags must be passed explicitly. The branch uses no height or width, so **the Ideogram 4
  resolution shift does not apply** under `logsnr`. Whether the [0.00055, 0.99988] clamp is applied on this path: not seen. [E3]
- `sigmoid`: `t = sigmoid(sigmoid_scale * randn)`; `shift`: sigmoid then `t*s/(1+(s-1)t)` with `s = discrete_flow_shift`
  (default 1.0); `--sigmoid_scale` is only used for `sigmoid` and `shift`. For `ideogram4_shift`, neither flag matters
  (consistent with the KB). [E3]
- Range: `--min_timestep` (0-999) and `--max_timestep` (1-1000), divided by 1000. Default: the whole draw is
  rescaled `t*(t_max - t_min) + t_min`, which squeezes the distribution rather than truncating it.
  `--preserve_distribution_shape` uses rejection sampling (up to 1000 tries, then logs a warning and returns unscaled
  values) and keeps the original shape. `--num_timestep_buckets N>=2` is stratified sampling, applied in the
  preserve path; the tool could not confirm its effect in the default path. [E3, partial]
- Weighting: `--weighting_scheme` choices `logit_normal, mode, cosmap, sigma_sqrt, none`; the Ideogram 4 trainer
  raises an error for anything but `none` (`handle_model_specific_args`; also `docs/ideogram4.md`: plain MSE). [E3]
  Loss is therefore unweighted MSE with t drawn from the chosen density; the sampling density is the only lever.
- Legacy knobs `--ideogram4_timestep_mu/std` (0.0 and 1.0) are hidden and ignored. [E3]
- So in musubi the only way to change emphasis for Ideogram 4 is: (a) `logsnr` with mean and std, (b)
  `min/max_timestep` (+ `--preserve_distribution_shape`), (c) `sigmoid`/`shift` families (these lose the
  resolution dependence), (d) bucketing. There is no content/style switch.

### 3. Which noise levels encode style vs content
- **Style-Friendly SNR Sampler** (Choi et al., NeurIPS-track preprint 2411.14793, WACV 2026; primary paper,
  https://arxiv.org/html/2411.14793v3, 2026-12-15): style (colour scheme, layout, illumination) "emerges" at early
  denoising steps, i.e. high noise (low log-SNR). Pre-training samplers (SD3 and FLUX, log-SNR ~ N(-2.2, 2^2) after
  shift k=3) favour object-centric levels. High-SNR levels sharpen object detail. [E4]
  - The paper gives style evidence only. It does not quantify what is at which level for content, and I found no
    content-specific analysis in it. [E4, gap]
- **SPAST** (arXiv 2505.08695, primary paper, text read via pdftotext p. unspecified): says previous methods
  "verified" three stages: high noise mostly content structure; medium both; low noise mostly style patterns.
  Cited from refs [48, 1, 56], so secondhand to me. [E4, secondhand]
- **CRAFT-LoRA** (arXiv 2602.18936, CVPR 2026): activates a content LoRA at early-to-mid steps (layout) and a style
  LoRA at mid-to-late steps (texture, rendering), justified by coarse-to-fine denoising. It is an inference-time
  gating of two LoRAs. I read it only through a search summary. [E4, secondhand summary]
- **T-LoRA** (arXiv 2507.05964, AAAI; https://arxiv.org/html/2507.05964): SDXL LoRAs trained on fixed ranges
  (Fig. 2, qualitative, no numbers): t 800-1000 overfits fastest ("memorization of poses and backgrounds") yet is
  needed for shape and proportion; 500-800 gives richer context and detail but loses shape; 0-500 gives best text
  alignment and diversity but poor concept shape and detail. Single-image customisation, not style. [E4]
- **Contradiction and its reasons:**
  1. Style-Friendly (style at high noise) vs SPAST (style at low noise) vs ai-toolkit's code comment ("for style,
     favor later timesteps"; for flow models that is low noise). They disagree on direction. The likely source is
     the definition: Style-Friendly's style is global colour, lighting, layout; SPAST's "style patterns" is texture
     and brushwork. A painted visionary-art look has both. [G, my reading]
  2. T-LoRA (high noise = memorise composition) cuts against pushing mass toward high noise for a set that repeats
     composition cues. Style-Friendly trained only 300 steps with a single image; T-LoRA also one image. Neither has
     a 225-image set. [E4 + gap]
  3. Style-Friendly's own table has the free parameter: sigma 3 for FLUX (DINO 0.478) vs sigma 2 (0.461); mean
     tested 0 to -8 with the effect appearing near -6. So "high" means very high noise (median t = 0.95), far
     beyond the default 0.74. [E4]
- **No evidence found** that the fraction of draws at any noise level controls identity drift or text rendering. The
  mechanism-3 hypothesis in `peak-then-fade.md` (too little training at style-forming levels) is supported only by
  Style-Friendly for few-step, single-image runs. [absence]

### 4. Shown outcomes (separate from claims)
Shown (numbers or images by the authors):
- Style-Friendly Table 2 (18 StyleDrop styles; DINO / CLIP-I / CLIP-T, authors' numbers): FLUX SD3-sampler
  0.373 / 0.645 / 0.350 -> style-friendly 0.478 / 0.691 / 0.343; SD3.5 0.424 / 0.670 / 0.350 -> 0.489 / 0.698 /
  0.349. Human study, 450 responses per comparison: style alignment vs the SD3 sampler 56.0% win / 9.2% tie / 34.8%
  lose; text alignment 56.5 / 14.0 / 29.5. Rank 4 with the new sampler beats rank 32 with the old on DINO. [E4]
  Setup: LoRA rank 32, alpha = rank, Adam 1e-4, 300 steps, batch 1 x accumulation 4, FLUX guidance 1.0 in training;
  offset noise (0.1) scored DINO 0.452 vs 0.489 on SD3.5. Their stated limits: slightly lower CLIP-T, omitted
  subtle object details (a toy's small teeth), prompt sensitivity. [E4]
  Caveats: the authors' own metric choice; DINO measures similarity to the reference, so it rewards copying; 18
  styles from one benchmark; no many-image set; no identity or text-rendering metric.
- T-LoRA Fig. 2: qualitative outputs per timestep range (above). [E4]
- ai-toolkit `content_or_style`: no published comparison found. The estylon guide and the cited RunComfy pages show no
  side-by-side results (estylon page read; RunComfy pages only seen as search snippets). [absence]

Claims only (no outcome shown):
- "Lean to `style` if content bleeds" (estylon); "timestep type/bias changes whether a LoRA is global style or
  identity/detail" (RunComfy Z-Image guide, snippet only, unopened); the three-stage division (SPAST, citing others);
  CRAFT-LoRA's gating rationale. [E5 / secondhand]

### 5. Recommended cheap A/B arm for musubi
**Arm B ("style-friendly high-noise")** vs **Arm A = current run** (`--timestep_sampling ideogram4_shift`, the default).
Everything else identical, including `--seed`, dataset, LR and schedule, save cadence, 1456 buckets:

```
--timestep_sampling logsnr --logit_mean -6 --logit_std 3
```
(Add nothing for `--sigmoid_scale` or `--discrete_flow_shift`; both are ignored. Do not pass `--weighting_scheme`; it errors.)

What it does (computed, G): t = sigmoid(-logsnr/2). Draws at log-SNR < -6 go from 9.6% to 50%; median t from 0.74
to 0.95; P(log-SNR > 0) (the lowest-noise half of the schedule) from 24% to 2.3%. The resolution shift is bypassed.
Note this is far more extreme than Ideogram's default and than anything tested on Ideogram 4; if one wants a
milder step, `--logit_mean -4 --logit_std 3` gives 25% below -6 (computed). The faithful reproduction of the paper
is -6 / 3 (FLUX setting; sigma 2 for SD3.5).

Predictions (E5 / G, none measured):
- Style strength at a given step: up, if Style-Friendly transfers to a 225-image set (E4 for 300-step single-image only).
- Identity drift in portraits at late checkpoints: unknown. T-LoRA predicts more memorisation of
  poses and backgrounds (so possibly more drift of composition); Style-Friendly predicts less content leakage
  because low-noise detail gets fewer updates. Treat as a coin flip.
- Title text damage at strength >= 1.0: text is small, high-frequency structure formed at mid/low noise. Starving
  those levels (2% of draws) means the LoRA rarely sees them, so it may change them less, or it may leave
  text un-anchored. Unknown; Style-Friendly's own text-alignment CLIP-T dipped slightly (0.343 vs 0.350 on FLUX).
- Murky CFG-1 output: no basis in the sources.

Confirm if (same fixed seeds and prompts, judged in the operator's ComfyUI per the repo's working agreement, at
two guidance levels, on at least two adjacent checkpoints and a second training seed, as in `peak-then-fade.md`):
- transfer-prompt style strength at an earlier step is >= the control's best step, and
- portrait identity, title-text legibility at strength 1.0, and anchor-render similarity to the training set are not
  worse than the control at the matched step.

Kill if: either seed shows composition or background copied from training images on dataset-like prompts, or text or
identity is worse at matched steps, or style is no stronger (then the high-noise starvation did nothing useful).
Optional diagnostics that need no extra training: `--log_loss_stats`; a fixed-noise per-sigma-bin held-out loss
(design in the KB, not implemented here).

Arm to avoid as the first test: porting ai-toolkit "style" to musubi. It means low-noise emphasis; musubi has no
switch, and `--min_timestep`/`--max_timestep` with `--preserve_distribution_shape` is the nearest tool. Evidence
for that direction is only the code comment and CRAFT-LoRA's gating.

## Could not verify
- Exact line numbers for every code citation: the fetch tool gave no numbers; only approximate lines for two files.
  Reproduce with `grep -n` on a clone.
- ai-toolkit: whether `linear_timesteps` / `get_weights_for_timesteps` weights are applied in the loss for
  Ideogram 4 (not traced); whether 100% of the `content/style` branch behaves as described under `sigmoid` timesteps;
  last 43,417 characters of `BaseSDTrainProcess.py` were not read.
- SimpleTuner: `sample_flow_sigmas`, the default shift and weighting scheme, and OPTIONS.md prose on style vs content
  (truncated in the fetch).
- musubi: whether the logsnr path applies the t clamp, and how bucketing acts in the default (non-preserve) path.
- OneTrainer, kohya sd-scripts, DiffSynth timestep options: not read.
- CRAFT-LoRA, RunComfy and the Conditional Balance (CVPR 2025) paper: only search summaries seen, not opened.
  B-LoRA, StyleDrop, InstantStyle are block/parameter-level methods and I found no timestep content in them; not opened.
- Any published image comparison for ai-toolkit `content_or_style`, or for timestep bias on a many-image art-style
  LoRA: searched twice, none found.
- Whether the Style-Friendly effect transfers to Ideogram 4 (no source tests it).

## Sources
- https://raw.githubusercontent.com/ostris/ai-toolkit/main/jobs/process/BaseSDTrainProcess.py · primary · 2026-12-15 · content_or_style branches (partial read)
- https://raw.githubusercontent.com/ostris/ai-toolkit/main/toolkit/config_modules.py · primary · 2026-12-15 · defaults
- https://raw.githubusercontent.com/ostris/ai-toolkit/main/toolkit/samplers/custom_flowmatch_sampler.py · primary · 2026-12-15 · timestep_type, weights, index direction
- https://raw.githubusercontent.com/ostris/ai-toolkit/main/toolkit/models/base_model.py · primary · 2026-12-15 · checked, no relevant logic
- https://raw.githubusercontent.com/bghira/SimpleTuner/main/simpletuner/helpers/training/custom_schedule.py · primary · 2026-12-15 · shift and bias weights
- https://raw.githubusercontent.com/bghira/SimpleTuner/main/simpletuner/helpers/models/common.py · primary · 2026-12-15 · sigmoid/beta/uniform (partial)
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/training/trainer_base.py · primary · 2026-12-15 · sampling branches, ranges
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/training/timesteps.py · primary · 2026-12-15 · ideogram4 shift formula, weighting
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/training/parser_common.py · primary · 2026-12-15 · flag defaults/help
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/ideogram4_train_network.py · primary · 2026-12-15 · defaults, model_t, weighting guard
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/docs/ideogram4.md · primary · 2026-12-15 · docs claims
- https://arxiv.org/html/2411.14793v3 · primary paper · 2026-12-15 · Style-Friendly SNR Sampler
- https://arxiv.org/html/2507.05964 · primary paper · 2026-12-15 · T-LoRA timestep ranges
- https://arxiv.org/pdf/2505.08695 · primary paper (pdftotext, `pdf/e2-1.txt`) · 2026-12-15 · SPAST three-stage claim (secondhand)
- https://estylon.substack.com/p/training-an-ideogram-4-style-lora · community/secondary · 2026-12-15 · the how-to's advice
- Local: kb/notes/practices/peak-then-fade.md, kb/notes/models/ideogram-4.md · 2026-12-15 · context and KB figures
