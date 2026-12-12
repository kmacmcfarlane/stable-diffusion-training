---
lane: w5-timestep-cfg-prior
run: 2026-12-12-style-lora-peak-then-fade
date: 2026-12-12
sources: 10
confidence: uncertain
---
# Timestep roles, loss weighting, CFG with a conditional-only adapter, and the base prior

## TL;DR
- Musubi's Ideogram 4 default is read from code: logit-normal t = sigmoid(0.5*ln(pixels/512^2) + 1.5 z), so mean 0.693 at 1024 px, std 1.5. There is no loss weighting and startup rejects any non-default scheme (primary, E1-style code read; well-established).
- Our default spends 67.8% of draws at t>0.5 (noisier than half) and only 6.2% at log-SNR below -6, where the Style-Friendly paper centres its sampler (computed here; the sampler spends 50% there). So the default is already noise-heavy, but not style-friendly-heavy. Computed, G-level inference.
- Disagreement: Style-Friendly says style emerges at HIGH noise and the first ~10% of steps. K-LoRA, a 2025 blending paper and EST-LoRA say content comes early and style or texture comes late. These are different claims (which steps a style prompt matters at inference, versus which noise levels fine-tuning should emphasise). Both are qualitative and E4 at best. Reconciliation: coarse style (palette, composition, brush scale) is set at high noise; fine texture at low noise. A painterly style has both.
- Guidance with a conditional-only adapter multiplies the adapter's delta by the guidance scale: guided = u + w(c + d - u) shifts by w*d (theory, G). A weak adapter is amplified, not masked. The effect is not linear, so a spike can appear or vanish between checkpoints when d is near a threshold. No source found that measures this for a conditional-only LoRA; this is a prediction.
- Flat loss near 0.78 is expected: the flow-matching MSE is dominated by an irreducible noise term, and a style-sized change in it is far below per-step batch-1 noise (G reasoning; no source opened). The cheapest informative metric is a fixed-noise, fixed-sigma-grid loss on a held-out set, reported as LoRA-on minus LoRA-off.
- Cheapest discriminating tests are inference-only: (1) sweep guidance and LoRA multiplier on a spike checkpoint and on a faded one; (2) apply the LoRA only above or below a sigma cutoff. The style-friendly sampling arm is a training run and comes second.
- T-LoRA reports that higher timesteps overfit more in single-image LoRA. That is a different regime (one image) and is G for us.

## Findings

### 1. Musubi / Ideogram 4 timestep sampling and loss, read from code (S6)
Source: kohya-ss/musubi-tuner, main branch, files `src/musubi_tuner/ideogram4_train_network.py`, `src/musubi_tuner/training/trainer_base.py`, `src/musubi_tuner/training/timesteps.py` (primary; raw files fetched 2026-12-12 through a summarising fetcher, so wording is paraphrase, not a verbatim read).
- Parser default is `timestep_sampling="ideogram4_shift"`. The legacy `--ideogram4_timestep_mu` (0.0) and `--ideogram4_timestep_std` (1.0) are hidden and "intentionally ignored". Confidence: well-supported (one fetch).
- `compute_ideogram4_shift_timestep(u, h, w)`: u clamped to [1e-7, 1-1e-7]; mean = base_mean + 0.5*ln(image_pixels/(512*512)) with base_mean 0.0; z = ndtri(u); t = sigmoid(mean + 1.5*z); clamp to [1 - t_max, 1 - t_min] with t_min = 1/(1+e^9), t_max = 1/(1+e^-7.5). Convention comment: t=1 is pure noise. The model receives 1 - t. At 1024x1024, mean = 0.5*ln(4) = 0.693. This matches the operator's stated 0.69.
- Other options in the trainer: uniform, sigmoid (sigmoid_scale*randn), the shift family (shift, flux_shift, flux2_shift, qwen_shift, krea2_shift: t' = t*s/(1+(s-1)t)), `logsnr` (t = sigmoid(-logsnr/2), logsnr ~ N(logit_mean, logit_std)), and `qinglong_flux`/`qinglong_qwen` hybrids that mix a shift branch with logsnr branches (one with mean 5.36, std 1.0). Whether `logsnr` is selectable for Ideogram 4 was not checked (the Ideogram parser may restrict choices). A "style-friendly arm" needs either `logsnr` with mean -6 (in the paper's convention) if allowed, or a small code patch.
- Loss: plain `mse_loss(pred, target, reduction="mean")`; the Ideogram trainer errors unless `--weighting_scheme none`. So no Min-SNR or P2-style weighting is available without patching. Confidence: well-supported.
- Agreement with E2: consistent with the operator's description (new detail: the 6.2% / 67.8% split below).

### 2. Fraction of training at high noise (deliverable 2)
Method: t = sigmoid(m + s z), z~N(0,1), m = 0.693, s = 1.5. P(t > a) = 1 - Phi((logit(a) - m)/s). Log-SNR for flow matching: SNR = ((1-t)/t)^2, so lambda = -2*logit(t) ~ N(-2m, (2s)^2) = N(-1.39, 3.0^2). Computed by a short script (Python math.erf), 2026-12-12; the clamp at t of about 0.0005 and 0.9999 is negligible.

| Threshold | Ours (m 0.69, s 1.5) | Style-Friendly N(-6, 2^2) | Style-Friendly N(-6, 3^2) |
|---|---|---|---|
| t > 0.5 (lambda < 0) | 0.678 | 0.999 | 0.977 |
| t > 0.7 | 0.459 | - | - |
| t > 0.8 | 0.322 | - | - |
| t > 0.9 | 0.158 | - | - |
| t > 0.95 (lambda < -5.9) | 0.067 | about 0.5 | about 0.5 |
| lambda < -2 | 0.419 | 0.977 | 0.909 |
| lambda < -4 | 0.192 | 0.841 | 0.748 |
| lambda < -6 | 0.062 | 0.500 | 0.500 |

Reading: our default is shifted toward noise compared with plain logit-normal(0,1) (which has 0.2% at t>0.95; we have 6.7%), but the Style-Friendly sampler puts roughly 8 times more mass in the very-high-noise region (lambda < -6). Grade: computed from code parameters (G for the interpretation).
Note: Style-Friendly describes the SD3/FLUX default as logit-normal N(0,1) with shift 3, giving lambda ~ N(-2 ln 3, 2^2) = N(-2.2, 2^2). Our N(-1.39, 3^2) is wider and less shifted. Their stated comparison is therefore not our default.

### 3. Which noise levels carry style (deliverable 1)
- **High noise** (Choi et al., arXiv 2411.14793, "Style-Friendly SNR Sampler", WACV 2026; preprint HTML read 2026-12-12; primary, E3-E4): style "predominantly emerges at higher noise levels"; withholding the style prompt for the first 10% of inference steps greatly reduced style alignment, later withholding had little effect. Their fix samples log-SNR ~ N(-6, sigma^2) (sigma >= 2; best 3 for FLUX-dev, 2 for SD3.5-8B), with timestep shifting off. Setup: LoRA rank 32, alpha = rank, Adam 1e-4, 300 steps, batch 1 with 4-step gradient accumulation, 18 reference styles (one image each as I read it; the number of images per style was not stated in the fetched extract), 28 steps at CFG 7.0. Regime: LoRA, flow-matching T2I (SD3.5, FLUX), few-shot, short. Relative to us: new (a different base model, 300 steps, and style-vs-prompt-alignment metrics; no peak-then-fade).
- **Low noise / late steps** (K-LoRA, Ouyang et al., CVPR 2025, arXiv 2502.18461v2; primary, E4): the early steps "reconstruct the object and capture larger texture details", later steps refine details and style texture; supported by qualitative figures only, no quantitative test. Training-free fusion of separately trained subject and style LoRAs on SDXL and FLUX, not a training-schedule result. A 2025 content-style blending paper (arXiv 2511.01355) and EST-LoRA reportedly say the same; seen only as search-result summaries, so secondhand (not opened).
- **B-LoRA / InstantStyle** are about blocks (layers), not timesteps. I did not open them; their relevance here is that style is localised by layer as well as sigma (G).
- **T-LoRA** (Soboleva et al., arXiv 2507.05964, AAAI 2026; abstract and search summary only, not opened in full): higher timesteps overfit more in single-image LoRA; the fix masks high-rank components at noisy timesteps. Regime: one image, so G for 225 images.
- **P2 weighting** (Choi et al. 2022, arXiv 2204.00227; abstract read): only certain noise levels teach rich visual concepts; the abstract does not say which. **SD3** (Esser et al. 2024, arXiv 2403.03206; abstract read): biasing the noise sampling "towards perceptually relevant scales" helps; the abstract does not mention logit-normal, so the parametrisation is not verified here. Min-SNR (Hang 2023) not opened; it is moot here because Ideogram 4 training refuses weighting.
- **Reconciliation (mine, G-level)**: the two camps measure different things. "Style emerges at high noise" is about which inference steps a style conditioning must be present for (global layout, palette, medium); "style is late" is about fine texture and brushwork being added at low noise and about content (object identity) being fixed early so that a subject LoRA must dominate there. No opened source gives a unified account. For a painterly style both layers exist, so neither sampling regime alone can be taken as sufficient.
- Disagreement is not resolved by evidence in the sources opened; both claims rest on qualitative inference-time ablations, and neither is a test on our model.

### 4. CFG with an adapter on the conditional branch only (deliverable 3)
No source opened measures this. Reasoning (G): with guided output u + w(c - u) and c' = c + d (LoRA delta d, u unchanged), the guided shift due to the adapter is w*d, so w = 7 amplifies 7 times what w = 1 would show, and the schedule's drop to 3 on the last steps reduces amplification at low noise by about 2.3 times.
- Not masked: guidance amplifies a weak adapter. But the amplified quantity is d, the change in the conditional prediction only; any style component that the base conditional and unconditional branches share is untouched.
- The LoRA is trained with no guidance in the loss (plain MSE on c'), so it learns to match the data score, not a guided one. At inference the effective target is off-distribution (w times the delta); small changes of d between checkpoints can then give disproportionate changes in outputs, and with fixed seeds the trajectory can flip. This is a mechanism by which a spike can appear (d crosses a visibility threshold at w = 7) or vanish (d shrinks or rotates slightly). Prediction only.
- Style-Friendly evaluates at CFG 7.0 (fixed guidance input 1.0 for FLUX-dev training), consistent with our regime on the guidance value; no evidence on the conditional-only structure.
- Operator note from CLAUDE.md: musubi LoRAs are forward hooks on the conditional DiT only, while ComfyUI merges them; this is covered by the earlier 2026-12-08 run and is out of scope here.
- Versus E2: new. Observation of a spike at a single checkpoint with neighbours plain is consistent with a threshold-like response, but also with noise; not discriminated.

### 5. Why loss is flat and what to watch (deliverable 4)
- G reasoning, no source opened: the flow-matching target v = noise - x0 has large irreducible variance at every t, and per-sample loss varies by sigma by large factors; averaging over random sigma and images at batch 1 swamps a style-sized improvement. The raw loss mean ~0.78 hardly moves because the part of the loss the LoRA can reduce is small and mostly at specific sigma ranges.
- Cheapest informative metric: a fixed validation loss that fixes noise and sigma. Pick 8-16 held-out style images (and 8-16 non-style images from the same base-model distribution), a fixed sigma grid (e.g. 8 values from t of 0.95 down to 0.05), a fixed noise seed per image, and compute MSE with the LoRA on and off. Report delta(sigma) = loss_on - loss_off by sigma bin per checkpoint. Style learning shows as a negative delta on held-out style images at specific sigmas; fade would show delta returning towards zero; breaking would show a positive delta on non-style images. Runs in minutes on one GPU; uses existing checkpoints. Confidence in the design: reasoning only; I did not find a published instance for style LoRAs.

### 6. Base prior pulling back
No source opened measures a prior "pull-back" for LoRA fine-tuning. Candidate reading (G): with plain MSE and no regularisation, no force pulls toward the base apart from the loss itself; the loss has reached a plateau where captions explain the data (w2 territory) and weight decay or low-rank capacity limits (w3) matter. The sigma-weighted view adds one point: 32% of draws at t > 0.8 give little gradient signal for fine style (G), so late training is dominated by mid and low sigmas where the base is already accurate. Not tested.

## Implications (ranked)
1. Run the inference-only tests first on existing r02/r08 checkpoints: guidance sweep (w = 1, 3, 5, 7, and 7-then-3) and LoRA-multiplier sweep (0.5, 1, 1.5, 2) with fixed seeds, on the spike step (1000) and its plain neighbours (750, 1250) and a late faded step. If a multiplier of 1.5-2 or w higher restores the effect at the faded checkpoint, the fade is a small-delta amplitude issue, not a lost style. If the spike disappears at w = 3 or lower, the spike was guidance amplification. Wrong if: the ComfyUI merge differs from the trained hook so multipliers are not comparable (separately covered).
2. Sigma-gated LoRA at inference (apply LoRA only for sigma above or below a cutoff, e.g. t = 0.7, 0.4): shows which noise range the spike's effect lives in, and whether the faded checkpoints lost the high-noise or low-noise part. Needs a ComfyUI node or sampler hook; cost unknown. Wrong if: gating creates artefacts that dominate.
3. Add the fixed-noise per-sigma validation loss (section 5) to checkpoint evaluation for r09/r10; it discriminates fade (delta rising to 0) from noise (jumpy) without image reading.
4. Style-friendly arm as a training run (only after 1-3): same recipe as r02 with log-SNR ~ N(-6, 2^2 to 3^2) via `logsnr` if the Ideogram trainer permits it, else a patch. Our default already has 68% at t>0.5, so expect a modest change; the paper's gain was in 300-step, one-image-per-style runs. Wrong if: the effect there came from short runs that do not transfer to a 225-image, thousand-step regime.
5. Do not change loss weighting: musubi rejects it for Ideogram 4, and no evidence here that weighting affects fade.

## Predictions for our observations
- Spike at 1000 only (r02, 2e-4): either threshold crossing of w*d (guidance) or noise in d; the guidance sweep and a repeated seed (r09) distinguish.
- Fade at 1e-4 over 10,000 steps: with the default sampling, only 6% of training touches lambda < -6; if style needs very high noise, learning of coarse style is slow and little changes in the plateau; a style-friendly arm would then show stronger effect at the same step. If it does not, the timestep hypothesis is weakened.
- Flat 0.78 loss: expected by section 5 regardless of mechanism; carries no information.

## Could not verify
- Full text of Style-Friendly (PDF too large for the fetcher; HTML summary only). Number of images per style and the per-sigma ablations were not confirmed.
- Whether `logsnr` is selectable for Ideogram 4 in the Ideogram trainer parser: not checked.
- SD3's logit-normal and Min-SNR claims: abstracts only (SD3 abstract does not mention logit-normal; Min-SNR not opened).
- B-LoRA, InstantStyle, SPAST, EST-LoRA, arXiv 2511.01355, T-LoRA full text: not opened (search summaries only).
- Any measurement of CFG amplification of a conditional-only LoRA delta; any published fixed-noise validation loss for style LoRAs. Absence in my 3 searches is not evidence of absence.
- Musubi files were read through a summarising fetcher, not a verbatim local clone; the repo copy under the research sidecar's `sources/` holds only some files and not `timesteps.py`.

## Open questions
- Does the ComfyUI merge reproduce the hook's delta d at multipliers other than 1 (w5 test depends on it)? From the 2026-12-08 run.
- Is there a diffusers or SimpleTuner issue reporting style effect that shrinks with more steps and is restored by higher guidance? (w6 territory.)
- Does Ideogram 4's reference sampler schedule put steps densely at high noise, so that "first 10% of steps" corresponds to a different sigma range than in FLUX?

## Sources
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/ideogram4_train_network.py · primary · 2026-12-12 · default sampling, loss, weighting rejection
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/training/trainer_base.py · primary · 2026-12-12 · sampling options (first 100k chars)
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/training/timesteps.py · primary · 2026-12-12 · ideogram4 shift formula
- https://arxiv.org/html/2411.14793 · primary preprint · 2026-12-12 · Style-Friendly sampler
- https://arxiv.org/abs/2411.14793 · primary · 2026-12-12 · abstract
- https://arxiv.org/html/2502.18461v2 · primary preprint (CVPR 2025) · 2026-12-12 · K-LoRA timestep claim
- https://arxiv.org/abs/2403.03206 · primary · 2026-12-12 · SD3 abstract
- https://arxiv.org/abs/2204.00227 · primary · 2026-12-12 · P2 abstract
- https://arxiv.org/html/2507.05964v1 · secondary (search summary only) · 2026-12-12 · T-LoRA
- https://arxiv.org/pdf/2511.01355 · secondary (search summary only) · 2026-12-12 · blending paper, secondhand
