---
lane: w1-optimizer-noise-averaging
run: 2026-12-12-style-lora-peak-then-fade
date: 2026-12-12
sources: 19
confidence: contested
---
# w1 - Optimizer noise, early transients, weight averaging

## TL;DR
- No source measures checkpoint-to-checkpoint fluctuation for LoRA or diffusion fine-tuning at batch 1. All fluctuation theory (SDE views) is pre-training or generic image/language training: grade G. The size of a spike from noise alone is unknown, and the literature cannot say whether it is 250 steps wide. (established as a gap)
- The SDE literature supports only a direction: stationary fluctuation grows with LR and shrinks with batch (noise scale ~ LR*N/B for SGD; square-root LR-batch scaling for Adam). Batch 1 at 2e-4 is the high-noise corner. G; agrees in direction with r02 (2e-4 spike) vs r08 (1e-4 flat), but also fits any LR-dependent mechanism. (well-supported)
- Adam's second-moment timescale is ~1/(1-beta2) = 1000 steps at beta2=0.999, and Ma & Yarats suggest a warmup of ~2/(1-beta2) = 2000 steps. Our default is no warmup (musubi `--lr_warmup_steps` default 0, `--lr_scheduler` default constant, read from code). Step 1000 sits inside that window. That is an inference from G sources, not evidence of cause. (uncertain)
- Catapult and edge-of-stability results are full-batch or large-batch, for plain GD or Adam; their transients act in the first tens to few thousand steps in the cited settings. Neither maps cleanly to batch 1 with a zero-initialised LoRA B matrix. G. (uncertain)
- musubi-tuner has NO in-training EMA, but it ships `lora_post_hoc_ema.py` (Karras post-hoc style power-function EMA, or a plain linear-beta EMA, over saved LoRA files). It needs no code to test mechanism 1 on existing checkpoints. Read from code. (established)
- Evidence that EMA/SWA/averaging helps in fine-tuning or LoRA specifically: none found for diffusion LoRA. Model soups (fine-tuned CLIP/ViT, classification) are the nearest fine-tuning result: G for us. (well-supported absence)
- Averaging helps more with high LR and wide checkpoint spacing (LLM pre-training, 2306.03241) and EMA length optimum depends strongly on guidance and LR (EDM2). Both suggest averaging is plausible but length-tuned; no transfer to LoRA is shown. G.
- Cheapest discriminating test: offline post-hoc EMA / plain average of the saved r02 checkpoints around step 1000, render on transfer prompts; plus r09 reseed and a denser cadence. See Findings 5.

## Findings

### 1. Fluctuation between nearby checkpoints at batch 1, constant LR
- Smith & Le: SGD as an SDE has noise scale g = eps(N/B - 1) ~ eps*N/B (eps = LR, N = train-set size, B = batch); steady-state noise grows with LR and falls with batch. arXiv 1710.06451 abstract, primary, retrieved 2026-12-12. Regime: SGD, image classification, from-scratch. Grade G. Direction agrees with E2 (higher LR spikes); magnitude not transferable.
- Malladi et al.: SDE approximations for RMSprop and Adam; square-root scaling rule (adjust Adam hyperparameters like LR with sqrt of batch change). arXiv 2205.10287 abstract, primary, retrieved 2026-12-12. Regime: vision and language training, not LoRA. Grade G. Implies Adam noise at fixed LR grows as batch shrinks, only ~sqrt, so batch 1 vs 4 is a factor ~2 in the effective-LR sense (my reading of the rule, not a quote).
- SWA (Izmailov 2018): with constant or cyclical LR, SGD iterates wander around a region; averaging them reaches flatter points with better generalisation. arXiv 1803.05407 abstract, primary, retrieved 2026-12-12. Regime: CIFAR/ImageNet CNNs, from scratch. G. This is the standard statement that constant-LR iterates are noisy excursions around an average.
- Diffusion-specific: "Large Diffusion Models Need More Than EMA" (arXiv 2610.22945, preprint, abstract only, retrieved 2026-12-12) reports constant-LR EMA keeps the most parameter variability of three stabilisers tested (decay+EMA, Schedule-Free); regime: large diffusion pre-training. G. Numbers not in abstract.
- Magnitude and width: no source gives checkpoint-to-checkpoint output variation in step terms for LoRA. Reasoning only (my inference, ungraded): Adam beta1=0.9 averages gradients over ~10 steps, so per-step gradient noise decorrelates in tens of steps; an excursion 250 steps wide (and gone by +250) needs slower modes, e.g. v-hat (timescale ~1000) adapting, or a slow drift in a low-curvature direction. Pure white batch-1 noise alone would be expected to give more jitter than a single smooth 250-wide bump, so the single isolated peak argues weakly against "pure noise" unless the style readout is a thresholded, high-gain function of the weights. Untested.
- Our E2 comparison: r02 strong at 1000, plain at 750 and 1250 (3 points, 250 apart). Under noise, a reseed (r09) is expected to peak somewhere else or not at all; under a transient, the peak should recur near the same step. New vs E2: this gives the reseed a prediction, but no outside number says how likely a peak is.

### 2. Evidence that averaging helps (fine-tuning / LoRA specifically)
| Source (tier) | Regime | Claim | Grade for us |
|---|---|---|---|
| Karras et al. post-hoc EMA, arXiv 2312.02696 (peer-reviewed CVPR 2024; read via ar5iv, partial) | diffusion pre-training, ImageNet-512, EDM2 | EMA length can be chosen after training; optimum shifts to longer EMA with training length; optimum drops as LR rises; depends very strongly on guidance (very short EMA, ~1.5-2%, best with guidance); no fine-tuning experiments seen in text read | G |
| LCSC, arXiv 2404.02241 (preprint v3, abstract only) | diffusion/consistency pre-training, CIFAR-10/ImageNet-64 | linear combination of saved checkpoints with searched coefficients improves FID; claims good weights lie in a basin not reachable by SGD but reachable by averaging; EMA comparison not stated in the abstract (a search snippet says EMA is called suboptimal; secondhand) | G |
| LAWA, arXiv 2209.14981 (abstract) | ResNet50/ImageNet, RoBERTa/WikiText; averages k latest end-of-epoch checkpoints | saves dozens of epochs of progress | G |
| Early weight averaging with high LR, arXiv 2306.03241 (abstract) | LLM pre-training, 125M-12B | gains larger at high LR and wider checkpoint gaps; beats EMA and SWA; diffusion experiments not confirmed in abstract | G |
| Model soups, arXiv 2203.05482 (ICML 2022, abstract) | fine-tuning CLIP/ALIGN/ViT-G; classification | averaging fine-tuned models from different hyperparameters beats best single; ViT-G soup 90.94% top-1 | G (fine-tuning, but classification, full FT, ImageNet-scale) |
| Search for LoRA/diffusion fine-tuning averaging (web search 2026-12-12) | - | no study testing EMA or checkpoint averaging on diffusion LoRA found | absence, not proof |
- Reading: averaging is credible as a smoother of noisy constant-LR trajectories (agrees with mechanism 1) and the benefit grows with LR (agrees with r02 at 2e-4). But averaging wide-spaced checkpoints would also dilute a real, narrow-in-step effect; the EDM2 result says optimal EMA width is tuned, not default. None of this is E3 for LoRA.
- Caveat on direction: if the 1000-step effect is a real feature the optimiser passed through, averaging 750/1000/1250 attenuates it. An average that stays plain does not show noise; it is also what a real narrow peak gives. This is why the reseed and the dense cadence matter (below).

### 3. Early transients and step scales
- Adam warm-up: Ma & Yarats (arXiv 1910.04209, abstract) argue untuned linear warmup of ~2/(1-beta2) iterations matches RAdam, and attribute the need to update magnitude, disputing RAdam's variance rectification story. For beta2=0.999: ~2000 steps. G (from-scratch training). Our runs: warmup 0 (musubi `parser_common.py`, default `--lr_warmup_steps` 0, `--lr_scheduler` constant). So the first ~1000-2000 steps have a poorly estimated v-hat at full LR; step 1000 is inside this window. New vs E2 (we had not varied warmup); cheap to test.
- Bias correction itself only fixes the first moments' initial zero bias over roughly the first 1/(1-beta) steps (10 for beta1, 1000 for beta2); I could not open the Adam or RAdam papers' texts, so this timescale statement is standard knowledge, ungraded (G).
- RAdam (Liu 2019): not opened this lane; cited only through Ma & Yarats' summary (secondhand).
- Catapult (Lewkowycz 2020, arXiv 2003.02218, abstract only): phase transition at large LR where loss first grows then falls into flatter regions; thresholds not in the abstract. Regime: wide networks, GD. G. Occurs in the first few to tens of steps in their setups (not verified here), far earlier than step 1000.
- Edge of stability (Cohen 2021, arXiv 2103.00065, abstract): full-batch GD, sharpness hovers just above 2/eta, non-monotone short-term loss, long-term decrease. Adaptive variant (arXiv 2207.14484 abstract): preconditioned sharpness stabilises at 38/eta for Adam with beta1=0.9, mostly in full/large batch, "similar behavior in minibatch training especially as batch size grows" so weak at batch 1. G. They predict loss oscillation, not a one-off style-transfer peak, and none was measured on LoRA.
- Net: Adam warm-up absence is the only transient whose natural step scale (~10^3) matches 1000 steps. The others act earlier (catapult) or need large batch (EoS). New, uncertain; the plain average loss ~0.78 gives no signal either way.

### 4. Trainer support (read from code)
- musubi-tuner, main as of retrieved 2026-12-12 (latest commit f8a1b037, dated 2026-09-27 per GitHub API): `training/parser_common.py` has no EMA argument (fetched and queried; no 'ema' line); `training/trainer_base.py` contains hook stubs only: `on_post_optimizer_step` docstring says "Use for EMA updates", i.e. a hook exists, no implementation found in the part read (file truncated at 100,000 of ~105,000 characters). `hv_train_network.py` has no EMA or average. Defaults read: `--lr_scheduler` constant, `--lr_warmup_steps` 0, `--max_grad_norm` 1.0, `--seed` None, `--optimizer_type` empty (user supplied). Primary.
- musubi-tuner `src/musubi_tuner/lora_post_hoc_ema.py`: merges LoRA safetensors files post hoc. Args: positional files, `--no_sort`, `--beta` 0.95, `--beta2` (end beta, linear schedule), `--sigma_rel` (switches to power-function EMA per the cited paper's algorithm 2), `--output_file`. Files sorted by mtime unless `--no_sort`; merged = merged*beta + new*(1-beta); alphas must match; metadata from the newest file. Added 2025-06-11 to 2025-06-14 (commits 02e24bf9, 719f3d4f, 396c8588). Primary. Caveat: it uses the index t of the file in the list, so it assumes evenly spaced saves and is not Karras's least-squares reconstruction from snapshots (my reading of the description; code not read line by line). The Ideogram 4 doc (`docs/ideogram4.md`) says nothing on EMA.
- ai-toolkit (ostris): `toolkit/ema.py` ExponentialMovingAverage, default decay 0.995, optional num_updates warm ramp min(decay, (1+n)/(10+n)); no LoRA-specific logic. Example config `config/examples/train_lora_flux_24gb.yaml` has `ema_config: use_ema: true, ema_decay: 0.99` with the comment that EMA "will smooth out learning, but could slow it down" (same example: lr 1e-4, adamw8bit, batch 1, 2000 steps). Primary; whether EMA applies to LoRA params in the trainer was not verified.
- SimpleTuner `documentation/OPTIONS.md`: `--use_ema`, `--ema_decay` (0.999 cited as example), `--ema_update_interval`, `--ema_device` (default cpu), `--ema_warmup_steps` (default 0), `--init_lora_ema`, so EMA state is saved with LoRA checkpoints; defaults for use_ema/decay not stated; LoRA EMA support inferred only. Primary, partial.
- Note for decision: at batch 1 with save every N steps, a post-hoc EMA over saves of spacing 250 has effective window of several saves; with beta=0.95 default the effective window is ~20 saves, far too long for 250-step spacing (inference).

### 5. Predictions and discriminating tests
Mechanism 1 (noise excursion):
- Predicts: reseed (r09) moves or loses the peak; adjacent checkpoints at 50-step spacing around 1000 show a rough, non-smooth effect over step; offline average of 750-1250 yields a weaker, plain-ish or intermediate style; lowering LR (r08, 1e-4) or batch growth (gradient accumulation) reduces spikes; cosine decay settles (agrees with E2: cosine runs plain, r08 flat).
- Cheapest tests: (a) save every 50-100 steps over 600-1400 in a repeat and render fixed-seed transfer prompts, to see width and ruggedness; (b) post-hoc EMA / plain average of the existing r02 saves with the musubi script, render; (c) r09 reseed; (d) same LR with gradient accumulation 4 (no memory cost) to cut noise.
Mechanism 2 (early transient / no warmup):
- Predicts: peak recurs near the same step in reseeds, shifted with beta2 (e.g. beta2=0.99 or 0.9999 moves the timescale), and vanishes with a warmup of ~1000-2000 steps; peak not due to LR level alone, so constant 1e-4 might peak later.
- Cheapest tests: (a) r09 with new seed only; (b) same run with `--lr_warmup_steps` 1000 or 2000; (c) beta2 0.99 variant.
Joint reading: reseed peak position near 1000 in both -> transient or real dynamics; scattered or absent -> noise. Averaging test result alone cannot split these (see Finding 2 caveat).

## Implications (ranked)
1. Run r09 reseed AND log a dense-cadence save window (50-100 steps) around 750-1500; this is the only test that separates noise from transient. Wrong if the style readout is too seed-sensitive for one reseed to be informative; use two seeds.
2. Treat a single-checkpoint spike as noise-or-transient, not a recommended checkpoint, until a reseed repeats it. Needs: confirmation that spikes do not repeat.
3. Use the existing `lora_post_hoc_ema.py` on saved checkpoints as a free offline probe before changing any training code. Needs: evenly spaced saves; choose `--beta` / `--sigma_rel` for a window of ~3-5 saves, not the 0.95 default.
4. Add a warmup arm (1000-2000 steps) at 2e-4. Wrong if the peak is caused by something not LR-ramp related (captions, w2) or if warmup merely delays the peak.
5. Do not expect EMA/averaging to fix a "fade": averaging smooths noise but does not increase a style effect that never accumulates; the evidence base is pre-training and classification fine-tuning (G).

## Could not verify
- Karras 2312.02696 full text (PDF over 10 MB limit; read ar5iv excerpt only; numeric optimum per model size not obtained).
- LCSC's comparison to EMA (abstract only; EMA statement is from a search snippet, secondhand).
- Adam, RAdam and Cohen full texts; Lewkowycz thresholds; time scales of catapult in steps.
- Whether musubi `trainer_base.py` last ~5,000 characters hold EMA code; no 'ema' in parser_common or hv_train_network; the Ideogram trainer file `ideogram4_train_network.py` was not opened.
- Whether ai-toolkit applies EMA to LoRA parameters (only the generic class and config example read).
- Any measured checkpoint-to-checkpoint fluctuation for LoRA/diffusion fine-tuning (searched; none found).
- Sibling territory noted: seed-to-seed variance reports belong to w6; LoRA scale/LR (w3); timestep sampling noise (w5).

## Open questions
- Step width of a noise excursion for LoRA at 2e-4 batch 1: only the dense-cadence run answers it.
- Does zero-init LoRA B plus Adam without warmup produce a transient near beta2-timescale? Needs an ablation, not literature.
- Do Adam 8-bit states (blockwise quantised) change the v-hat timescale? Not researched.

## Sources
- /musubi repo: https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/lora_post_hoc_ema.py · primary · 2026-12-12 · post-hoc EMA script
- https://api.github.com/repos/kohya-ss/musubi-tuner/commits?path=src/musubi_tuner/lora_post_hoc_ema.py · primary · 2026-12-12 · script dates
- https://api.github.com/repos/kohya-ss/musubi-tuner/git/trees/main?recursive=1 · primary · 2026-12-12 · file list (truncated)
- https://api.github.com/repos/kohya-ss/musubi-tuner/commits?per_page=1 · primary · 2026-12-12 · head commit
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/training/parser_common.py · primary · 2026-12-12 · defaults
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/training/trainer_base.py · primary · 2026-12-12 · hooks, scheduler
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/hv_train_network.py · primary · 2026-12-12 · no EMA
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/docs/ideogram4.md · primary · 2026-12-12 · no EMA text
- https://raw.githubusercontent.com/ostris/ai-toolkit/main/toolkit/ema.py · primary · 2026-12-12
- https://raw.githubusercontent.com/ostris/ai-toolkit/main/config/examples/train_lora_flux_24gb.yaml · primary · 2026-12-12
- https://raw.githubusercontent.com/bghira/SimpleTuner/main/documentation/OPTIONS.md · primary · 2026-12-12
- https://ar5iv.labs.arxiv.org/html/2312.02696 · secondary mirror of primary · 2026-12-12 · post-hoc EMA
- https://arxiv.org/abs/2404.02241 · primary abstract · 2026-12-12 · LCSC
- https://arxiv.org/abs/2209.14981 · primary abstract · 2026-12-12 · LAWA
- https://arxiv.org/abs/1803.05407 · primary abstract · 2026-12-12 · SWA
- https://arxiv.org/abs/2306.03241 · primary abstract · 2026-12-12 · early averaging high LR
- https://arxiv.org/abs/2203.05482 · primary abstract · 2026-12-12 · model soups
- https://arxiv.org/abs/2610.22945 · primary abstract (preprint) · 2026-12-12 · EMA vs schedule-free in diffusion
- https://arxiv.org/abs/1710.06451 , https://arxiv.org/abs/2205.10287 , https://arxiv.org/abs/1910.04209 , https://arxiv.org/abs/2003.02218 , https://arxiv.org/abs/2103.00065 , https://arxiv.org/abs/2207.14484 · primary abstracts · 2026-12-12 · SDE noise scale, Adam SDE, warmup, catapult, EoS, adaptive EoS
