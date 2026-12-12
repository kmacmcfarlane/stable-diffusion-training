---
lane: l1-musubi-code-facts
run: 2026-12-12-style-lora-peak-then-fade
date: 2026-12-12
sources: 16
confidence: established
---
# musubi-tuner code facts for Ideogram 4 style-LoRA runs r09/r10 (verbatim local read)

Corpus: kohya-ss/musubi-tuner, commit f8a1b03794a49239a3539015075f5123d6c07d66 (2026-09-27), shallow
clone, read locally on 2026-12-12. All paths are repo-relative and every citation is `path:line` at
that commit. These are code facts read line by line (S6), not README claims. On grading: the KB
scale (E3/E4/E5/G) grades borrowed empirical results. A code fact here is tagged **code**. A
consequence derived by arithmetic or reasoning from code is tagged **inference** and is G until a
run measures it. Each item notes whether it agrees with round 1 (w1, w3, w5), corrects it, or is new.

## TL;DR

- **Post-hoc EMA defaults are a trap with only a few checkpoints (code, plus arithmetic on that code).** `lora_post_hoc_ema.py` treats each *file* as one EMA step. Default `--beta 0.95` puts 70-86% of the weight on the **oldest** file when given 4-8 files. `--sigma_rel` mode gives the oldest file weight 0. Any `--sigma_rel` ≥ ~0.2887 crashes, because no non-negative root exists. A plain mean of N files is not reachable with any flag setting. New vs w1.
- **The script averages `lora_down` and `lora_up` separately (code).** The result is (mean B)(mean A), not mean(BA). Nothing in it is architecture-specific: it is key-wise over safetensors, needs identical keys and matching alphas, and so works on Ideogram 4 LoRA files from one run. Averaging across seeds (different A init) is not a weight-space average of the adapters (inference).
- **Trainer samples and reference inference use different CFG, and the LoRA sits in different branches (code).** Trainer samples default to single-DiT CFG: the negative branch is the *LoRA-patched* conditional DiT on an encoded empty prompt. Reference inference uses a separate unconditional DiT with no LoRA. A prompt-independent LoRA shift therefore enters trainer samples at about 1x. In reference CFG it enters scaled by the guidance weight (7 for 18 of 20 steps): an inference, unmeasured. So trainer samples cannot judge spike strength the way reference renders do.
- **No in-training EMA, no caption dropout and no rsLoRA for Ideogram 4 (code; evidence of absence by grep).** EMA exists only in the FLUX.2 Self-Flow trainer. There is no caption- or text-dropout key anywhere in the dataset config or the Ideogram trainer. LoRA+ **does** exist (`network_args loraplus_lr_ratio=`), which corrects w3's "could not determine".
- **Scale = alpha/rank (code; agrees with w3).** Rank 64/alpha 64 and rank 32/alpha 32 both have scale 1.0, so rank 64 is not step-matched (w3's inference stands). The defaults are `--network_alpha` 1 and dim 4 when unset.
- **Warmup needs a scheduler change (code; new).** `--lr_scheduler constant` with `--lr_warmup_steps` > 0 raises a ValueError. Use `constant_with_warmup`. The defaults are constant / 0 warmup / `--max_grad_norm` 1.0 (agrees with w1).
- **One `--seed` drives everything (code; new).** LoRA A init, DataLoader shuffle, per-epoch bucket shuffle, timestep draws and noise all come from it. A reseed (r09) changes all of them together, and init cannot be varied apart from data order without a code change. Trainer sampling saves and restores the torch RNG, so the sampling cadence does not perturb training.
- **Weight decay: when `optimizer_args` is empty, the trainer passes no `weight_decay` to `bnb.optim.AdamW8bit` (code).** bitsandbytes' own default is not determinable from the clone: it is not vendored and not installed here.
- **Ideogram 4 timestep sampling (code; refines w5).** The default `ideogram4_shift` ignores `--sigmoid_scale` and `--discrete_flow_shift`, with std fixed at 1.5. The other samplers are selectable. `--min/max_timestep` linearly squeeze the distribution unless `--preserve_distribution_shape` is set. `--num_timestep_buckets` stratifies and works with `ideogram4_shift`. Any `--weighting_scheme` other than none is rejected.

## Findings

### D1. LoRA scale, rank/alpha, LoRA+, dropout options

- The scale is `alpha / lora_dim`, and alpha None or 0 means alpha = rank (`src/musubi_tuner/networks/lora.py:93-94`). The forward pass returns `org + lora_up(lora_down(x)) * multiplier * scale` (`lora.py:193`). **code**, agrees with w3.
- Init: `lora_down` gets Kaiming-uniform (a=√5) and `lora_up` gets zeros (`lora.py:75-76`), so the adapter starts exactly at the base. **code**, agrees with w3.
- Defaults: `--network_alpha` is 1 (`training/parser_common.py:560-565`). `create_network` uses dim 4 when `--network_dim` is None and alpha 1.0 when alpha is None (`networks/lora.py:428-431`). **code**.
- Rank 64/alpha 64 vs 32/32: both have scale 1.0. Rank 64 doubles the trainable parameters per module and keeps the per-unit scale, so the effective update is not matched to 32/32. Holding scale·√rank would need alpha ≈ 45 at rank 64 under rsLoRA reasoning (inference, G, from w3's sources). **code** for the scale; **inference** for the effect.
- rsLoRA (alpha/√r): **absent**. No `rslora`, `rank_stabil` or `sqrt` scaling option exists in `networks/lora.py` (grep, also across `src/`). The only `sqrt` in the file is the Kaiming `a=math.sqrt(5)`. Workaround: set `--network_alpha` by hand. **code**, absence.
- LoRA+: **present**. `--network_args "loraplus_lr_ratio=<x>"` (`networks/lora.py:490-497`) puts every `lora_up` parameter in a param group with lr × ratio (`lora.py:798-822`). Not set by default. **code**, corrects w3's open item.
- Dropout options, all off by default:
  - `--network_dropout` is neuron dropout on the `lora_down` output (`parser_common.py:566-571`, default None; applied at `lora.py:177-179`).
  - `rank_dropout=` and `module_dropout=` go through `--network_args` (`lora.py:445-451`, default None). Rank dropout rescales by 1/(1-p) (`lora.py:181-186`). Module dropout skips the whole LoRA for a module at that step (`lora.py:168-171`).
  - All three act only when `self.training` is true. **code**.
- Max-norm option: `--scale_weight_norms <v>` (`parser_common.py:590-595`, default None). After each step it rescales `up` and `down` by √ratio wherever ‖BA·scale‖ > v (`networks/lora.py:920-965`, called at `training/trainer_base.py:2221-2225`). It is a direct cap on adapter norm. **code**, new.
- Ideogram 4 targets: modules inside `Ideogram4TransformerBlock`, with `adaln_modulation` excluded by default. That leaves attention qkv/o and feed-forward w1-3 (`networks/lora_ideogram4.py:12, 25-33`). **code**.

### D2. Optimizer, clipping, scheduler, seed

- `get_optimizer` builds kwargs only from `--optimizer_args` (`training/trainer_base.py:230-235`). For `AdamW8bit` it calls `bnb.optim.AdamW8bit(trainable_params, lr=lr, **optimizer_kwargs)` (`trainer_base.py:247-250`). With empty args it passes **no** `weight_decay` and no betas, so bitsandbytes' signature defaults apply. Those defaults are not in the clone: `pyproject.toml:10` lists `bitsandbytes` unpinned, and the package is not installed in this environment. **code**. bnb's value is under Could not verify.
- Every LoRA parameter (A and B alike) sits in one param group at `--learning_rate` unless LoRA+ is set (`lora.py:798-835`). So weight decay, when given, applies to both A and B. **code**.
- `--max_grad_norm` defaults to 1.0 (`parser_common.py:324-329`). The clip runs on the network's trainable params every sync step when the value is non-zero (`trainer_base.py:2212-2214`). **code**, agrees with w1.
- `--lr_scheduler` defaults to `constant` and `--lr_warmup_steps` to 0. An int is a step count; a float below 1 is a fraction of training (`parser_common.py:334-345`; conversion at `trainer_base.py:350-352`).
- For `constant`, any non-zero warmup **raises** "does not require num_warmup_steps" (`trainer_base.py:369-372, 417-418`). Warmup therefore needs `constant_with_warmup` (`trainer_base.py:423-424`), or linear, cosine, rex and the like. **code**, new.
- `--learning_rate` defaults to 2e-6 and `--max_train_steps` to 1600 (`parser_common.py:323, 164`). Both are moot when set explicitly. **code**.
- Seed: `--seed` defaults to None and is then replaced by `random.randint(0, 2**32)`. `accelerate.utils.set_seed(args.seed)` runs in `_init_session` (`trainer_base.py:1585-1587`). `train()` calls `_init_session` first, then `_build_dataset`, then `_build_network` (order in `trainer_base.py:1463-1510`). **code**.
- What the seed drives, every path read:
  - LoRA A init: `kaiming_uniform_` on the global torch RNG, after `set_seed` (`lora.py:75`).
  - Data order: the dataset seed is `random.randint(0, 2**31)` drawn after `set_seed` (`dataset/config_utils.py:359-363`). Each epoch reseeds Python `random` with `seed + epoch` before shuffling buckets (`dataset/image_video_dataset.py:671-674`; `dataset/bucket.py:200-206`). The DataLoader also has `shuffle=True` on the torch RNG (`trainer_base.py:1766-1773`).
  - Timesteps: `torch.rand` on the device (`trainer_base.py:618-620, 642-644`), or stratified pools drawn with Python `random` when bucketing is on (`dataset/bucket.py:208-236`).
  - Noise: `torch.randn_like(latents)` (`trainer_base.py:2182`).
  - There are no separate seeds for these streams. **code**, new.
- Trainer sampling saves and restores the CPU and CUDA torch RNG around the sample loop (`trainer_base.py:917-923, 948-950`), so sample prompts with fixed seeds do not change the training noise stream. **code**, new.

### D3. Timestep sampling and loss weighting for Ideogram 4

- The default is `ideogram4_shift`, set by `parser.set_defaults(timestep_sampling="ideogram4_shift")` (`ideogram4_train_network.py:364`). The common default `sigma` is overridden (`parser_common.py:443-462`).
- The formula: t = sigmoid(0.5·ln(pixels/512²) + 1.5·z), z ~ N(0,1), clamped to roughly [5.5e-4, 0.99988] (`training/timesteps.py:12-34`). At 1024² the mean logit is 0.693. The base mean (0) and std (1.5) are hard-coded keyword defaults. No CLI flag reaches them: the call at `trainer_base.py:644` passes only u, h and w. **code**, agrees with w5.
- The flags `--sigmoid_scale` and `--discrete_flow_shift` have **no effect** on `ideogram4_shift`. They are read only in the `sigmoid`, `shift` and `*_shift` branches (`trainer_base.py:636-670`). The legacy `--ideogram4_timestep_mu/std` flags are ignored and suppressed (`ideogram4_train_network.py:383-386`). **code**, new.
- Other choices accepted by the parser: `sigma, uniform, sigmoid, shift, flux_shift, flux2_shift, ideogram4_shift, qwen_shift, krea2_shift, logsnr, qinglong_flux, qinglong_qwen` (`parser_common.py:445-458`). The Ideogram trainer maps each to the model's t-convention through `NOISE_COEFFICIENT_TIMESTEP_SAMPLINGS` (`ideogram4_train_network.py:23-34, 297-303`). **code**.
- Caveat on `krea2_shift`: it is in the direct-sampling set (`trainer_base.py:90-104`) but missing from Ideogram's noise-coefficient set. It falls to the `else` mapping, which shifts model t by 1/1000. The error is negligible, and the schedule was built for another model anyway. **code**, new, minor.
- `logsnr` uses `--logit_mean` and `--logit_std` (defaults 0.0 and 1.0, `parser_common.py:482-493`; `trainer_base.py:672-675`). `sigmoid` uses `--sigmoid_scale` (default 1.0, `parser_common.py:469-474`). `shift` uses `--discrete_flow_shift` (default 1.0, `parser_common.py:463-468`). **code**.
- `sigma` (non-direct path): weighting must be `none` for Ideogram, so u is uniform. It is mapped through `FlowMatchDiscreteScheduler(shift=discrete_flow_shift)` (`trainer_base.py:788-805, 2062`). **code**.
- Bounds: `--min_timestep` and `--max_timestep` (int 0-1000, default None, `parser_common.py:500-511`). By default t is **linearly rescaled** into [min, max], which distorts the shape (`trainer_base.py:730-737`). `--preserve_distribution_shape` uses rejection sampling instead (`trainer_base.py:738-761`). **code**, new.
- `--num_timestep_buckets N` gives stratified u per epoch (`dataset/bucket.py:208-236, 281-284`). The pre-drawn u values pass through the same `ideogram4_shift` transform (`trainer_base.py:618-620, 644`), so the logit-normal shape is kept. The help text calls this a stability aid for small datasets (`parser_common.py:521-533`). That is a docstring claim, not evidence. **code**, new.
- Loss: plain mean MSE on velocity, with target `latents - noise` (`ideogram4_train_network.py:321, 334-340`). A non-`none` `--weighting_scheme` raises a ValueError (`ideogram4_train_network.py:63-66`; also `docs/ideogram4.md:153`). **code**, agrees with w5.
- `--log_loss_stats` logs pred/target RMS, cosine, the zero-pred loss and timestep min/mean/max (`ideogram4_train_network.py:342-359, 380-382`). It is a cheap diagnostic for a fade. **code**, new.

### D4. Caption dropout or unconditional dropout

- **Absent for Ideogram 4.** The dataset config keys are caption_extension, batch_size, num_repeats, resolution, enable_bucket, bucket_no_upscale, image_directory, image_jsonl_file, cache_directory, control_* and video/frame keys (`dataset/config_utils.py:105-150`). None is a dropout key. A grep for `caption_dropout|drop_caption|cfg_dropout` across `src/` and `docs/` finds nothing.
- The only "uncond" training machinery is a MiniMax-H3 guidance-loss probe (`minimax_h3_train_network.py:668, 1775`), which is not caption dropout.
- Ideogram text features are pre-cached per item (`dataset/cache_io.py:524`) and read as `batch["i4_llm_features"]` (`ideogram4_train_network.py:276`). Dropout would need a code change, for example swapping in cached empty-prompt features with probability p inside `call_dit`. **code**, evidence of absence (grep), new.

### D5. EMA

- In-training EMA for Ideogram 4: **none**. Only hook stubs exist (`trainer_base.py:1313-1345`, the docstring says "Use for EMA updates"). The Ideogram trainer overrides none of them (`ideogram4_train_network.py`, whole file, 414 lines). The only implemented EMA in the repo is the FLUX.2 Self-Flow teacher LoRA, `--ema_decay` default 0.999 (`flux_2_train_network_self_flow.py:250-258, 360-365`). **code**, agrees with and completes w1.
- `lora_post_hoc_ema.py` arguments (`lora_post_hoc_ema.py:121-137`):
  - positional `path` (one or more);
  - `--no_sort`;
  - `--beta` (default 0.95);
  - `--beta2` (default None, meaning = beta, a linear ramp from beta to beta2 over the merges);
  - `--sigma_rel` (default None);
  - `--output_file` (required).
- Ordering: files are sorted by **mtime** unless `--no_sort` (`:32-34`). Copying or rsyncing checkpoints can reorder them, so pass `--no_sort` with explicit step order. **code**.
- Recursion: start from `path[0]` and apply `merged = merged·β + new·(1−β)` for each later file (`:46-59, 68-96`). Linear mode uses β_i = beta + (beta2−beta)·i/(N−2) (`:74`). Power mode uses β_t = (1−1/t)^(γ+1) with t = i+1 starting at 1 (`:69-72`), and γ is the largest non-negative root of the paper's cubic (`:16-25`). **code**.
- Effective per-file weights: computed in this lane by reimplementing lines 16-25 and 68-74 in a scratch script. **inference** from code, exact arithmetic.

  | files (oldest→newest) | setting | weights |
  |---|---|---|
  | 6 | default beta 0.95 | .774 .041 .043 .045 .048 .050 |
  | 8 | default beta 0.95 | .698 then .037-.050 each |
  | 6 | sigma_rel 0.05 | 0 0 0 0 .018 .982 |
  | 6 | sigma_rel 0.10 | 0 0 .001 .017 .153 .830 |
  | 6 | sigma_rel 0.20 | 0 .011 .064 .161 .296 .468 |
  | 6 | sigma_rel 0.28 | 0 .152 .190 .208 .220 .230 |
  | 6 | beta 0.5, beta2 0.9 | .151 .151 .202 .216 .180 .100 |

  - In power mode the first file always gets weight 0, because β at t=1 is 0.
  - sigma_rel ≥ 0.2887 (= 1/√12) leaves no non-negative real root, and `.max()` on an empty array raises.
  - γ → 0 (sigma_rel → 0.2887) tends to a uniform mean of files 2..N. Passing the first file twice approximates a uniform mean of all files (inference).
  - Because one file is one step, the sigma_rel values are not comparable to the paper's per-optimizer-step values. Saves every 250 steps give a far coarser "step". Agrees with w1's caveat and quantifies it.
- Tensor handling:
  - Every floating tensor key is averaged, `lora_down` and `lora_up` separately (`:93-96`).
  - `.alpha` keys must match (`:80-86`).
  - Non-float tensors are skipped, and a missing key raises KeyError (`:88-98`).
  - The output keeps the oldest file's dtypes (`:100-103`) and the **newest file's metadata**, so `ss_steps` shows the last step (`:36-43, 105-110`).
  - Nothing names an architecture, so it applies to Ideogram 4 LoRA files unchanged as long as the keys match. **code**.
- Factor averaging is not ΔW averaging (inference, G). With A_i ≈ A_0 within one run, (ΣwB)(ΣwA) ≈ Σw(BA) up to cross terms in the drift of A. Across seeds, A_0 differs, so averaging r08 with r09 files would mix unrelated bases. Averaging ΔW properly needs a merge-then-SVD tool. `merge_lora.py` and `qwen_extract_lora.py` exist but were not read (sibling scope / not asked).

### D6. Saving and trainer-side sampling

- `--save_every_n_steps` (default None) saves `<name>-<step>` when global_step % N == 0 (`parser_common.py:630-635`; `trainer_base.py:2237-2249`). `--save_last_n_steps` prunes older files (`training/train_utils.py:119-129`). `--save_state` / `--save_state_on_train_end` also save accelerate state, including the optimizer (`parser_common.py:660-670`), and `--resume` restarts from it (`parser_common.py:622`). `--network_weights` initialises the adapter from a saved LoRA without optimizer state (`parser_common.py:548-550`; `trainer_base.py:1740-1742`). Saved precision defaults to fp32 (`parser_common.py:204-211`). **code**.
- Sampling triggers: `--sample_every_n_steps`, `--sample_at_first`, `--sample_every_n_epochs`, `--sample_prompts` (`parser_common.py:284-305`; `training/sampling_prompts.py:169-180`). **code**.
- **Default sample size is 256×256** unless a prompt sets `--w/--h` (`trainer_base.py:958-959`). Make sure sample prompts set 1024. **code**, new.
- Ideogram `do_inference` discards `sample_steps`, `guidance_scale`, `cfg_scale` and `discrete_flow_shift` (`ideogram4_train_network.py:179`). The schedule comes only from `--sampler_preset` (default `V4_DEFAULT_20`, `:378`; per-prompt `sampler_preset` key only in .toml/.json prompt files, `:182`, `sampling_prompts.py:141-151`).
- Preset `V4_DEFAULT_20`: 20 steps, guidance 7 for 18 steps then 3 for 2, schedule mean 0 and std 1.75. `V4_QUALITY_48` uses std 1.5 (`ideogram4/sampler_configs.py:10-29`). **code**.
- `--initial_sigma` defaults to 1.004 in the trainer (`ideogram4_train_network.py:379`) and in the generate script (`ideogram4_generate_image.py:50`). The first step is set to t = 1 − 1.004 = −0.004 (`ideogram4/ideogram4_utils.py:678-679`). This is musubi's default, as the KB already records. **code**.
- CFG path in trainer samples:
  - The default is single-DiT CFG. `--unconditional_dit` is ignored for training samples unless `--use_unconditional_dit_for_lora_sampling` is also set (`ideogram4/sampling_policy.py:1-2`; `ideogram4_train_network.py:88-94, 365-373`; `docs/ideogram4.md:219`).
  - In single-DiT mode the negative is the encoded `negative_prompt` or "" (`ideogram4_train_network.py:106-109`), run through the **conditional, LoRA-patched** DiT (`ideogram4_utils.py:650-659, 695-703`).
  - In asymmetric mode the negative runs through the separate unconditional DiT (`:705-711`), which carries no LoRA, since only the conditional DiT is patched (`docs/ideogram4.md:265`).
  - Both modes combine as v = gw·pos + (1−gw)·neg (`ideogram4_utils.py:714`). **code**.
- What that means (inference, G): write the LoRA's change to each branch as δ_pos and δ_neg. Single-DiT CFG gives v changing by gw·δ_pos + (1−gw)·δ_neg, which is about δ when the change is prompt-independent. Asymmetric CFG gives gw·δ_pos, about 7δ for most steps. Trainer samples therefore understate a global style shift relative to reference inference, and they also cancel part of it. A "peak then fade" seen in one path need not look the same in the other. New.
- The standalone generator applies the LoRA as a forward hook with `--lora_multiplier`, default 1.0 (`ideogram4_generate_image.py:31`). When `--unconditional_dit` is given it uses asymmetric CFG and ignores `--negative_prompt` (`:87, 106, 136-139`). ComfyUI merges instead, so results can differ (`docs/ideogram4.md:265`). **code**/doc.

### D7. Other code bearing on peak-then-fade (one line each)

- Training multiplier is fixed at 1.0 (`trainer_base.py:1710-1711`), and `set_multiplier` exists for inference sweeps (`networks/lora.py:711-714`). **code**.
- LoRA params are always fp32; `full_bf16` is force-disabled (`trainer_base.py:1818-1819`). Under `--mixed_precision bf16`, the LoRA *computes* in bf16 through autocast (`ideogram4_train_network.py:304-310`). If `--mixed_precision` is unset, it is taken from the accelerate config (`trainer_base.py:1624-1626`). **code**.
- The base DiT is frozen FP8, dequantized per forward (`docs/ideogram4.md:14`; `ideogram4/ideogram4_quantized_loading.py:149-152`). No fp8 rounding touches LoRA weights. **code**/doc.
- Gradient checkpointing uses `torch.utils.checkpoint(..., use_reentrant=False)` (`ideogram4/ideogram4_model.py:401-404`). LoRA dropouts are off by default, so the recompute adds no stochastic op. **code**.
- Gradient clipping at norm 1.0 is always on by default (`trainer_base.py:2212-2214`). `--log_grad_metrics` logs the pre-clip norm, which shows whether clipping is active around the peak (`parser_common.py:256-262`). **code**.
- The LR scheduler's `num_training_steps` = `max_train_steps × num_processes`, with a comment that excludes gradient accumulation (`trainer_base.py:349`). **code**. How warmup behaves under `--gradient_accumulation_steps` > 1 was not settled (see Could not verify).
- There is no caption shuffle or keep-tokens mechanism: each image has one cached feature tensor (`dataset/cache_io.py:524`). With 225 images and batch 1, an epoch is 225 steps × `num_repeats`. **code**.

## Implications

Ranked for r09/r10 design. Each says what would make it wrong.

1. **Do not judge spike or fade from default trainer samples.** Render the saved checkpoints with the asymmetric-CFG generator at 1024 px. If trainer samples must be used, at least set `--w 1024 --h 1024` and consider `--use_unconditional_dit_for_lora_sampling`. Wrong if the LoRA's effect is mostly prompt-dependent (δ_neg ≈ 0), in which case both paths agree. One render pair on one checkpoint settles it.
2. **Do not run `lora_post_hoc_ema.py` with default settings on 4-8 saves.** Use `--no_sort` with explicit order. Choose sigma_rel ≤ 0.28 knowing the first file is dropped, or use beta/beta2 tuned with the weight table above. For a plain mean, use sigma_rel ≈ 0.28 with the first file repeated. For a true EMA in r10, save every 25-50 steps so a file approximates a step. Wrong only if the script changes upstream after f8a1b03.
3. **Warmup in r09/r10 means `--lr_scheduler constant_with_warmup --lr_warmup_steps N`.** Plain `constant` with warmup crashes at startup. Wrong if a newer musubi relaxes the check.
4. **A reseed changes init, data order, timesteps and noise together.** Attribution to "data order" vs "init" is impossible from r09 alone. If attribution matters, a two-seed design (same seed, different `num_repeats`/order) needs a code patch. Wrong if the question is only "is the spike seed-luck", for which a joint reseed is the right test.
5. **Averaging checkpoints is factor averaging.** It is valid as an approximation within one run, and invalid across runs or seeds. Wrong if A drifts little, in which case cross terms are small. Measuring ‖A_t − A_0‖ on the saves would check this.
6. **Caption dropout and rsLoRA need code; LoRA+, rank/module dropout, max-norm and timestep bucketing are flags.** Prefer flag-only options for r10 unless a patch is justified.
7. **Timestep changes for Ideogram 4 are limited to switching sampler or bounding range.** The `ideogram4_shift` std/mean cannot be tuned by flag. Use `--min_timestep/--max_timestep` with `--preserve_distribution_shape`, or `logsnr` with `--logit_mean/--logit_std`, or `--num_timestep_buckets`.
8. **Weight decay is whatever bitsandbytes' `AdamW8bit` defaults to when `optimizer_args` is empty.** Set `weight_decay=` explicitly in r09/r10 so the value is on record, rather than relying on an unpinned library default.

## Could not verify

- bitsandbytes `AdamW8bit` default `weight_decay`. It is not vendored in the clone (`pyproject.toml:10` unpinned) and not installed in this environment. It would need bitsandbytes' source for the version installed on the training host.
- LR-scheduler stepping under `--gradient_accumulation_steps` > 1 (whether warmup counts micro-steps or optimizer steps). That depends on accelerate 1.15.0 internals (`pyproject.toml:8`), which are not in the clone.
- `merge_lora.py` and `qwen_extract_lora.py` (whether either does a ΔW-space merge or SVD usable for proper averaging) were not read; out of the asked scope.
- The magnitude of the CFG-path difference (implication 1) is arithmetic on code, not a measurement.

## Open questions

- Does a δ_neg ≈ δ_pos (prompt-independent) style shift dominate our LoRAs? A render of one checkpoint through both CFG paths at the same seed answers it.
- What is the bitsandbytes version and the `AdamW8bit` signature default on the training host? Check with a one-line `inspect.signature` there.
- Would a small patch for caption dropout (swap in cached "" features with probability p in `call_dit`) be worth it for r10? That depends on w2's findings.

## Sources

- src/musubi_tuner/ideogram4_train_network.py @f8a1b03 · primary code · 2026-12-12 · defaults, CFG sampling path, loss, weighting rejection
- src/musubi_tuner/training/trainer_base.py @f8a1b03 · primary code · 2026-12-12 · optimizer, scheduler, seed, timesteps, loop, sampling RNG
- src/musubi_tuner/training/parser_common.py @f8a1b03 · primary code · 2026-12-12 · all CLI defaults
- src/musubi_tuner/training/timesteps.py @f8a1b03 · primary code · 2026-12-12 · ideogram4_shift formula
- src/musubi_tuner/training/sampling_prompts.py @f8a1b03 · primary code · 2026-12-12 · prompt keys, sample triggers
- src/musubi_tuner/training/train_utils.py @f8a1b03 · primary code · 2026-12-12 · checkpoint pruning
- src/musubi_tuner/networks/lora.py @f8a1b03 · primary code · 2026-12-12 · scale, init, dropouts, LoRA+, max-norm, multiplier
- src/musubi_tuner/networks/lora_ideogram4.py @f8a1b03 · primary code · 2026-12-12 · target modules
- src/musubi_tuner/lora_post_hoc_ema.py @f8a1b03 · primary code · 2026-12-12 · post-hoc EMA (weights recomputed in scratch)
- src/musubi_tuner/ideogram4/ideogram4_utils.py @f8a1b03 · primary code · 2026-12-12 · generate_images CFG, initial_sigma
- src/musubi_tuner/ideogram4/sampler_configs.py and ideogram4_scheduler.py @f8a1b03 · primary code · 2026-12-12 · presets, schedule
- src/musubi_tuner/ideogram4/sampling_policy.py, ideogram4_model.py, ideogram4_quantized_loading.py @f8a1b03 · primary code · 2026-12-12 · CFG policy, checkpointing, fp8
- src/musubi_tuner/ideogram4_generate_image.py @f8a1b03 · primary code · 2026-12-12 · reference-inference flags
- src/musubi_tuner/dataset/config_utils.py, image_video_dataset.py, bucket.py, cache_io.py @f8a1b03 · primary code · 2026-12-12 · data seed/shuffle, timestep buckets, no caption dropout
- src/musubi_tuner/flux_2_train_network_self_flow.py, minimax_h3_train_network.py @f8a1b03 · primary code · 2026-12-12 · only EMA / uncond machinery elsewhere
- docs/ideogram4.md and pyproject.toml @f8a1b03 · primary doc/config · 2026-12-12 · FP8 base, CFG note, dependency pins
