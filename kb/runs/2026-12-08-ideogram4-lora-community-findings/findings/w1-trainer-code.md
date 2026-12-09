---
lane: w1-trainer-code
run: 2026-12-08-ideogram4-lora-community-findings
date: 2026-12-08
sources: 27
confidence: well-supported
---
# Trainer code: Ideogram 4 support and defaults

All reads on 2026-12-08 through GitHub raw files and the REST API, summarised by the fetch tool's small model (not read line by line myself; see Could not verify). Branch heads at read time: musubi-tuner main `f8a1b03794a4` (commit dated 2026-09-27, as the API returned it); ai-toolkit main `43cf835da9f9`; SimpleTuner main `354fac4d76cd`; OneTrainer `master` (SHA not captured; Ideogram PR merge commit `2d1f97b`, merged 2026-07-05); diffusers main (SHA not captured). The grade on trainer-code claims is E3 (reproducible: anyone can read the file). Relation column is against our E2 results.

## TL;DR

- No trainer in scope trains the unconditional DiT or the text encoder for Ideogram 4 by default. musubi-tuner, diffusers and SimpleTuner state it in docs or code; OneTrainer's preset sets `text_encoder.train=false` and holds the unconditional transformer at NF4 (E3). ai-toolkit uses a single DiT. A full-DiT finetune PR in musubi (#997, draft) keeps the unconditional DiT frozen. So "train the uncond DiT / TE" is an untested direction in public code, not a known fix.
- The one musubi-specific caveat that matters for us: `--timestep_sampling ideogram4_shift` is the default. It is a resolution-shifted logit-normal with std 1.5 and mean `0.5*ln(pixels/512^2)`, so about 0.693 at 1024 px (E3, agrees with what we use; new detail).
- musubi has no recommended LR, rank or optimiser for Ideogram 4. Its generic defaults are LR 2e-6, scheduler constant, alpha 1, 1600 steps (E3). The only first-party LoRA example I found is diffusers' README: LR 1e-4, rank 16, AdamW, constant, 500 steps, batch 1 x accum 4, on a public style dataset (E4 as a result claim is not made; it states settings only). Our 1e-4 sits at that documented baseline, and r07's 4e-4 is 4x above every default found (new).
- Constant schedulers are the default or the documented example in musubi (default `constant`), diffusers (`constant`) and Replicate/SimpleTuner (no scheduler listed). Nothing in code favours cosine decay (agrees with our "cosine settles into plain output", weakly, as absence of evidence).
- No issue or discussion in any of the six repos reports Ideogram 4 style-LoRA outcomes (weak style, trigger not binding, fading, isolated checkpoints). Absence of evidence in these trackers, found via issue search, not proof of absence elsewhere. The trainer repos' issues are about memory, loading, caching and FP8 dequantisation.
- musubi docs state: LoRAs are applied as forward hooks and "can differ from tools that merge LoRA into weights such as ComfyUI" (E3, agrees with our CLAUDE.md note).
- SimpleTuner's own doc warns training loss is "often high, roughly 0.3-1.3 with occasional spikes" and to judge by validation, not loss (E3, new; useful for reading our W&B curves).
- SimpleTuner's hosted Replicate trainer defaults: LR 1e-4, 25 epochs, rank blank = rank 32 / alpha 4, 1024 px, batch 1 (E3 of a hosted default; secondary). Alpha 4 at rank 32 means an alpha/rank scale of 0.125, which is a different effective LR scale from a rank-32 alpha-32 LoRA (new; check what alpha our musubi runs use).
- sd-scripts: no Ideogram issues or PRs found (search total 0); treat as unsupported (E3 absence, one search).

## Findings

### 1. Per-trainer table (deliverable 1)

Legend: "n/s" = not stated in the file I read. All cells E3 unless noted.

| Item | musubi-tuner | ai-toolkit | SimpleTuner | diffusers | OneTrainer | sd-scripts |
|---|---|---|---|---|---|---|
| Support, since | Yes. PR #966 "Add Ideogram 4 FP8 support" closed 2026-06-11; docs commits 513b689e09 (2026-06-17, #966), 3647b20dd7 (06-18, #975), a167bf620a (06-19, #977). Docs call it experimental. | Yes. Model class `extensions_built_in/diffusion_models/ideogram4/ideogram4.py`; last commits 2026-08-28 ("Models v2" refactor, 85a6880643). Earliest Ideogram issue 2026-06-06. | Yes. PR #2735 merged 2026-06-04 (model family `ideogram`, FP8 flavour). Quickstart `documentation/quickstart/IDEOGRAM4.md`. | Yes. Pipeline PR #13859 and LoRA training PR #13861 merged 2026-06-03 / 2026-07-01; script `examples/dreambooth/train_dreambooth_lora_ideogram4.py`. | Yes. PR #1522 merged 2026-07-05 (merge commit 2d1f97b); presets under `training_presets/Ideogram 4/` (LoRA and Finetune, 16GB and 24GB). | No. Issue search "ideogram" returned 0 results. |
| Default LR | Generic parser default 2.0e-6 (`training/parser_common.py`); no Ideogram-specific value; docs give none | n/s in `ideogram4.py` (UI options file has only prompt-format hooks); not determined | n/s in model file and quickstart; Replicate hosted default 1e-4 | 1e-4 (argparse default and README example) | 5e-5 in preset "LoRA 24GB" | n/a |
| Rank / alpha | Generic: `network_dim` None, `network_alpha` 1; docs give none | n/s | Quickstart example rank 32, "16-32 recommended", alpha not specified; Replicate hosted: blank = rank 32 / alpha 4 | argparse rank 4, alpha 4; README example rank 16 | preset has LoRA layer preset `attn-mlp`, filter `attention,feed_forward`; rank/alpha not read in the preset (may inherit defaults) | n/a |
| Optimiser | Generic default `""` (must be given); docs none | n/s | n/s in quickstart; Replicate: n/s | AdamW (README example `adamw`; `--use_8bit_adam` optional) | n/s in preset (inherits OneTrainer defaults, not read) | n/a |
| Scheduler | Generic default `constant` | n/s | n/s | `constant`, warmup 0 | n/s | n/a |
| Timestep sampling / shift | Default `ideogram4_shift` (`training/timesteps.py`): t = expit(mean + 1.5*z), mean = 0.5*ln(pixels/512^2) (about 0.693 at 1024 px), clamp about [0.00055, 0.99988]; `discrete_flow_shift` ignored; weighting must be `none`; plain MSE, target = latents - noise; deprecated `--ideogram4_timestep_mu/std` ignored | Scheduler config shift 1.0, dynamic shifting False, base_shift 0.5, max_shift 1.15; target noise - latents; sampling distribution not defined in this file | `ideogram_schedule_mu` 0.0, `ideogram_schedule_std` 1.5; `flow_schedule_shift` default 1.0; PR #3471 (2026-11-23) made the timestep convention conversion uniform at every magnitude | Logit-normal, `logit_mean` 0.0 shifted by resolution, `logit_std` 1.5; model gets `1 - sigma`; target x0 - noise | Preset timestep distribution LOGIT_NORMAL; Ideogram's own shift schedule (PR body) | n/a |
| Resolution | Docs give none; our 1024 is our own choice | n/s; bucket divisibility 16 | 1024 (`pixel_area`) in quickstart and Replicate | argparse default 512; README example 1024 (multiple of 16, range 256-2048) | preset resolution 512 | n/a |
| DiT(s) trained | Conditional DiT only. Targets `attention.qkv`, `attention.o`, `feed_forward.w1/w2/w3`. Unconditional DiT loaded only for sampling and only with `--use_unconditional_dit_for_lora_sampling` | One DiT (`Ideogram4Transformer2DModel`); no separate unconditional DiT loaded. Optional separate "unconditional LoRA" switched on only for the uncond CFG pass (a LoRA input path, `unconditional_lora_path`; no training of it seen in this file) | Conditional transformer LoRA (`qkv`, `o`, `w1`, `w2`, `w3`). Unconditional transformer optional (`ideogram_load_unconditional_transformer`), frozen (`requires_grad_(False)`); costs about 10 GiB (FP8) or 18 GiB (upcast) | Conditional only; `unconditional_transformer=None` in training; LoRA on `to_q,to_k,to_v,to_out.0,w1,w2,w3` | Preset: transformer.train true; unconditional transformer loaded NF4 (offload 1.0), used for sampling; not trained | n/a |
| Text encoder training | None. Caches Qwen3-VL outputs once; encoder loaded only to encode sample prompts | None (`get_te_has_grad` False; frozen bf16 stock Qwen3-VL-8B-Instruct) | None by default; raw-feature cache kept when `train_text_encoder` or LoRA targets `llm_cond_*`; those two layers frozen otherwise | None; `--text_encoder_lr` defined (5e-6) but unused | `text_encoder.train` false in preset | n/a |
| FP8 base | Only a pre-quantised FP8 DiT is loaded (no BF16 weights exist); dequantised on the fly, LoRA in compute dtype; no `--fp8_base` flag; LoRA cannot merge into FP8 base | Dequantises FP8 to bf16 at load (`w.float()*scale`), then quantises/offloads per config; saves dequantised, never re-quantises | Native FP8 flavour (`ideogram-ai/ideogram-4-fp8`) with `base_model_precision: no_change`; nf4 flavour; `ideogram_fp8_base_upcast` dequantises to training dtype | nf4 base auto-detected; SDNQ FP8 base needs `--do_fp8_training` (FP8 matmul, stochastic rounding) else it dequantises to bf16 | Preset transformer INT_W8A8, TE and uncond NF4; no FP8 setting | n/a |

Sources for the table: raw files `docs/ideogram4.md`, `src/musubi_tuner/ideogram4_train_network.py`, `src/musubi_tuner/training/{timesteps,parser_common}.py` (musubi main `f8a1b03794a4`); `extensions_built_in/diffusion_models/ideogram4/ideogram4.py` (ai-toolkit main `43cf835da9f9`); `documentation/quickstart/IDEOGRAM4.md`, `simpletuner/helpers/models/ideogram/model.py` (SimpleTuner main `354fac4d76cd`); `examples/dreambooth/README_ideogram4.md`, `train_dreambooth_lora_ideogram4.py` (diffusers main); `training_presets/Ideogram 4/#ideogram LoRA 24GB.json` (OneTrainer master). Relation to E2: the musubi defaults agree with what we run (we use the musubi default sampler); the LR/rank/optimiser/scheduler cells are new context, not contradictions.

Caveat on musubi LR: the 2.0e-6 default comes from the shared parser and is meant to be overridden; no source treats it as an Ideogram recommendation. Do not read it as "musubi advises low LR".

### 2. Disagreements between trainers (new)

- Target sign and timestep convention differ in form but are equivalent per trainer: musubi target `latents - noise`, model_t = (1001 - raw)/1000; diffusers x0 - noise with timestep `1 - sigma`; ai-toolkit `noise - latents`, t01 = timestep/1000. Not an issue unless mixing code (E3, new). SimpleTuner needed a fix on 2026-11-23 (PR #3471, "Convert Ideogram 4 training timesteps consistently": timesteps below one and FlowMap reference timesteps were not converted like the rest; PR body gives no training-quality impact). OneTrainer issue #1799 (opened 2026-12-03, closed 2026-12-08) claims an off-by-one time signal (0.001) in 12 of 13 flow-matching paths, but says Ideogram's convention is consistent. Effect described as tiny (about 3e-6 extra MSE in a toy). Not a plausible cause of weak style (E4 reported, new).
- Resolution default: diffusers 512, OneTrainer preset 512, SimpleTuner/Replicate 1024. musubi's shift term makes the sampled timestep distribution depend on token-grid pixels (higher resolution skews toward more noise), so a 512-vs-1024 choice changes the noise distribution under musubi and diffusers, which both implement the resolution-shifted schedule. SimpleTuner's `ideogram_schedule_mu/std` are described as feeding `get_schedule_for_resolution`, so presumably resolution-aware as well (uncertain; function not read). New; relevant if our dataset has mixed sizes.
- Alpha: musubi default alpha 1 (the shared parser default) versus rank. If our runs left alpha at the default or a value far from rank, the effective update scale differs from the diffusers example (alpha = rank 4 default, i.e. scale 1) and from Replicate (rank 32 / alpha 4, scale 0.125). I do not know our alpha; the point is a sanity check (new, G-level inference).

### 3. Issues and discussions with Ideogram 4 training outcomes (deliverable 2)

I searched issues and PRs with the GitHub search API (query `ideogram`, per repo) and read the relevant ones. GitHub Discussions: a search page for musubi-tuner returned "no matching discussions" (partial page load, so incomplete); the ai-toolkit discussions URL returned 404. None of the items below reports a style-quality outcome.

| Repo / # | Date | State | What it reports | Settings stated | Fix | Grade / relation |
|---|---|---|---|---|---|---|
| musubi #978 `https://github.com/kohya-ss/musubi-tuner/issues/978` | 2026-06-21 (comments to 06-27) | open | Training slows 7.5 h -> 33 h estimate after resume at 1000 steps; OOM while caching text encoder outputs on 16 GB; freezes | RTX 5060 Ti 16 GB, Windows 11, 768 px, `qwen3vl_8b_fp8_scaled.safetensors` TE, `ideogram4_fp8_scaled.safetensors` DiT, bf16, `--flash_attn`; no LR/rank given | None; maintainer suggests FP8 text-encoder support. Reporter says ai-toolkit at the same settings did not OOM | E4; new (resource, not style) |
| musubi #958 `.../issues/958` | 2026-06-07 | open | "Ideogram v4" feature request; only comment points to #966 | none | superseded by #966 | E4; n/a |
| musubi #997 `.../issues/997` | 2026-07-11 | open (draft) | Full-DiT finetune for Ideogram 4 and others; unconditional DiT frozen, excluded from optimiser and export | trainables fp32 by default; bf16 needs `--full_bf16`; trainable FP8 base rejected | needs real CUDA step before ready | E3 code intent; new (no uncond DiT training) |
| musubi #1171 `.../issues/1171` | 2026-11-22 | open | "Put the LoRA network in eval mode while sampling during training" (title only read) | n/s | none | E5 (title only); possibly relevant to sample-vs-ComfyUI differences; not opened |
| ai-toolkit #1030 `https://github.com/ostris/ai-toolkit/issues/1030` | 2026-09-05 | open | Training stops at "dequantizing transformer weights 211 fp8 -> bf16" on 16 GB | default Ideogram 4 config + Cache Text Embeddings + Low VRAM; RTX 4070 Ti SUPER, 64 GB RAM | none | E4; new (FP8 dequantisation path hangs on 16 GB) |
| ai-toolkit #950 `.../issues/950` | 2026-07-15 | closed (stale, 2026-10-17) | Ideogram captioner hangs at 100% GPU | n/s | none; diagnostic request | E4; captioner is prior-work territory |
| ai-toolkit #1005, #902/#894/#887 | 2026-06 to 08 | closed | Sampling "stop signal" bug; loading and low-VRAM fixes (titles only) | n/s | closed | E5 (titles only) |
| SimpleTuner #2749 `https://github.com/bghira/SimpleTuner/issues/2749` | 2026-06-10 | closed | "scaled fp8 mm breaks ideogram on 5090 system" (title only) | n/s | closed | E5; FP8 matmul on consumer Blackwell |
| SimpleTuner #3076 `.../pull/3076` (PR) | 2026-08-14 | merged | Real unconditional transformer for validation and AnyFlow distillation; previously approximated by routing negative prompt through the conditional DiT, giving "structurally different guidance" and noisy distillation targets | opt-in flags; 75 tests; no quality results | `--ideogram_load_unconditional_transformer`, `--ideogram_uncond_ramtorch` | E3 code; new. Vendor's own statement that validation without the uncond DiT differs structurally from the reference: relevant to our "CFG 1 breaks subjects" and trainer-vs-ComfyUI sample differences |
| OneTrainer #1600 `https://github.com/Nerogar/OneTrainer/issues/1600` | 2026-07-08, closed 2026-12-08 | closed | Cannot resume Ideogram 4 finetune from a backup (text-encoder load error with quantised models); frozen components were being saved | Fine-tune | do not save frozen components to backups | E4; new |
| OneTrainer #1613 | 2026-07-14, merged 07-18 | merged | "Fix Ideogram VAE Override being silently ignored" (title only) | n/s | merged | E5 (title only) |
| OneTrainer #1799 | 2026-12-03, closed 12-08 | closed | Off-by-one time conditioning in flow-matching paths; Ideogram stated unaffected | n/s | closed completed | E4; new, low relevance |
| diffusers #13979 | 2026-06-17 | closed | "Can't use load_lora_weights() on Ideogram4ModularPipeline" (title only) | n/s | followed by LoRA loader mixin PR #13921 (merged 2026-06-11 per search) | E5 |
| diffusers #14405 | 2026-08-06 | closed | Allow the text conditioning projection to be hoisted out of the denoising loop (title only) | n/s | closed | E5; relates to SimpleTuner's pre-projected text cache |

Finding in the negative: none of these trackers carries a report of weak style, an unbound trigger, fading, an isolated good checkpoint, or an FP8-base quality effect on Ideogram 4 (E4-level search over issue titles and the bodies I read; titles marked E5 were not opened). That gap fits our E2 results neither for nor against: no outside confirmation of "isolated 1000-step spike" or "weak style at 1e-4/2e-4".

### 4. Unconditional DiT and text-encoder training (deliverable 3)

- musubi: LoRA v1 trains the conditional DiT only. Docs: "LoRA v1 trains only the conditional transformer, not the unconditional DiT"; code `call_dit` calls only `transformer`; unconditional DiT is loaded in `on_before_sample_images` only when `--use_unconditional_dit_for_lora_sampling` is set, otherwise sampling uses single-DiT CFG (E3). No caption dropout in the training file (E3, new): the model never sees an empty-text condition in musubi LoRA training, so the conditional DiT with an empty prompt is never trained toward the unconditional distribution. Whether that matters for style binding is untested.
- diffusers: PR #13861 body and script confirm conditional only, `unconditional_transformer=None` in training (E3).
- SimpleTuner: unconditional transformer is frozen and optional (E3). Quickstart: "the guide describes this transformer as frozen" and gives no trainable-parameter detail beyond the adapters.
- ai-toolkit: a single DiT; uses an optional "unconditional LoRA" file that is switched on only for the negative CFG pass, loaded from `unconditional_lora_path` (E3 from the model file; how such a file is produced is not shown, and I did not find a training path for it). This is the only public design hook for specialising the unconditional branch.
- OneTrainer: preset trains only the transformer; the unconditional transformer is loaded NF4 (offload fraction 1.0) and not trained; PR body says it is optionally loaded for sampling (E3).
- Text encoder: no trainer trains the Qwen3-VL encoder for Ideogram 4 in its default configuration (E3). SimpleTuner is the only one with a `train_text_encoder` switch in the model path, which only changes cache behaviour (raw features kept); I found no report of anyone using it.
- User reports about training either: none found in these repos (absence of evidence; the issue search covers only titles and bodies read).
- Relation to E2: new. Our hypothesis list for r08 could carry "caption dropout or uncond LoRA" as unexplored by every public trainer, which means no outside evidence either way.

### 5. Hosted trainers (secondary)

- Replicate `simpletuner/ideogram-4` (`https://replicate.com/simpletuner/ideogram-4/api`, retrieved 2026-12-08, secondary): LR 1e-4 (range 1e-7 to 1e-2), 25 epochs, `max_train_steps` 0 (off), batch 1 (range 1-2), 1024 px, `crop_style` center, trigger word default `TOK`, rank blank = rank 32 / alpha 4, dropout 0, checkpoint every 5 epochs, seed 42; optimiser and LoRA variant not stated. Maps to SimpleTuner. E3 of defaults, no outcome reports.
- fal `ideogram/v4/trainer/llms.txt` (retrieved 2026-12-08): the file returned only inference-model text (price per megapixel, rendering-speed modes) and no trainer parameters; nothing usable.

## Implications

1. (Medium confidence) r07's constant 4e-4 is 4x the highest documented LR in any trainer (diffusers and Replicate 1e-4 at rank 4-32; OneTrainer 5e-5). If r07 fails, the cause might be too high a rate rather than caption terseness, so judge r07 on loss spikes and the `loss/pred_target_cosine` stat (`--log_loss_stats`) as well as sample style. Wrong if our rank-32 alpha setting makes the effective update much smaller than the references (check alpha: Replicate's alpha 4 at rank 32 is a 0.125 scale).
2. (Medium) Resolution-dependent timestep shift means a 1024-px set trains noisier timesteps than a 512-px set; keep r08 at 1024 and do not copy diffusers/OneTrainer 512 defaults. Wrong if musubi's bucketing resizes below 1024.
3. (Low-medium) Because no trainer drops captions or trains the unconditional branch, a caption-dropout arm (not in the musubi Ideogram trainer, would need a code change or dataset duplicates with empty text) is an untested experiment; an unmeasured expectation only, the evidence here is absence.
4. (Medium) For sampling during training, musubi samples with single-DiT CFG by default; add `--use_unconditional_dit_for_lora_sampling` for trainer-side samples closer to the reference, and treat both as quick checks only. SimpleTuner's own PR says the approximation is "structurally different" from true asymmetric CFG, consistent with our CFG-1 and trainer-vs-ComfyUI observations.
5. (Low) Do not expect outside confirmation or contradiction of our isolated-spike result from trainer repos; look at w3/w4 for outcomes.

## Could not verify

- Per-claim file contents are from the fetch tool's model summaries of raw files and API JSON; I did not read raw lines directly, so exact key names (e.g. `ideogram_schedule_*`) are as reported and not independently re-parsed.
- ai-toolkit UI defaults (LR, steps, rank, quantize, timestep type) for Ideogram 4: `ui/src/app/jobs/new/options.tsx` has no `ideogram4` entry after the "Models v2" refactor, and `ideogram4.py` and `__init__.py` set none. Not determined. The first tree listing was truncated, so other Ideogram files could exist.
- SimpleTuner's default LR, optimiser and scheduler for Ideogram 4: not in the quickstart or model file; example `simpletuner/examples/ideogram-fp8.peft-lora/config.json` returned 404 at the paths tried. Not determined.
- OneTrainer preset optimiser, scheduler, rank, alpha: reported "not specified" by the summary; likely inherited from base defaults not read.
- musubi GitHub Discussions and ai-toolkit Discussions: search pages not usable (partial load, 404). Absence in discussions is unproven.
- Titles-only items (marked E5 in the table) were not opened: musubi #1171, ai-toolkit #1005, SimpleTuner #2749, OneTrainer #1613, diffusers #13979 and #14405.
- Dates of diffusers PRs #13859/#13861/#13921 come from search listings and the PR #13861 API record; the SHA at read time was not captured for diffusers or OneTrainer.
- Process note for the orchestrator: early in the lane I ran a one-off `curl` loop against the GitHub search API through Bash (against the lane rule that web lanes use no network from the shell). It produced only issue titles, later re-fetched through WebFetch; no claim here rests on its output alone.

## Open questions

- What alpha do our musubi runs use, and does a u/alpha-matched comparison with the 1e-4 diffusers baseline hold?
- Does any published LoRA metadata (w3) show musubi runs with higher LR (2e-4 to 5e-4), and with what outcome?
- Is the ai-toolkit "unconditional LoRA" ever produced by anyone (w3/w4, Hugging Face repos)?
- Do the ComfyUI divergences (w2) explain weak style, making trainer defaults moot?
- Is caption dropout a thing in musubi's shared dataset code for Ideogram 4 (not in the train script; the shared dataset config was not read)?

## Sources

- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/docs/ideogram4.md · primary · 2026-12-08 · musubi Ideogram 4 doc
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/ideogram4_train_network.py · primary · 2026-12-08 · training script behaviour
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/training/timesteps.py · primary · 2026-12-08 · ideogram4_shift
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/training/parser_common.py · primary · 2026-12-08 · generic defaults
- https://api.github.com/repos/kohya-ss/musubi-tuner/commits?path=docs/ideogram4.md · primary · 2026-12-08 · doc commits
- https://api.github.com/repos/kohya-ss/musubi-tuner/commits/main · primary · 2026-12-08 · head SHA
- https://api.github.com/repos/kohya-ss/musubi-tuner/issues/978 and /comments · primary/community · 2026-12-08 · outcome report
- https://api.github.com/repos/kohya-ss/musubi-tuner/issues/958/comments · community · 2026-12-08
- https://api.github.com/repos/kohya-ss/musubi-tuner/issues/997 · primary · 2026-12-08 · full finetune PR
- https://api.github.com/repos/kohya-ss/musubi-tuner/issues/970 · primary · 2026-12-08 · first PR (closed)
- https://github.com/kohya-ss/musubi-tuner/discussions?discussions_q=ideogram · community · 2026-12-08 · empty
- https://api.github.com/search/issues?q=ideogram+repo:{musubi, ai-toolkit, SimpleTuner, diffusers, OneTrainer, sd-scripts} · primary · 2026-12-08 · issue/PR inventory
- https://raw.githubusercontent.com/ostris/ai-toolkit/main/extensions_built_in/diffusion_models/ideogram4/ideogram4.py · primary · 2026-12-08
- https://api.github.com/repos/ostris/ai-toolkit/commits?path=extensions_built_in/diffusion_models/ideogram4/ideogram4.py · primary · 2026-12-08
- https://raw.githubusercontent.com/ostris/ai-toolkit/main/ui/src/app/jobs/new/options.tsx · primary · 2026-12-08 · no Ideogram entry
- https://api.github.com/repos/ostris/ai-toolkit/issues/1030 and /issues/950/comments · community · 2026-12-08
- https://raw.githubusercontent.com/bghira/SimpleTuner/main/documentation/quickstart/IDEOGRAM4.md · primary · 2026-12-08
- https://raw.githubusercontent.com/bghira/SimpleTuner/main/simpletuner/helpers/models/ideogram/model.py · primary · 2026-12-08
- https://api.github.com/repos/bghira/SimpleTuner/issues/3076, /3471, /2735 · primary · 2026-12-08
- https://raw.githubusercontent.com/huggingface/diffusers/main/examples/dreambooth/README_ideogram4.md · primary · 2026-12-08
- https://raw.githubusercontent.com/huggingface/diffusers/main/examples/dreambooth/train_dreambooth_lora_ideogram4.py · primary · 2026-12-08
- https://api.github.com/repos/huggingface/diffusers/pulls/13861 · primary · 2026-12-08
- https://api.github.com/repos/Nerogar/OneTrainer/pulls/1522, /issues/1799, /issues/1600 · primary · 2026-12-08
- https://raw.githubusercontent.com/Nerogar/OneTrainer/master/training_presets/Ideogram%204/%23ideogram%20LoRA%2024GB.json · primary · 2026-12-08
- https://replicate.com/simpletuner/ideogram-4/api · secondary · 2026-12-08 · hosted defaults
- https://fal.ai/models/ideogram/v4/trainer/llms.txt · secondary · 2026-12-08 · no trainer parameters present
