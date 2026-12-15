---
question: What are Ideogram 4's training facts, caption schema, musubi-tuner usage, memory and speed, and pitfalls?
run: none (source: this repo's Ideogram 4 spike, 2026-12; notes in the untracked sidecar); outside evidence from run 2026-12-08-ideogram4-lora-community-findings
date: 2026-12-12
retrieved: 2026-12-12
intensity: standard
shape: kb
confidence: well-supported
supersedes: []
volatile: true
audience: agents
---
# Ideogram 4 (musubi-tuner LoRA)

**TL;DR:** Ideogram 4 is an open-weight, **non-commercial** text-to-image model with an
**FP8-only DiT**, **separate conditional and unconditional DiTs** (asymmetric CFG), a **Qwen3-VL
8B** text encoder with a hard **2,048-token** limit, and the Flux2 VAE. It is prompted and trained
with **structured JSON captions** that must pass Ideogram's verifier (key order checked, boxes
`[ymin,xmin,ymax,xmax]` on 0-1000, serialised minified). musubi-tuner trains a LoRA on the
**conditional DiT only**, applied as runtime hooks. On a 96 GB workstation GPU a rank-32 LoRA at
1024 with gradient checkpointing takes ~22-26 GB at ~1.7-2.1 s/it. Source: this repo's Ideogram 4
spike, 2026-12 [measured unless tagged].

Outside evidence (2026-12-08):

- No measured outside result for a style LoRA exists. Published settings sit at 1.5e-5 to 2e-4.
- The reference and stock ComfyUI start sampling at sigma 0.99988. The 1.004 start is
  musubi's own default [E3].
- See *Inference: reference vs ComfyUI vs musubi* below.

## Facts

- **Weights and licence:** open weights (released 2026-06), non-commercial licence. Single-stream
  DiT, 34 layers, ~9.3B parameters; FP8 file ~9.3 GB. No BF16 weights exist, so FP8 is not a
  choice. [observed: safetensors header]
- **Two DiTs:** a conditional and an unconditional DiT run at inference (asymmetric CFG). The
  negative prompt is ignored. [observed: musubi docs, ComfyUI blueprint]
- **Text encoder:** Qwen3-VL 8B; hidden states of 13 layers concatenated (53,248 channels per
  token). The caption is wrapped in the Qwen chat template as one user message. **Hard limit 2,048
  tokens.** [observed]
- **VAE:** Flux2 VAE (16x spatial downsampling; 1024x1024 = 4,096 image tokens). [observed]
- **Text cache is a disk cost, not VRAM:** BF16 is ~100 MB per image at ~940 tokens. Our
  ~320-token v3.2 captions cost ~70-75 MB per image with latents. [measured]
- **Plain-text prompts** are off-distribution: Ideogram's docs say they "will not work and will
  likely trigger a safety warning". Community trainers that used plain captions reported worse
  results. [community]

## JSON caption schema

Checked by `caption_verifier.py` (identical copies in Ideogram's repo and musubi-tuner). Keys
in this order:

```
high_level_description            str
style_description
  aesthetics, lighting, medium, art_style, color_palette     (non-photo branch)
  aesthetics, lighting, photo, medium, color_palette         (photo branch)
compositional_deconstruction
  background                      str
  elements                        list; [] is valid
    {type: "obj"|"text", bbox, text (text type only), desc, color_palette}
```

- `photo` XOR `art_style`: exactly one. `medium` is a canonical token (`painting`,
  `illustration`, `3d_render`, `graphic_design`, `photograph`, ...). Choosing `photograph` puts
  the caption on the photo branch, which has no `art_style` field. [observed]
- `color_palette`: up to 16 uppercase `#RRGGBB` (up to 5 per element). [observed]
- `bbox`: integers 0-1000, **`[ymin, xmin, ymax, xmax]`**. Many guides, VLMs (Qwen3-VL emits
  `[x1,y1,x2,y2]`) and at least one trainer's docs use x-first; a swapped box is a silent error.
  Boxes are optional per element. [observed]
- `elements` may be `[]`: the key must exist and be a list. This KB's runs use `[]` (see
  [captioning](../practices/captioning.md) on boxes). [observed]
- **Serialise minified:** `json.dumps(c, separators=(",", ":"), ensure_ascii=False)`, which is
  what Ideogram's own pipeline feeds the encoder. The verifier warns on `\uXXXX` escapes
  (`ensure_ascii=True`). [observed]
- **Trigger goes inside the JSON**, never as a bare prefix before `{`: see
  [trigger-words-and-phrases](../practices/trigger-words-and-phrases.md#structured-captions-eg-json-schemas).
- Ideogram's open "magic prompt" converts text to JSON only (no image captioner is published) and
  strips boxes by default (`strip_bboxes=True`). [observed]

## musubi-tuner

- Scripts: `ideogram4_cache_latents.py`, `ideogram4_cache_text_encoder_outputs.py`,
  `ideogram4_train_network.py`, `ideogram4_generate_image.py` (names per musubi's
  `docs/ideogram4.md`). Timestep sampling `ideogram4_shift`; plain MSE flow-matching loss;
  SageAttention unsupported (head dim 256); `--blocks_to_swap` up to 33. [observed]
- **`--image_size` is height then width.** A portrait size given as width-height renders
  landscape. [observed]
- **The LoRA touches the conditional DiT only** (attention qkv/o and the feed-forward w1/w2/w3)
  and is applied as **forward hooks**: it cannot be merged into the FP8 weights. musubi warns that
  tools which merge (ComfyUI) may render differently. Check a promising checkpoint in the real
  inference tool before trusting musubi samples. [observed: docs]
- **No CFG flag in the generator, only presets.** `V4_DEFAULT_20` runs guidance 7 for 18 steps
  and 3 for the last 2. For a CFG 1 check, add a guidance-1 preset: that is the **conditional
  pass alone**, the cleanest view of what a conditional-only LoRA changed
  ([evaluating-runs](../practices/evaluating-runs.md)). [observed]
- **A CFG 1 preset costs the same time as normal CFG** [observed], presumably because the
  generator still runs both DiT passes [inference]. Budget sample grids accordingly.
- Plain captions are accepted at cache time; `--validate_caption_structure` enforces the JSON
  schema. [observed: docs]
- **`--initial_sigma` defaults to 1.004, and that is musubi's choice, not the reference's.** It
  sets step 0 to t = -0.004 and keeps unit-variance noise. It applies to the generator and to
  training samples. The PR author who added it gave the reason as getting past the safety
  filter, and said the first step then leaves the model's trained path. Nothing measures what
  it does to the block rate or to quality. [E3: musubi commit 4e0b45dd in PR #966]
- **Trainer-side samples run the negative pass through the LoRA'd conditional DiT** (zero text
  features), unless both `--unconditional_dit` and `--use_unconditional_dit_for_lora_sampling`
  are set. ComfyUI and the reference use the base unconditional DiT. So by default, trainer
  samples differ from the reference twice over: this negative pass and the 1.004 start. Judge
  style on ComfyUI renders. [E3]
- **No caption dropout** in the Ideogram 4 LoRA trainer. [E3]
- **Training-dynamics facts read from code** (upstream commit f8a1b03, 2026-09-27; run
  2026-12-12) [code]:
  - **Scale and rank.** Scale = alpha / rank. Rank 64/alpha 64 has the same scale as 32/32 but
    takes a larger effective step; a matched rank-64 arm uses alpha ≈ 32-45.
  - **Flags.** LoRA+ (`--network_args loraplus_lr_ratio=`), rank and module dropout, and an
    adapter norm cap (`--scale_weight_norms`) are flags. There is no rsLoRA.
  - **Optimizer and scheduler.** With empty `optimizer_args`, no `weight_decay` reaches
    `AdamW8bit`, so bitsandbytes' unpinned default applies; set it explicitly. Gradient clipping
    defaults to 1.0. The scheduler defaults to constant with 0 warmup; warmup needs
    `constant_with_warmup`, because `constant` plus warmup raises an error.
  - **Seed.** One `--seed` drives LoRA init, data order, timestep draws and noise together.
    Trainer sampling saves and restores the RNG.
  - **Timesteps.** `ideogram4_shift` (the default) draws logit(t) ~ N(0.5·ln(pixels/512²), 1.5²)
    per bucket, i.e. log-SNR ~ N(−ln(pixels/512²), 3²). It hard-codes std 1.5; `--sigmoid_scale`
    and `--discrete_flow_shift` do not affect it [E3]. At 1024 px it puts 67.8% of draws at
    t > 0.5 and 6.2% at log-SNR < -6; at 1456 px, 75.7% and 9.6% (median t 0.74) (computed).
    - `logsnr` draws log-SNR ~ N(`--logit_mean`, `--logit_std`²), t = sigmoid(−log-SNR/2). The
      parser defaults are 0 and 1, so pass both. It ignores resolution [E3].
    - Other options: `--min/max_timestep`, which rescale linearly unless
      `--preserve_distribution_shape` is set; `--num_timestep_buckets`. There is no content/style
      switch [E3].
    - Loss weighting is rejected (`--weighting_scheme` other than `none` errors), so the sampling
      density is the only lever [E3].
    - **High-noise A/B arm:** `--timestep_sampling logsnr --logit_mean -6 --logit_std 3` against
      the default, all else equal.
      - It is Style-Friendly's FLUX setting (see
        [peak-then-fade](../practices/peak-then-fade.md) mechanism 3).
      - It moves draws below log-SNR -6 from 9.6% to 50%, and the lowest-noise half
        (log-SNR > 0) from 24% to 2.3% (computed, 1456 px).
    - **Where our LoRA acts at inference (2026-12-15, r14@1650, strength 1.0, 20 steps, CFG 7→3):** applying the LoRA
      only on the first 5 steps (σ 1.004→0.903) reproduces nearly the whole learned look, composition change
      included; applying it only on steps 6-20 (or 9-20) stays near base (colour, glow, fine texture). Portrait identity
      drift appears with the high-noise-only arm too. So style and drift share the high-noise band: a low-noise-only
      LoRA cannot keep the style without the drift, and a high-noise-biased training arm should bind style faster but
      may also drift more [E2, 24 images, agent- and sampler-viewed; harness pixel-identical to production renders].
      A follow-up with the LoRA at 0.6 or 0.8 on steps 1-5 and 1.0 after: crowding follows the high-noise strength
      (0.6 → one figure, like strength 0.6 everywhere but with more finish); face drift survives at 0.6 [E2, 12 images].
      - Shown only for 300-step, single-reference LoRAs on FLUX/SD3.5 [E4]; untested on Ideogram 4.
      - Risk: copying composition [E4, T-LoRA]. A milder setting: `--logit_mean -4` (25% below -6).
  - **Diagnostics.** `--log_loss_stats` and `--log_grad_metrics` exist.
  - **No in-training EMA.** The only EMA code in musubi is a Flux.2 Self-Flow teacher stub that
    raises `NotImplementedError` [E3, main 2026-12-15]. `lora_post_hoc_ema.py` averages saved
    LoRA files and works on Ideogram 4 files, with traps [E3]:
    - each *file* counts as one EMA step, and nothing knows the save spacing. A per-step decay d
      is d^50 per 50-step save: 0.99 → 0.605 (~2 saves), 0.999 → 0.951 (~20 saves) [computed];
    - the default `--beta 0.95` is a ~20-save window. It puts 70-86% of the weight on the
      **oldest** of 4-8 files (13.5% on the first of 40), so pass only the stretch you want;
    - in `--sigma_rel` mode the file index is time: the window is about sigma_rel × the number of
      files, counted back from the newest. The first file gets weight 0, and values ≥ 0.2887 crash;
    - files are ordered by mtime unless `--no_sort` (copies reset mtime; list files oldest first);
    - B and A are averaged separately, valid only within one run; the error is largest across a
      restart;
    - metadata (step, epoch) comes from the newest file, and the output keeps the first file's
      dtype. Name outputs yourself;
    - no flag gives a plain mean; repeat the first file with `--sigma_rel 0.28` to approximate one.
    - **At an LR minimum it changes almost nothing.** 0.99 per step over r14's 50-step saves at
      its last cosine minimum (step 1650) moved the weights 0.21% (relative L2) [E2].
  - **Trainer samples** render at **256×256** unless each prompt sets `--w/--h`. By default they
    use single-DiT CFG with the LoRA on both passes. Under true asymmetric CFG the LoRA's change
    is multiplied by the guidance scale (7 for 18 of 20 steps) [inference]. See
    [peak-then-fade](../practices/peak-then-fade.md).
- **Check the checkout's date.** Tracker #1139 (merged 2026-09-27) fixed an uninitialised
  Ideogram 4 rotary embedding and recommends re-caching. #1171 (open) says training-time
  sampling left the LoRA outside eval mode, so network dropout reached the samples. [E4:
  titles and summaries only]

## Inference: reference vs ComfyUI vs musubi

Read in code on 2026-12-08 (reference `main` 990fe1c4, ComfyUI master).
Source: [run 2026-12-08](../../runs/2026-12-08-ideogram4-lora-community-findings/01-synthesis.md).

| Item | Reference | Stock ComfyUI | musubi sampling | Grade |
|---|---|---|---|---|
| Last text-encoder tap | raw layer output, no final norm | raw with the text-only Qwen3-8B file; **through the final norm** with the full Qwen3-VL-8B file (`Qwen3VL_8BConfig` inherits `final_norm=True`) | raw | E3 |
| First sigma | **0.99988** (schedule clamp, t = 1.234e-4) | 0.99988 | 1.004 (see above) | E3 |
| Last sigma | 5.5e-4 | 0 | as reference | E3 |
| Latent de-normalisation | `z*LATENT_SCALE + LATENT_SHIFT` (128 fixed constants) | Flux2 identity format; the VAE applies its BN running stats | reference constants | E3 |
| Negative pass | separate unconditional DiT, image-only | separate DiT when wired to DualModelGuider | LoRA'd conditional DiT by default | E3 |
| Guidance (20-step default) | 7.0, then 3.0 on the last 2 steps | one constant cfg per guider; the stock `CFGOverride` node can set 3.0 from about 80% of the schedule | from the preset | E3 (ComfyUI route derived, not run) |
| LoRA on the FP8 DiT | n/a | merged with stochastic rounding, or patched at run time under memory pressure; no user switch found | run-time hooks; merging refused | E3 |

- Nobody else has reported or fixed the text-encoder, first-sigma or latent items, as of
  2026-12-08. [absence, E3/E4 search]
- A ComfyUI patch that sets `sigmas[0] = 1.004` matches neither implementation, because ComfyUI
  also scales the starting noise by the first sigma. [E3, derived]
- One custom-node README measures the gap between merging and hooking the same LoRA: 4.0% on the
  FP8 DiT, against 0.2% in fp32. The method is not stated. [E4]
- The reference's `docs/pipeline.md` states the time convention backwards relative to its code.
  Trust the code. [E3]
- **Our result:** we found the text-encoder and latent divergences independently and patched them
  locally [E2]. Our earlier attribution of 1.004 to the reference was wrong. [E3 contradicts E2]

## Outside training evidence (2026-12)

Source: [run 2026-12-08](../../runs/2026-12-08-ideogram4-lora-community-findings/01-synthesis.md).
The record is thin. No outside source publishes a measured outcome for an Ideogram 4 style LoRA.

- **A style-LoRA how-to guide (2026-06, ai-toolkit, Ideogram 4 FP8)** [E5: config + opinion, no sample grids or
  comparisons] ([source](https://estylon.substack.com/p/training-an-ideogram-4-style-lora)):
  - settings: 30-60 images, JSON sidecar captions, trigger injected by the trainer (not in captions), rank 16/16
    (32 for complex styles), AdamW 8-bit, LR 1e-4 with no LR schedule named, 2500 steps, batch 1, 1024, caption
    dropout 0.05, EMA 0.99, timestep `linear` with `content_or_style: balanced`, text encoder frozen;
  - judged with the trainer's own sampler at guidance 4, 30 steps, 768² (no asymmetric CFG, no split), strengths
    0.5 / 0.75 / 1.0; picks the best save, not the last ("1000-1750" if late saves look burned);
  - claims (unmeasured): consistent `style_description` fields are what the trigger binds to; transcribe visible
    text in captions or the LoRA garbles text; late checkpoints damage text and layout;
  - its bbox example is `[x1, y1, x2, y2]` in pixels, which conflicts with Ideogram's verifier
    (`[ymin, xmin, ymax, xmax]`, 0-1000; see § JSON caption schema).
  - Agrees with ours (E1/E2): best save before the end; usable strength 0.75-1.0; slower LR (1e-4) worked better.
  - Read in ai-toolkit's code (2026-12-15) [E3]:
    - its EMA 0.99 is a ~100-step window, and the saved LoRA is the EMA. The config default is
      0.999 with no warm-up (~1000-step lag);
    - `balanced` is a uniform draw over timesteps;
    - its advice to "lean to `style`" biases toward **low** noise under `linear`. No comparison
      exists for any of these [absence].
- **Published settings (no outcomes)** [E3 configs, E4 READMEs]:
  - a film-look style LoRA: 1.5e-5, rank 32/32, 3000 steps x accumulation 2 on 87 images, EMA 0.99;
  - a README style recipe: 1e-4, rank 32/32, 2500 steps on 66 images;
  - a starter trainer's demo: 2e-4, rank 16/8, 500 steps;
  - SimpleTuner's example: 1e-4 with Lion, 100 warmup steps;
  - two ai-toolkit guides: 1e-4, AdamW8bit, rank 16-32, 1500-3000 steps.

  Nothing public goes above 2e-4. Alpha equals rank in most of them. The hosted SimpleTuner
  default is rank 32 / alpha 4.
- **Trainer defaults** [E3]:
  - diffusers: 1e-4 constant, rank 4/4, a 500-step warmup unless overridden, 512 px.
  - OneTrainer preset: 5e-5 at 512 px.
  - musubi and ai-toolkit: no Ideogram-specific LR.
  - All of them use logit-normal timestep sampling, std 1.5 with a resolution shift, except ai-toolkit (linear or sigmoid, shift 1.0) and the starter trainer (std 1.0).
- **No public trainer trains the unconditional DiT or the text encoder** for Ideogram 4 by
  default. ai-toolkit only loads an optional "unconditional LoRA" for the negative pass. [E3]
- **No public report** of weak style, an unbound trigger, an isolated good checkpoint or fading
  style. [absence; Reddit not searched]
- **Published triggers sit inside the JSON style fields** (`art_style` or the aesthetics slot), or
  there is no trigger. [E4]

## Memory and speed (measured, 96 GB workstation GPU, RTX PRO 6000 class)

Training: LoRA rank 32 / alpha 32, AdamW8bit, batch 1, SDPA, latents and BF16 text pre-cached,
captions ~850 tokens median (probe) or ~320 (real run). Peaks from `nvidia-smi` (allocator cache
included).

| Bucket | Gradient checkpointing | Peak VRAM | Speed |
|---|---|---|---|
| 1024² | off | 93.7 GB (fits, barely) | 1.60 s/it |
| 1024² | on (probe) | 26.3 GB | 2.10 s/it |
| 1024² | on (real run, 225 images) | ~22 GB | 1.73 s/it |
| 1536² | off | OOM | — |
| 1536² | on | 34.4 GB | 4.75 s/it |
| 2048² | off | OOM | — |
| 2048² | on | 47.7 GB | 9.52 s/it |

- Use gradient checkpointing always: it is quality-neutral and costs ~30% at 1024, while 1024
  without it leaves no headroom. Even 2048 with it uses half the card, so batch > 1 is open.
- Planning guide (batch 1, probe speeds): 3,000 steps ≈ 1.75 h at 1024, ≈ 4 h at 1536, ≈ 8 h at 2048.
- LoRA file at rank 32: 341 MB.
- Inference (both DiTs, text encoder, all on GPU): **31-40 GB peak** depending on size (33.2 GB at
  1024x1536, 40.0 GB at 1344x2016), **~14.5 s per 1024 image** at 20 steps.
- Pre-measurement estimates were wrong both ways: pessimistic with checkpointing, optimistic
  without (no-checkpointing 1024 is ~94 GB, not ~25-48 GB). Community numbers for comparison:
  SimpleTuner 15.6 GiB at batch 1 (H100, FP8, rank 32, checkpointing); ai-toolkit ~17 GB on a
  24 GB card. [community]

## Pitfalls

- **Same-seed reruns do not reproduce.** A musubi LoRA rerun with identical seed, captions, arguments
  and trainer commit gave unrelated weights (mean per-module cosine of B·A ~0.14 at 250-1000 steps).
  Treat every rerun as a new seed. Cause not traced (candidates: unseeded bucket shuffle,
  nondeterministic kernels, dataloader workers). [E2, measured]

- **"Image blocked by safety filter" drawn by the model.** The base model sometimes renders a
  placeholder image with that text itself. It is model behaviour, not a pipeline filter (nothing
  in musubi blocks the output). Seen with a trigger slug plus a portrait prompt; plain-text
  prompts make it more frequent per ComfyUI's docs. Treat such a sample as a prompt problem,
  not a training failure. [observed]
  - The reference code only calls external moderation, which rejects the prompt or image. The
    card is drawn by the model. [E3]
  - Outside reports (reference issue #14) [E4]:
    - seed-dependent;
    - 163 of 228 renders blocked in one ComfyUI sweep;
    - about 40% still blocked with JSON prompts;
    - one commenter names `style_description` as a trigger [E5]. Our trigger phrase lives in the style fields.
  - Mitigations: abort early and re-seed (a latent-variance detector node), or musubi's 1.004
    start (see above). Neither is measured. Count cards per checkpoint before rating style.
- **wandb 0.22 under systemd ignores `~/.netrc`.** A run launched as a systemd unit logged nothing
  until `WANDB_API_KEY` was exported in the launch script, read from the netrc entry at runtime
  (never written into the script). [observed]
- **Box order:** see the schema section; convert x-first VLM output before it reaches a caption.
- **Text-encoder limit:** a looping VLM captioner can run past 2,048 tokens; reject such captions
  rather than letting them truncate. [observed]
- **Non-commercial licence** applies to outputs and LoRAs trained on these weights; check before
  any commercial use.

## Experiments

- [2026-12-07 caption prompt series (v1 → v3.2)](../experiments/2026/2026-12-07-ideogram4-caption-prompt-series.md)
- [2026-12-07 LoRA r01](../experiments/2026/2026-12-07-ideogram4-lora-r01.md)
- [2026-12-12 LoRA series r02-r10](../experiments/2026/2026-12-12-ideogram4-lora-series-r02-r10.md): judge with dataset-voice prompts; usable strength 0.75-1.0; CFG 5 vs 7 immaterial (E2)
- [2026-12-15 LoRA series r11-r15](../experiments/2026/2026-12-15-ideogram4-lora-series-r11-r15.md): keeper recipe (1.2e-4 peak, cosine restarts 4×400 with 1% floor, 1456, step 1650); minima repeatable across seeds (E1)

## History

- 2026-12-15: inference split test (LoRA on high- vs low-noise steps only): style and identity drift both form at high noise [E2].
- 2026-12-14: added the 2026-06 ai-toolkit style-LoRA guide (E5) to outside evidence.

- 2026-12-07: created from this repo's Ideogram 4 spike (recon, VRAM probe, captioning rounds,
  first LoRA run setup).
- 2026-12-08: added the reference/ComfyUI/musubi inference table, musubi's 1.004 start and its
  LoRA'd negative pass in trainer samples, outside training evidence, and safety-card reports.
  Corrected our attribution of 1.004 to the reference
  ([run 2026-12-08-ideogram4-lora-community-findings](../../runs/2026-12-08-ideogram4-lora-community-findings/01-synthesis.md)).
- 2026-12-12: musubi training-dynamics facts read from code (scale, optimizer and scheduler
  defaults, seed, timestep options, post-hoc EMA traps, trainer-sample size and CFG path)
  ([run 2026-12-12-style-lora-peak-then-fade](../../runs/2026-12-12-style-lora-peak-then-fade/01-synthesis.md)).
- 2026-12-15: timestep options extended (per-bucket default, `logsnr` defaults, the high-noise A/B
  arm); post-hoc EMA traps extended (Self-Flow stub, file-vs-step units, metadata and dtype, r14's
  0.21% at an LR minimum, E2); ai-toolkit how-to settings read in code
  ([run 2026-12-15-ema-timestep-bias](../../runs/2026-12-15-ema-timestep-bias/01-synthesis.md)).
