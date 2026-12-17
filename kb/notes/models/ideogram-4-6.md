---
question: What is Ideogram 4.6 Dev, how does it differ from Ideogram 4, how is it sampled, captioned and trained, and what are its editing uses, licence and pitfalls?
run: 2026-12-15-ideogram-4-6
date: 2026-12-15
retrieved: 2026-12-15
intensity: standard
shape: kb
confidence: well-supported (architecture, sampling, caption format, trainer support); uncertain (style-LoRA recipe, training-adapter effect, reference-based styling)
supersedes: []
volatile: true
audience: agents
---
# Ideogram 4.6 Dev

**TL;DR**

- **What it is:**
  - Ideogram 4.6 Dev (released 2026-12-09) is a 9.3B single-stream DiT. It has **one DiT and no unconditional branch**,
    and samples **CFG-free in 12 Euler steps**. [E3]
  - It edits from reference images, ships a magic-prompt rewriter, and has a Snapback pixel-restore post-process. [E3]
  - It keeps Ideogram 4's Qwen3-VL-8B encoder (2048-token limit) and JSON caption family (bbox `[ymin,xmin,ymax,xmax]`,
    0-1000). [E3]
  - It ships bf16 weights, plus fp8, nf4 and int8 variants. [E3]
  - The licence allows commercial use under US$1M annual revenue. [E3]
- **Training:**
  - Ideogram 4 caches and LoRAs do not carry over. [E3 caches; E3 hosted-runner statement for LoRAs, no direct test]
  - musubi-tuner has **no** 4.6 support. ai-toolkit, SimpleTuner, DiffSynth-Studio and diffusers do. [E3]
  - The official recipe (rank 256, LR 1e-5, batch 48) and the community recipe (rank 16-32, LR 1e-4, batch 1, plus a
    training adapter) disagree. No source has measured either on a style LoRA. [E3 settings; absence of outcomes]
- Source: [run 2026-12-15-ideogram-4-6](../../runs/2026-12-15-ideogram-4-6/01-synthesis.md). Nothing here is our own
  measurement yet.

## Facts: architecture vs Ideogram 4

| Item | Ideogram 4 ([note](ideogram-4.md)) | Ideogram 4.6 Dev | Grade |
|---|---|---|---|
| DiT | ~9.3B, 34 layers, single-stream; separate conditional and unconditional DiTs | 9.3B, 34 layers, single-stream; **one DiT**. Width 4608, 18 heads, SwiGLU 12288, QK-RMSNorm, 3D MRoPE (24/20/20) | E3 |
| Guidance | asymmetric CFG 7 → 3, 20 steps | **none**: 12 steps, one pass per step | E3 |
| Text encoder | Qwen3-VL-8B, 13 taps, 2048 tokens | same (taps 0, 3, ..., 33, 35), 2048 tokens | E3 |
| VAE / latents | Flux2 VAE, 16× | same family, 16× (8× VAE + 2×2 patch); **latent normalisation changed** | E3 |
| References | none | VAE latents patched 4×4 (one token per 32×32 px) via `ref_latent_proj`; **20,480-token budget**; named "image 1", "image 2" | E3 |
| Output size | ~2K native | up to 4096² total pixels, sides a multiple of 16; references snap to 32 | E3 |
| Weights | FP8 only | bf16 (38 GB with encoder, VAE and rewriter); fp8 21 GB; nf4 14 GB; int8-convrot in the Comfy repo (~8.9 GiB DiT) | E3 |

- How guidance was removed is **unpublished**. Third-party trainers call the model "distilled"; Ideogram's docs do not.
  The preset name `V4_6_TURBO_12` is the only hint. [E3 absence; E4 third-party]
- Whether 4.6 was initialised from Ideogram 4 is unknown. The shapes are the same class. [G]
- Hosted 4.6 (including the "Precise Edit" mode behind the leaderboard claims) differs from the open Dev weights. [E3
  README]

## Inference

- **Sampling profile:** preset `V4_6_TURBO_12`. [E3: `sampler_configs.py`, ComfyUI tutorial]
  - Euler, 12 steps, **mu 1.25, std 2.25, alpha 0.25**, logit-normal with resolution shift
    `mean = mu + alpha·ln(H·W/512²)`.
  - In ComfyUI, set these by hand: the scheduler node defaults are 20 / 0 / 1.75 / 0.5. [E3/E4]
- **CFG:** off by default. A LoRA trained with caption dropout may use CFG; the official `infer_lora.py` defaults to
  guidance 3 at 48 steps and says to try both. [E3] DiffSynth advises 1.5-2.0 at most if CFG is used. [E3]
- **First sigma** may differ from Ideogram 4's 0.99988. A summariser read ~0.99945; check this in the code. [E3
  unverified]
- **Magic prompt:** a Qwen3-VL-8B LoRA rewrites a plain prompt into the JSON caption. [E3]
  - Text-to-image takes two LLM calls. The edit variant also sees the reference images. [E3]
  - In ComfyUI, apply the LoRA to the encoder to get the caption, then encode the caption without the LoRA. [E3]
  - Output is sampled, so the same seed does not reproduce. The local rewriter differs from ideogram.ai's. [E3]
  - It adds ~20 s, helps short prompts and hurts long ones, and sometimes injects text nobody asked for. [E4]
  - Hosted rewriter options send prompts and images off-box. [E3]
  - **Turn it off for evaluation grids.** [G]
- **Editing:** describe only the change and what must not move, one change per run. [E3 docs]
  - In ComfyUI, `Set Reference Multi Latent` needs the VAE connected, or the references are **silently ignored**.
    Resize inputs to a 32 px grid. [E3]
  - The official edit script has no denoise or strength control. [E4] The ComfyUI template is unchecked.
- **Snapback:** a pixel-space post-process, not part of the model. [E3]
  - It restores pixels whose blurred colour moved less than a threshold. Defaults: change_threshold 15, blur 8,
    feather 60, shade match on. [E3]
  - It helps local edits, and **undoes whole-image restyles and colour grades**. Ideogram's LoRA example turns it off.
    [E3; E4 × 3]
- **Measured edit preservation** (outside, small samples):
  - Single local edits leave 82-99% of pixels unchanged (within 8 brightness levels), against 36-81% for Qwen Image 2.1.
    [E4]
  - Background swaps, relights and text placement fray. [E4]
  - Qwen Image Edit 2511 holds up better over repeated edits and relighting. [E4]
- **Speed:** 3.5 s for int8 at 1 MP on a 24 GB consumer card. [E4] Expect roughly 3× faster than Ideogram 4 per image (12
  passes vs 40). [G]

## Caption format

- Same family and verifier as Ideogram 4: `caption_verifier.py`, key order checked, minified with `ensure_ascii=False`,
  uppercase `#RRGGBB` palettes (up to 16 in style, up to 5 per element). [E3]
- Differences from the [Ideogram 4 schema](ideogram-4.md#json-caption-schema): [E3]
  - `high_level_description` and `style_description` are **optional**. `compositional_deconstruction` is required.
  - Element key order is explicit: `obj` = type, bbox, desc, color_palette; `text` = type, bbox, text, desc,
    color_palette.
  - Whether Ideogram 4 checked the same element order is undiffed.
- **Edits use a second schema**, `instruction_caption`, with five ordered keys and no bboxes: `high_level_instruction`,
  `content_change_instructions`, `content_that_stay_the_same`, `style_change_instructions`,
  `style_that_stay_the_same`. [E3]
- Plain text now "works, but JSON gives the best results". Ideogram 4's docs said plain text would not work. [E3]
- The trigger still belongs inside the JSON. [G: carried over from
  [trigger-words-and-phrases](../practices/trigger-words-and-phrases.md)]
- Run the 4.6 verifier over an Ideogram 4 caption set before reusing it. [G]

## Training

**Trainers** (as of 2026-12-15) [E3 code]:

| Trainer | 4.6 support | Notes |
|---|---|---|
| diffusers `train_dreambooth_lora_ideogram4_6.py` | yes | Ideogram's own route. Requires `--disable_training_autocast`: autocast gives gray or noisy output under bf16 and NaN under fp16. `--training_adapter_path` exists only in open PR #15560, which also refuses a quantised base. |
| ai-toolkit (`ideogram4.6`, "experimental") | yes | Training adapter via `assistant_lora_path`, kept live and never merged, off while sampling. The UI default reportedly sets it. [E3 lane read, **partial**: default not verified] |
| SimpleTuner (`model_flavour=4.6`) | yes | Reportedly loads the adapter by default (`disable_assistant_lora`). [**unverified**] `ideogram_auto_json` wraps plain captions. Has `lora_format=comfyui`. Example config: Lion, LR 1e-4, 1000 steps. |
| DiffSynth-Studio (`examples/ideogram4_6`) | yes | LoRA and full fine-tune. Batch fixed at 1 per process. LoRA targets include `adaln_modulation`. |
| OneTrainer | no | 4.0 files only. |
| musubi-tuner | **no** | No code at `f8a1b03`, no PR, no branch. Feature request #1174 (2026-12-09) has a Backlog label, no project, no maintainer reply. [E3/E4] |

**Official recipe** (`examples/lora_training`, wraps the diffusers trainer) [E3, verified]:
- rank/alpha 256/256, LR 1e-5 constant, AdamW (β2 0.95, eps 1e-15);
- batch 48 (8 GPUs × 6), 2500 steps, EMA 0.999;
- caption dropout 0.1, which drops caption and reference together "so guidance works at inference";
- logit-normal mean 1.0, std 1.0, plus resolution shift;
- fp32 LoRA on a bf16 base, no autocast, 1024 px;
- **no training adapter**.

It is described as a starting point for large restyles. The training timestep distribution differs from the sampling
preset, and no source explains how the two relate. [E3]

**Timestep weighting** [E3, verified in source 2026-12-17]: the official recipe draws, per image,
σ = sigmoid(N(1.0 + 0.5·ln(pixels/512²), 1.0²)), σ the noise level (1 = pure noise; the model's time is 1 − σ),
pixels the training image area, no clamp, uniform loss weighting. Sources: ideogram-oss/ideogram4.6
`examples/lora_training/train_lora.sh:57-58` (`--logit_mean=1.0 --logit_std=1.0`, default
`--weighting_scheme logit_normal`); diffusers `examples/dreambooth/train_dreambooth_lora_ideogram4_6.py:2283-2298`
(the density is used directly as σ, not indexed into the scheduler grid) and `:2311-2312` (t = 1 − σ);
`modular_pipelines/ideogram4_6/before_denoise.py:73-83` (`_resolution_aware_mu`, base 512²);
`training_utils.py:384-386`. sdtrain implements it as `timesteps: ideogram46_official` (first used by r19).

| Setting | σ > 0.5 at 1024² | σ < 0.2 at 1024² | σ > 0.5 at 1456² | σ < 0.2 at 1456² |
|---|---|---|---|---|
| Official recipe (`ideogram46_official`) | 95.5% | 0.10% | 98.0% | 0.03% |
| musubi's Ideogram 4 `ideogram4_shift` | 68% | 8% | 76% | 5% |

**Community recipes** (no measured outcomes) [E4]:
- **Style:** a yarn-art LoRA used the diffusers trainer with the adapter, 18 images, magic-prompt JSON captions, rank 32,
  LR 1e-4 constant, 3000 steps, batch 1, caption dropout 0.05. Its card shows samples only.
- **Character:** two reports, both at LR 1e-4, rank 16-32, batch 1, peaked early:
  - one at step 500 of 1500, after which outfits leaked into unrelated prompts;
  - one at "700-800" steps on ai-toolkit with the adapter, ~11 s/step offloaded on a 12 GB card.

**Training adapter** (`ostris/ideogram_4_training_adapter`, file `ideogram46_training_adapter_v1.safetensors`, 212 MB,
no model card) [E3 file]:
- It is meant to stop a LoRA eroding the guidance-free behaviour. It is used only during training and absent at
  inference. [E4 PR #15560]
- Its construction is assumed to mirror ostris's Krea 2 Turbo adapter: a LoRA trained on the distilled model's own
  outputs. That card warns long runs still degrade. [E4, assumed]
- The PR author claims training without it "gives poor results". [E5] **No ablation exists.**

**Caches:**
- Ideogram 4 latent and text caches cannot be reused, because latent normalisation changed. [E3 SimpleTuner]
- Text features per token are the same as Ideogram 4 (~106 KB bf16). [G]
- If a trainer stores text padded to 2048 tokens, each image costs ~218 MB on disk. [G]

**Validation:** all trainers default to CFG-free, 12-step sampling. ai-toolkit turns the adapter off while sampling.
[E3]

**Ideogram 4 knowledge that may change** [G]:
- On Ideogram 4 the LoRA delta was read through ~7× CFG. With no CFG it is read at gain 1.
- The [peak-then-fade](../practices/peak-then-fade.md) dynamics and usable strengths need re-measuring.
- A bf16 base removes the FP8 merge-vs-hook parity gap recorded for Ideogram 4 in ComfyUI. int8-convrot is unknown.

## Customisation uses

- **Local edits:** lettering, small objects, expressions, removals. One change per edit, Snapback on. [E3 docs; E4
  measurements]
- **Multi-reference composition:** combine "a subject, product or style from several images". [E3 vendor claim] No
  outcome data.
- **Style via reference images:** **no evidence** that a reference carries brushwork or palette onto a new subject. One
  measured "redraw in a new style" request barely changed the style. With Snapback on, the output was 98.4% identical
  to the source. [E4; absence] Do not treat references as a replacement for a style LoRA. [G]
- **LoRA plus edit:**
  - Replicate's hosted runner applies image LoRAs during edits and stacks several. [E3 hosted]
  - No local report of a text-to-image style LoRA in the edit path. [absence]
  - A text-to-image LoRA trains with a zeroed reference stream. [E3 diffusers]
  - Paired (edit) LoRAs are supported by all four trainers. [E3]
- **Speed LoRAs:** TurboTime (moved from Ideogram 4 "without additional training") claims 4 steps. At 2 steps it
  degrades typography and drifts on edits. Its speed-up claims are unbenchmarked. [E4]

## Licence

- **Code:** Apache-2.0. [E3]
- **Weights:** "Ideogram 4.6 Non-Commercial". [E3, verified]
  - Non-commercial use is allowed.
  - **Commercial use is allowed if total annual revenue, including affiliates, is under US$1M.**
  - Offering the model as an API or hosting service needs a separate agreement.
  - The licence also governs generated images.
- The repos are gated: accept the terms. [E3]
- Whether a LoRA counts as a covered derivative is not stated. [G] Read the full licence file before commercial use;
  this run did not open it.
- **This differs from Ideogram 4**, which is plain non-commercial ([note](ideogram-4.md)).

## Pitfalls

- **Scheduler node defaults are wrong for 4.6.** Set mu, std and alpha by hand. [E3/E4]
- **References are ignored silently** if the reference-latent node has no VAE. [E3]
- **int8 edits may ignore the reference** (ComfyUI #18357, a 16 GB card; not reproduced on a 4090). bf16 works. Check
  with an int8 vs bf16 A/B on the card in use. [E4]
- **Do not train with autocast** (diffusers): it corrupts the forward pass. [E3]
- **Snapback undoes restyles.** Turn it off for whole-image changes and for style evaluation. [E3/E4]
- **Magic-prompt randomness:** a rewritten caption changes between runs. Never A/B with it on. [E3]
- **Colour and transparency:** true black renders as charcoal, bright yellow as mustard. Hex codes can print as visible
  text. A "transparent" background renders as a fake checkerboard. Overlapping bboxes broke one prompt-builder's
  layout. [E4]
- **Long literal text strings** misspell. Short display text is fine. [E4]
- **The safety-card placeholder** seen on Ideogram 4 was not seen in one 14-prompt test. The Hive filters in the
  reference code are skipped when no API key is set. [E4; E3]
- **Ideogram 4 LoRAs:** "Don't assume a 4.0 adapter will work." [E3 Replicate] No direct test exists.

## Open

- Does the training adapter help or hurt a style LoRA? Needs our own A/B.
- Which timestep weighting captures painterly texture on 4.6?
- Does the diffusers edit trainer cap caption plus references at 2048 tokens?
- Is the base usable at CFG > 1 with a null caption?
- Do the DiT tensors match Ideogram 4 (shared initialisation)? A safetensors header diff would settle it.
- Do LoRAs from each trainer load identically in ComfyUI's 4.6 nodes?
- VRAM and speed for bf16 LoRA training on a 96 GB card: unmeasured.
- Raw `scheduler.py`: first sigma and clamps. Is the text-encoder final-norm divergence also present in ComfyUI for
  4.6?
- Why is the magic-prompt LoRA 0.8 GB in the Comfy repo and 2.9 GB in the zoo?

## History

- 2026-12-15: created from [run 2026-12-15-ideogram-4-6](../../runs/2026-12-15-ideogram-4-6/01-synthesis.md)
  (3 lanes; verifier gate PASS, 13 sampled: 9 supported, 2 partial, 2 unreachable on sheet defects).

## Measured on our setup (2026-12-15, ComfyUI v0.49.1, 96 GB workstation GPU shared with a training job) [E2]

| | int8 convrot | bf16 |
|---|---|---|
| Peak VRAM (ComfyUI) | 24.4 GB | 40.7 GB |
| Magic prompt off, per image | 32-34 s | 18-20 s |
| Magic prompt on, per image | 220-314 s | 60-77 s |

- bf16 is **faster** than int8 here, not only more precise (int8 dequantisation costs more than it saves on this card).
- Magic off: int8 and bf16 give near-identical images per seed. Text rendering excellent on the template poster.
- Magic on rewrites a long JSON caption into its own (~2.4k chars) and moved a visionary-art prompt toward a
  more photographic, less ornate look; for hand-written JSON captions, run with magic off.
- Edit (bf16, Snapback on): subject kept pixel-faithful, background replaced as instructed; 16 s (magic off), 28 s (on).
