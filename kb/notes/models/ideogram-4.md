---
question: What are Ideogram 4's training facts, caption schema, musubi-tuner usage, memory and speed, and pitfalls?
run: none (source: this repo's Ideogram 4 spike, 2026-12; notes in the untracked sidecar)
date: 2026-12-07
retrieved: 2026-12-07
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

- **"Image blocked by safety filter" drawn by the model.** The base model sometimes renders a
  placeholder image with that text itself. It is model behaviour, not a pipeline filter (nothing
  in musubi blocks the output). Seen with a trigger slug plus a portrait prompt; plain-text
  prompts make it more frequent per ComfyUI's docs. Treat such a sample as a prompt problem,
  not a training failure. [observed]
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
- [2026-12-07 LoRA r01](../experiments/2026/2026-12-07-ideogram4-lora-r01.md) (results pending)

## History

- 2026-12-07: created from this repo's Ideogram 4 spike (recon, VRAM probe, captioning rounds,
  first LoRA run setup).
