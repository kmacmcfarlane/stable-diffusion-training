---
lane: i2
run: 2026-12-15-ideogram-4-6
date: 2026-12-15
sources: 22
confidence: well-supported
---
# Ideogram 4.6 Dev: training ecosystem (lane i2)

Grades per the brief: E3 code checkable, E4 reported outcome by a named source, E5 opinion, G (ungraded
gap). All repo facts below were read from shallow clones made 2026-12-15 into the scratchpad
(`.../scratchpad/i2/`); commit hashes are the clone HEADs, not the commits that introduced a feature (shallow).

## TL;DR

- **Four trainers support 4.6 LoRA today; musubi-tuner does not.** ai-toolkit (arch `ideogram4.6`), SimpleTuner
  (`model_flavour=4.6`), DiffSynth-Studio (`examples/ideogram4_6`) and the diffusers DreamBooth trainer (Ideogram's
  own recommended route) all ship 4.6 code, all dated 2026-12-09..11. OneTrainer has only 4.0 files in its tree. [E3]
- **musubi-tuner: no support, no PR, no branch.** Only issue #1174 (opened 2026-12-09, state Backlog, no maintainer
  reply, no linked PR). The musubi checkout's HEAD is `f8a1b03` (2026-09-27) with no 4.6 string anywhere. [E3 for
  tree; E4 for the issue page]
- **The big difference from 4: 4.6 Dev is a CFG-free 12-step distilled model, and ostris published a "training
  adapter"** (`ostris/ideogram_4_training_adapter`, `ideogram46_training_adapter_v1.safetensors`, 212 MB, ~2026-12-09).
  ai-toolkit and SimpleTuner load it by default and keep it live (never merged) while training; it is off when
  sampling or exporting. The diffusers PR that adds it (#15560) is approved but still open. [E3 for defaults; E4 for
  PR status]
- **Ideogram's official recipe is very different from our musubi settings:** rank/alpha 256, LR 1e-5 constant, batch 48
  (8 GPUs x 6), 2500 steps, caption dropout 0.1, EMA 0.999, logit-normal mean 1.0 std 1.0, fp32 LoRA weights, no training
  adapter. It is a "starting point" for a large t2i/edit job, not tuned for a 225-image style set. [E3]
- **Community style-LoRA outcomes are thin.** The one published t2i style LoRA with full metadata (yarn art,
  diffusers trainer + training adapter, rank 32, LR 1e-4, 3000 steps, 18 images, JSON captions) shows six sample
  prompts on its card but no comparison against base or without the adapter. A character LoRA reports best at step
  500 of 1500 (identity kept, outfit leaked later). No measured style-LoRA study exists. [E4 shown, claims E5]
- **Recommendation (E5, my judgement from the code):** use ai-toolkit with the training adapter for the first 4.6 style
  run (most mature, matches our JSON captions, has the community's only working recipes); keep diffusers' official
  trainer as the reference cross-check. Wait for musubi unless a port is cheap. Expect lower LR sensitivity than 4
  and plan checkpoint-sweeps early (100-step saves).
- **Not measured anywhere:** VRAM/speed for 4.6 LoRA on a 96 GB card, effect of the adapter on a style LoRA, ComfyUI
  parity of LoRAs from each trainer. We must measure these ourselves.

## Findings

### 1. Per-trainer table (deliverable 1)

| | ai-toolkit | SimpleTuner | DiffSynth-Studio | diffusers DreamBooth LoRA (official) | musubi-tuner |
|---|---|---|---|---|---|
| Support | yes, `ideogram4.6`, group "experimental" in UI | yes, `4.6`, `4.6-fp8`, `4.6-nf4`; 4.6 is the default flavour | yes, LoRA + full FT | yes, `train_dreambooth_lora_ideogram4_6.py`; adapter option in open PR | **no** |
| Repo, commit | ostris/ai-toolkit `5124595` (2026-12-11); `extensions_built_in/diffusion_models/ideogram4/ideogram46.py` | bghira/SimpleTuner `b56feec` (2026-12-14); `simpletuner/helpers/models/ideogram/model.py`, `documentation/quickstart/IDEOGRAM4.md` | modelscope/DiffSynth-Studio `1754c04` (2026-12-15); `examples/ideogram4_6/model_training/` | huggingface/diffusers `a83cd62` (2026-12-15); `examples/dreambooth/` | kohya-ss/musubi-tuner `f8a1b03` (2026-09-27) |
| Base files | `ideogram-ai/Ideogram-4.6-dev` (bf16, 38 GB), quantised on load (`convrot8`/`qfloat8`) | BF16, official FP8, official NF4 repos; `base_model_precision=no_change` | BF16 / fp8 / nf4 ModelScope repos | BF16 default; nf4 (QLoRA) and SDNQ fp8 supported; quantised base rejected with the adapter | n/a |
| LoRA targets | `target_lora_modules = ["Ideogram4Transformer2DModel"]` (class-level: all Linear in the DiT; exact set not enumerated by me) | `DEFAULT_LORA_TARGET = ["qkv","o","w1","w2","w3"]` | script: `to_q,to_k,to_v,to_out.0,w1,w2,w3,adaln_modulation` (fp8/nf4: fused `qkv,o,...`) | `to_q,to_k,to_v,to_out.0,w1,w2,w3` (`--lora_layers` overrides) | n/a (4: attn qkv/o + w1/w2/w3, cond DiT) |
| Captions | JSON `.txt` sidecar; has an "ideogram_4_prompt" captioner section | `ideogram_auto_json=true` wraps plain captions into the t2i schema; native JSON passes through; edit = `instruction_caption` | metadata.json with image + JSON caption (example set is 4's) | imagefolder `metadata.jsonl`; JSON recommended, plain works worse; `--upsample_prompt` can rewrite plain captions at cache time | n/a |
| Default LR / steps / rank | no 4.6 default; UI default rank 32; community 1e-4 | example config: rank 32, LR 1e-4 constant_with_warmup 100, Lion (optimi), 1000 steps, batch 1, `max_grad_norm 0.01`, EMA off | example: LR 1e-4, rank 32, 5 epochs x `dataset_repeat 100`, 1 MP | script defaults: rank 4, LR 1e-4, 512 px; official recipe: rank 256, 1e-5, 2500 steps | n/a |
| VRAM / speed | none published for 4.6; one outside report: 12 GB RTX 4070 with offload, ~11 s/step (see 3) | docs: "tiers are starting presets, not measured minimums for 4.6"; BF16 DiT alone ~18 GiB | low-VRAM *inference* measured 15.8 GB; no training figure | none given | n/a |
| Editing (paired) LoRA | yes: same model class, edits when dataset has control images; multi-reference supported (`multi_control_paths`) | yes: before/after datasets via `conditioning_data`, multi-reference, auto-generated blur pairs | yes: `edit_image` field in metadata, `--data_file_keys image,edit_image` | yes: `--reference_column` | n/a |
| Training adapter | `model.assistant_lora_path`, UI default set to the ostris adapter | loaded by default for standard PEFT LoRA; `disable_assistant_lora=true` to skip | `--preset_lora_path/--preset_lora_model` exist (generic); no 4.6 adapter documented | `--training_adapter_path` only in open PR #15560 | n/a |

Sources: `ai-toolkit/extensions_built_in/diffusion_models/ideogram4/ideogram46.py` L44-76, L150-237;
`.../ui.tsx` L2674-2716; `SimpleTuner/simpletuner/helpers/models/ideogram/model.py` L83-86;
`documentation/quickstart/IDEOGRAM4.md`; `simpletuner/examples/ideogram/4.6/default/peft-lora/config.json`;
`DiffSynth-Studio/examples/ideogram4_6/model_training/lora/*.sh`, `docs/en/Model_Details/Ideogram-4.6.md`;
`diffusers/examples/dreambooth/train_dreambooth_lora_ideogram4_6.py` L1607-1611, `README_ideogram4_6.md`. Grade E3 throughout.

Further trainer facts:
- **OneTrainer** (`68204e7`, 2026-12-15): `modules/modelLoader/IdeogramModelLoader.py` etc. exist but none mention 4.6. Treat as 4.0 only. [E3, absence of string; I did not read the loader to confirm which version it loads]
- **kohya sd-scripts**: not checked (no sign it is relevant to a DiT of this kind). [G]
- **SimpleTuner notes** (quickstart L192): 4.0 caches cannot be reused for 4.6 (latent normalisation changed); the 4.6 text cache holds raw 13-layer Qwen features, ~104 MiB for a 512-token caption; CFG-free validation, 12 steps; "leave the 4.0 upsampler, negative prompts, and separate unconditional transformer off". Model code raises if an unconditional transformer is requested for 4.6. [E3]
- **DiffSynth notes**: batch size is always 1 per process (packed single sequence); `cfg_scale` default 1.0 and "the model was not trained with CFG" so use 1.5-2.0 at most; `snapback` and the magic-prompt upsampler are not part of the pipeline. [E3, docs]
- **ai-toolkit sample defaults** in the UI for 4.6: guidance 1.0, 12 steps; train timestep options `linear` or `sigmoid`. [E3 `ui.tsx` L2690-2700]
- **Text encoder 4.6**: `Qwen3-VL-8B-Instruct`, 13 hidden-state layers (0,3,...,33,35), max 2048 text tokens, same as 4; reference tokens up to 20480. [E3 `docs/model_architecture.md`]

### 2. Official scripts in Ideogram's repo (deliverable 2)

Repo `ideogram-oss/ideogram4.6`, clone HEAD `8d4685d` (2026-12-09), `examples/lora_training/`: `README.md`,
`train_lora.sh`, `infer_lora.py` (77 lines). It is a thin wrapper that launches **diffusers**'
`train_dreambooth_lora_ideogram4_6.py` with `accelerate`; Ideogram ships no trainer of its own. [E3]

Defaults (`train_lora.sh`, README table):
- LoRA rank/alpha 256/256 ("suits large changes such as a whole-image restyle; lower ranks suit narrower concepts").
- LR 1e-5, constant, no warmup; AdamW beta2 0.95, eps 1e-15, wd 0.
- Batch 48 (8 GPUs x 6), 2500 steps, checkpoints every 500 with an `ema/` copy; EMA decay 0.999.
- Logit-normal timesteps, `--logit_mean 1.0 --logit_std 1.0`; caption dropout 0.1 (drops caption and input image together,
  "so guidance works at inference"); `--fp32_trainable_params`; `--disable_training_autocast` required (autocast
  corrupts the forward; confirmed by the diffusers README: gray/noisy under bf16, NaN under fp16);
  gradient checkpointing, cached latents, resolution 1024 (multiple of 16), `MAX_SEQUENCE_LENGTH 2048`.
- Inference: `infer_lora.py` defaults to `guidance_scale=3`, 48 steps (a caption-dropout-trained LoRA can use CFG),
  and turns `snapback` off. Model normal path stays 12 steps CFG-free.

Data formats:
- **t2i**: imagefolder with `metadata.jsonl` rows `{"file_name","text"}`; set `REFERENCE_COLUMN=` empty. JSON captions
  "train best". [E3]
- **Edit (image-to-image)**: row adds a reference column, e.g. `reference_path` (must not end in `file_name`);
  `text` is the instruction; pairs "can share one plain-language instruction". The prompting doc defines a stricter
  `instruction_caption` JSON for edits with five ordered keys (`high_level_instruction`, `content_change_instructions`,
  `content_that_stay_the_same`, `style_change_instructions`, `style_that_stay_the_same`), no boxes. [E3 README;
  `docs/prompting.md` read via fetch summary only, not the raw file]
- Sequence budget for edits: reference takes (w/32) x (h/32) tokens; caption plus references must fit
  `MAX_SEQUENCE_LENGTH`.

Training mechanics read from the diffusers script (L2240-2360): noise `x = (1-s)*x0 + s*eps` with sigma drawn from a
resolution-aware logit-normal (mean shifted by `0.5*log(pixels/512^2)`, `alpha=0.5`), model time `t = 1 - sigma`,
velocity target `x0 - eps`, latents batch-norm-normalised, plain MSE (weighting from `compute_loss_weighting_for_sd3`,
logit_normal => 1). Text positions are zero-padded to `max_sequence_length`. Defaults in the script (not the recipe):
`--logit_std 1.5`, `--logit_mean 0.0`, rank 4. [E3]

Note on the official sampler: ComfyUI's page quotes the sampling profile as 12 steps, euler, mu 1.25, std 2.25, alpha
0.25 (docs.comfy.org, retrieved 2026-12-15). The training recipe's logit-normal (mean 1.0, std 1.0) is not the same
distribution; nothing I found explains the relation. [E4 / G]

### 3. Published 4.6 LoRAs and outcomes (deliverable 3)

HF listing for the 4.6 adapter filter (retrieved 2026-12-15): 15 models, dates all within ~5 days of release.

| LoRA | Type | Trainer / recipe stated | Outcome shown vs claimed |
|---|---|---|---|
| `linoyts/ideogram-4.6-yarn-art-lora` | **style, t2i** | diffusers 4.6 script + ostris training adapter (`--training_adapter_path`, from PR #15560); 18 images; captions rewritten to Ideogram JSON with magic prompt; caption dropout 0.05; trigger "yarn art style"; rank/alpha 32; targets to_q/k/v/out, w1/w2/w3, adaln_modulation (the script default has no adaln, so the PR evidently changed it); LR 1e-4 constant, wd 1e-4, 8-bit Adam, batch 1, 3000 steps, seed 0; buckets 1024x1024, 832x1248, 1248x832, 880x1168, 1168x880 | Six unseen-prompt samples (12 steps, no CFG, seed 0). No base-vs-LoRA grid, no step sweep. Shown, not measured. [E4] |
| `inlineresearch/lin-ideogram-4-6-lora` | character | OmniChar (hosted), 10 images, rank/alpha 32, LR 1e-4, 1024, one L40S | Author chose step 500 of a 1500-step run: identity held but later checkpoints "applied the dataset's outfits regardless of the prompt" (overfit/leak). Claim by author. [E4] |
| `siraxe/3dhardware_ideogram_4.6` | edit-style ("Change image to 3dhardware render ...") | none stated | Card says strength 0.7-0.9; calls itself a LoRA-training test. [E4, no metadata] |
| `akhaliq/Ideogram-4.6-dev-TurboTime` | few-step LoRA, repackage of `ostris/ideogram_4_turbotime_lora` | "no additional training"; method unpublished | Claims 4 steps recommended, 2 experimental; 3.7x (H200, 4 steps) and 5.5x (RTX PRO 6000, 2 steps) faster; single prompt, no benchmark. [E4] |
| `linoyts/Ideogram-4.6-dev-DMD2-2steps`, MubitLabs `*-PreciseLock/-BrandVault-ZeroDrift/-EncoderGuard/-TamperLock`, `ausboss/*Outpaint-LoRA`, magic-prompt variants, `a3xrfgb/Hyper-realistic-Weird-people`, `FUSION_ideogram_4.6` (siraxe, Leon1000) | various | not opened | Not examined. [G] |
| Character guide (note.com, 2026-12-13ish) | character, ai-toolkit | rank 16/16, LR 1e-4 constant, adamw8bit, batch 1, 30 images, 1024, convrot8 DiT and TE, training adapter via `assistant_lora_path`, `save_every 100`, JSON captions as `.txt`; low_vram + layer offload; RTX 4070 12 GB | Ran at 1024 on 12 GB at ~1125 s per 100 steps (~11 s/step, offloaded); likeness appears ~100 steps, similar by ~300, "settles" at 700-800. Author's report, no grids reviewed by me. [E4] |

Findings: the only recipe where trainer, adapter, captions and hyperparameters are all published is the yarn-art LoRA,
and it is 18 images. None of the entries reports whether the training adapter helped, or an ablation. Early-peak
behaviour (best at 300-800 steps at LR 1e-4) is consistent across the two character reports; our own 4 result (1650 steps
at similar LR) is in the same order of magnitude but on 225 images. [E4/E5]

### 4. What differs from Ideogram 4 training (deliverable 4)

1. **Guidance-free distilled DiT; one DiT.** 4 had separate conditional and unconditional DiTs and asymmetric CFG; 4.6
   Dev runs one transformer pass per step, 12 steps, preset `V4_6_TURBO_12` (HF card). SimpleTuner raises if an
   unconditional transformer is requested for 4.6. So the "LoRA touches only the cond DiT; negative pass through
   LoRA'd DiT" issue in our 4 notes disappears; LoRA is applied to the one model. [E3 code; E4 card]
   Caveat: the HF card does not call the model "distilled"; DiffSynth, the diffusers README and PR #15560 do. [mixed]
2. **Distillation drift is the new concern and ostris's adapter is the community answer.** The adapter is described by
   the diffusers PR author as "a LoRA meant to be used only while training": fused/kept live under the trained LoRA, not
   saved with it, absent at inference. The same author says training on distilled weights without it "gives poor
   results" (PR #15560, claim, E4/E5). The mechanism comes from ostris's own sibling card for Krea 2 Turbo (generated
   thousands of images from the distilled model, trained a LoRA at LR 1e-5, so later LoRAs train on a "de-distilled"
   base). That card says the adapter only slows breakdown and long runs still degrade; the Ideogram adapter has no
   model card, so its exact construction is **unverified** (assumed analogous). [E4 / inference]
   - ai-toolkit and SimpleTuner enable it by default; the official Ideogram recipe does not use it (it relies on a
     tiny LR 1e-5 and EMA instead). Whether low LR alone preserves distillation is untested in the sources. [E3]
   - The adapter needs a non-quantised base in the diffusers trainer ("raises if the base is quantised"); ai-toolkit
     attaches it live on quantised linears. [E4 PR; E3 code]
3. **Validation without CFG.** ai-toolkit, SimpleTuner and DiffSynth all default to CFG-free 12-step sampling for
   validation; ai-toolkit keeps guidance 1.0 and turns the adapter off while sampling "so samples show the distilled
   model"; SimpleTuner leaves the adapter off in validation by default. The official `infer_lora.py` default (CFG 3,
   48 steps) is only valid for LoRAs trained with caption dropout. [E3] Our musubi CFG-1 "conditional pass" check is
   then simply the normal inference path. LoRA strength in samples: card authors use 0.7-1.0 (siraxe 0.7-0.9). [E4]
4. **Caption dropout is now in recipes** (official 0.1, yarn-art 0.05, ai-toolkit guide 0.05 for 4). musubi 4 had none. SimpleTuner's example uses 0.0.
5. **Timestep/shift.** Official trainer: logit-normal mean 1.0 / std 1.0 plus resolution shift (alpha 0.5 in the
   trainer). 4's musubi path used std 1.5 hard-coded. ai-toolkit offers `linear` or `sigmoid` with shift 1.0 in its
   scheduler config (`ideogram4.py` L46-56). DiffSynth defines `set_timesteps_ideogram4_6` (own template). None publishes
   a comparison between settings for style. [E3 code; G on effect]
6. **Text encoder and rewriter.** Training uses the same Qwen3-VL features pipeline; the text encoder is frozen in all
   trainers. 4.6 ships a magic-prompt LoRA (rewriter) on Qwen3-VL-8B, 2.9 GB in the HF repo, that turns short prompts into
   JSON; the diffusers trainer can use it at cache time (`--upsample_prompt`), and ComfyUI exposes it as a node. Because
   the rewriter reproduces the JSON schema, a style LoRA trained on our own JSON captions will meet rewriter-written
   captions at inference unless the operator bypasses it; style-field wording the rewriter does not generate may
   weaken the trigger. [E3 for existence; interplay is inference, E5]
7. **Cache incompatibility.** 4.0 latent and text caches cannot be reused; latent normalisation changed (SimpleTuner
   quickstart L192). Latent norm constants differ between 4 and 4.6 in SimpleTuner's `latent_norm.py`. [E3]
8. **Editing is in the same model**; a t2i-only LoRA trains with a zeroed reference stream (diffusers L2290). Whether a
   t2i style LoRA keeps edit ability is untested in sources (i3's territory).
9. **Bbox order** unchanged: `[y_min,x_min,y_max,x_max]` 0-1000 per `docs/prompting.md`. [E3]
10. **DiffSynth LoRA targets include `adaln_modulation`**, which none of the other trainers' defaults do except the
    yarn-art card. Whether that matters for style is untested. [E3]

### 5. musubi-tuner status (deliverable 5)

- Issue #1174 "[Feature Request] Ideogram 4.6 support", opened 2026-12-09 by a third party, states 4.6 is "apparently
  distilled" and links ostris's adapter; one comment 2026-12-13 ("Waiting ..."); our operator's thumbs-up; project
  board state Backlog; no assignee, no linked PR (fetched 2026-12-15). [E4]
- PR search "ideogram" shows no 4.6 PR; open ones are #1171 (LoRA eval mode during sampling, 2026-11-22), #1062 (watermark
  masking) and #997 (full-DiT finetune for Ideogram 4 and others, 2026-07-11). Branch search for "ideogram" shows none.
  [E4, fetch summaries]
- Tree: HEAD `f8a1b03` dated 2026-09-27; `grep -i "ideogram.\?4[._]\?6"` over the clone matched no file. The tree's date
  gap relative to open-PR dates is odd (PR #1171 is Nov 22) but consistent with main not having moved. [E3]
- Roadmap: none stated. A port would need: new DiT config (34 layers, 4608 dim, MRoPE (24,20,20), per-type input
  projections, reference stream), single-DiT forward, new latent norm, 4.6 caption/instruction schemas, adapter support.
  Judgement, not sourced. [E5]

### 6. Recommendation and risks (deliverable 6)

Most mature path for a psyart-style t2i LoRA on a 96 GB GPU, ranked:

1. **ai-toolkit, bf16 or `convrot8` base, training adapter on** (`assistant_lora_path` ostris adapter), JSON sidecar
   captions with trigger phrase inside style fields (as for 4), rank 32/32 (a rank above the community's 16-32 is
   unvalidated), AdamW8bit, batch 1, LR 1e-4 constant to start (the only value seen in three independent recipes;
   our 4 cosine-with-restarts floor is not available out of the box), 1024 first, save every 100-250 steps, validate
   CFG-free 12 steps in ComfyUI. Reasons: only trainer whose UI defaults bundle the adapter, edit/t2i in one model, three
   published recipes. Risk: labelled "experimental"; LR schedules limited. [E5 from E3/E4]
2. **Cross-check with the official diffusers recipe** at small scale: rank 32-64, LR 1e-5..1e-4, EMA 0.999 saved in `ema/`,
   caption dropout 0.05-0.1, fp32 LoRA, `--disable_training_autocast`. It is the reference implementation of the loss and
   timestep distribution, so a disagreement between it and ai-toolkit samples localises a bug. Needs gradient accumulation
   for effective batch; on 96 GB, rank 256 is plausible but untested. [E5]
3. **SimpleTuner** if a Lion/optimi workflow or its auto-JSON wrapping is wanted; its example config differs most from
   ours (Lion, `max_grad_norm 0.01`, 1000 steps). `lora_format=comfyui` is the only trainer feature that targets ComfyUI
   key layout explicitly. [E3]
4. **DiffSynth-Studio**: runnable and current, but batch fixed at 1 per process and data repeat/epoch logic instead of
   steps; least aligned with our loop. [E3]
5. **musubi**: wait. If a 4.6 PR appears, re-check it against the 4 findings (initial sigma, negative pass, EMA traps).

Open risks:
- **Adapter effect unverified.** No outside ablation; the adapter has no card. A with/without-adapter pair on our data
  is the cheapest decisive experiment.
- **ComfyUI parity.** 4.6 in ComfyUI is merged-LoRA on int8/bf16 weights; LoRA key formats differ by trainer (SimpleTuner
  writes fused ComfyUI keys; diffusers saves separate to_q/k/v). Not verified that each loads cleanly. [G]
- **Distillation erosion over long runs** (ostris's own Krea-2 caveat); our 4 best-at-1650 behaviour may shift earlier.
- **Rewriter/safety-card interplay** with JSON style fields (the 4 safety-card issue); unreported for 4.6. [G]
- **Non-commercial licence** unchanged; LoRAs are derivatives (card of `lin-ideogram-4-6-lora`).
- Everything is 6 days old; recipes and defaults will move (diffusers PR #15560 still unmerged).

## Implications

1. Plan the 4.6 spike on **ai-toolkit + training adapter**, treating 1e-4 / rank 32 / constant LR / 100-250-step saves as
   the starting point, not our cosine-restart schedule. Wrong if: the adapter damages style capture (test with/without),
   or ai-toolkit's "linear" timestep type under-trains high-noise steps relative to the official logit-normal.
2. Do not wait for musubi; no sign of work. Wrong if kohya posts a port within days (re-check #1174).
3. Cache and caption assets from 4 cannot be reused (latents, text cache); JSON captions can, provided they pass the
   4.6 verifier (same key order and bbox order).
4. Add a CFG-free validation protocol: 12 steps, guidance 1, LoRA strength sweep 0.7/1.0, no CFG-3 grids unless caption
   dropout was used.
5. Budget measurement work: VRAM/speed on 96 GB, adapter ablation, ComfyUI load check per trainer.

## Could not verify

- **Training adapter construction/licence**: no HF card ("No model card"). Mechanism inferred from the Krea 2 sibling card
  and PR #15560 prose. Reddit post linked from musubi #1174 not opened.
- **VRAM and speed for 4.6 LoRA at 1024+ on any trainer**: none published except the 12 GB offloaded RTX 4070 report;
  nothing on 96 GB.
- **ai-toolkit exact LoRA module set**: class-level target; enumeration not done. Defaults for LR/steps: none in code;
  config examples for 4.6 not found in `config/examples` (only UI defaults).
- **OneTrainer 4.6**: tree has Ideogram files but no 4.6 string; loader not read.
- **kohya sd-scripts**: not checked.
- **Raw `docs/prompting.md` of the official repo** was read through a fetch summary only; schema quoted from that.
- **Most HF 4.6 LoRAs** (MubitLabs, FUSION, DMD2, outpaint) were not opened; no sample-image review (fetch returns text only).
- **Official relation between sampling profile (mu 1.25, std 2.25, alpha 0.25) and training logit-normal (1.0/1.0)**.
- The HF model card does not say "distilled"; I rely on other sources for that word.

## Open questions

- Does the adapter help or hurt a style LoRA (A/B on the psyart set)? Where: our own run.
- What LR/step ranges hold at 225 images for 4.6, and does best-checkpoint timing shift versus 4 (1650 steps)?
- Do trainer-saved LoRAs (ai-toolkit, diffusers, SimpleTuner) load identically in ComfyUI's 4.6 nodes? Where: ComfyUI source
  or a load test; lane i3/i1 may know.
- Is a musubi port in progress privately? Where: #1174 thread, kohya's X/Reddit posts.
- Does an ai-toolkit style LoRA keep edit ability (i3)?

## Sources

- kb/notes/models/ideogram-4.md · primary (our KB) · 2026-12-15 · baseline for 4
- https://docs.comfy.org/tutorials/image/ideogram/ideogram-4-6 · primary · 2026-12-15 · files, sampling profile, rewriter
- https://huggingface.co/ideogram-ai/Ideogram-4.6-dev · primary · 2026-12-15 · files, CFG-free 12 steps, pointers (fetch summary)
- https://github.com/ideogram-oss/ideogram4.6 (clone `8d4685d`) · primary · 2026-12-15 · `examples/lora_training/*`, `docs/model_architecture.md`
- https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/prompting.md · primary · 2026-12-15 · caption schemas (fetch summary)
- https://github.com/huggingface/diffusers (clone `a83cd62`) · primary · 2026-12-15 · `examples/dreambooth/train_dreambooth_lora_ideogram4_6.py`, `README_ideogram4_6.md`
- https://github.com/huggingface/diffusers/blob/main/examples/dreambooth/README_ideogram4_6.md · primary · 2026-12-15 · memory options, nf4/fp8
- https://github.com/huggingface/diffusers/pull/15560 · primary · 2026-12-15 · training adapter PR, status open/approved
- https://github.com/ostris/ai-toolkit (clone `5124595`) · primary · 2026-12-15 · `ideogram4/ideogram46.py`, `ui.tsx`
- https://github.com/bghira/SimpleTuner (clone `b56feec`) · primary · 2026-12-15 · quickstart, example config, model.py
- https://github.com/modelscope/DiffSynth-Studio (clone `1754c04`) · primary · 2026-12-15 · `examples/ideogram4_6`, docs
- https://github.com/Nerogar/OneTrainer (clone `68204e7`) · primary · 2026-12-15 · absence check
- https://github.com/kohya-ss/musubi-tuner (clone `f8a1b03`) and /issues/1174, /pulls?q=ideogram, /branches · primary/secondary · 2026-12-15 · status
- https://huggingface.co/ostris/ideogram_4_training_adapter (and /tree/main) · primary · 2026-12-15 · file, size, no card
- https://huggingface.co/ostris/krea2_turbo_training_adapter · primary · 2026-12-15 · sibling-adapter mechanism
- https://huggingface.co/models?other=base_model:adapter:ideogram-ai/Ideogram-4.6-dev · secondary · 2026-12-15 · LoRA listing (fetch summary, columns unlabelled)
- https://huggingface.co/linoyts/ideogram-4.6-yarn-art-lora · primary · 2026-12-15 · style LoRA recipe
- https://huggingface.co/inlineresearch/lin-ideogram-4-6-lora · primary · 2026-12-15 · character LoRA recipe/outcome
- https://huggingface.co/siraxe/3dhardware_ideogram_4.6 · primary · 2026-12-15 · edit-style LoRA, no metadata
- https://huggingface.co/akhaliq/Ideogram-4.6-dev-TurboTime · primary · 2026-12-15 · few-step LoRA claims
- https://note.com/sepiablue/n/n7190a98cb7b7?hl=en · secondary (blog) · 2026-12-15 · ai-toolkit 12 GB character recipe
- https://replicate.com/replicate/ideogram-v4.6-community-lora · community · 2026-12-15 · search result only, hosted; footnote: warns 4.0 adapters may not load on 4.6
