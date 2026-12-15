---
question: What is Ideogram 4.6 Dev technically, what is new relative to Ideogram 4, and how can it help create and customise (style LoRAs, editing, reference-based styling)?
run: 2026-12-15-ideogram-4-6
date: 2026-12-15
retrieved: 2026-12-15
intensity: standard
shape: kb
confidence: well-supported (what 4.6 is, that moving means retraining on a trainer other than musubi, the trainer landscape); uncertain (which recipe works for a style LoRA, what the training adapter does, whether reference images carry a style)
supersedes: []
volatile: true
audience: agents
---
# 01: Synthesis. Ideogram 4.6 Dev: how it works, what is new, and what it means for style LoRAs

Sources: 3 lanes. i1 covers architecture and techniques (official repo docs and code, HF cards, ComfyUI docs). i2 covers
the training ecosystem: shallow clones of ai-toolkit, SimpleTuner, DiffSynth-Studio, diffusers, OneTrainer and
musubi-tuner, plus HF LoRA cards. i3 covers customisation workflows and community tests.

Grades follow `kb/KB.md`:
- **E3**: checkable (code, card, repo, bug report).
- **E4**: a named source reports settings and a result.
- **E5**: talk.
- **G**: general, borrowed, or our own inference. G holds until a run measures it.

Caveats:
- **[partial]** marks a claim the verifier found only partly supported (§ Verification).
- i1 read the official docs and code through a page summariser, not as raw lines. i2 read trainer code from clones.
- Everything here is at most 6 days old. 4.6 Dev was released 2026-12-09.

## Answer

**Confidence: well-supported for "what 4.6 is" and for "a move means a retrain". Uncertain for "which recipe will work
for a style LoRA".**

1. **4.6 Dev differs from Ideogram 4 in several ways.** Nothing found says whether it was initialised from Ideogram 4.
   - It is a 9.3B single-stream DiT, 34 layers, the same shape class as Ideogram 4.
   - It has **one DiT and no unconditional branch**. It samples **CFG-free in 12 Euler steps**, preset `V4_6_TURBO_12`
     (mu 1.25, std 2.25, alpha 0.25). [E3, i1: `sampler_configs.py`, `docs/pipeline.md`]
   - It adds a **reference-image stream** for editing, a **magic-prompt rewriter LoRA** on the Qwen3-VL text encoder, and
     the **Snapback** pixel-restore post-process. [E3, i1, i3]
   - Ideogram publishes **bf16** weights. Ideogram 4 was FP8-only. [E3, i1]
   - The text encoder (Qwen3-VL-8B, 13 taps, **2048-token limit**) and the JSON caption family are unchanged. The
     **bbox order is still `[ymin,xmin,ymax,xmax]`** on a 0-1000 scale. [E3, i1, i2]
   - Latent normalisation changed, so **Ideogram 4 latent and text caches cannot be reused**. [E3, i2: SimpleTuner
     quickstart]
2. **Moving the style-LoRA work to 4.6 means a new LoRA on a new trainer.**
   - musubi-tuner has no 4.6 code, PR or branch. Only feature request #1174 exists. [E3 tree; E4 issue; partial on
     board state]
   - Four trainers ship 4.6 LoRA code dated 2026-12-09 to 12-11: ai-toolkit, SimpleTuner, DiffSynth-Studio, and
     diffusers DreamBooth, which is Ideogram's own route. [E3, i2]
   - An Ideogram 4 LoRA should be assumed not to transfer. Replicate's hosted runner says so. [E3, i3] No direct test
     exists.
   - Our JSON captions should carry over once they pass the 4.6 verifier (key order unchanged; `high_level_description`
     and `style_description` are now optional). [E3, i1]
3. **Outside evidence cannot yet tell which recipe works.**
   - Ideogram's official recipe: rank 256, LR 1e-5 constant, batch 48, 2500 steps, EMA 0.999, caption dropout 0.1,
     logit-normal 1.0/1.0, no autocast, no adapter. [E3, verified]
   - The community default: rank 16-32, LR 1e-4, batch 1, ostris's "training adapter" kept live during training to
     protect the distillation. [E3 code, partial on "default"; E4 cards]
   - No source publishes a measured style-LoRA outcome or an adapter ablation. [absence]
   - The first 4.6 run therefore has to be an experiment, not a port.
4. **On customisation, adopt 4.6 editing for local fixes. It does not replace a style LoRA.**
   - Single local edits preserve 82-99% of pixels (vs 36-81% for Qwen Image 2.1). [E4, helpfultiger, verified]
   - Snapback works against whole-image restyles. Ideogram's own LoRA example turns it off for that reason. [E3]
   - The one measured "redraw in a new style" test barely changed the style. [E4, lilting.ch, verified]
   - No source shows a reference image carrying a painterly style onto a new subject. [absence]

## Cross-lane computation

All values are computed from the lanes' figures. Each result is G until a run measures it.

- **The official recipe's timestep weighting is far more high-noise-heavy than our Ideogram 4 runs.**
  - Assumption: the diffusers trainer adds 0.5·ln(pixels/512²) to `--logit_mean` (i2's reading of the trainer,
    L2240-2360). At 1024² that shift is 0.693.
  - The recipe's mean is then 1.0 + 0.693 = 1.693, with std 1.0. Under σ = sigmoid(N):
    - P(σ > 0.5) = Φ(1.693) = **95.5%**;
    - P(σ < 0.2) = Φ((−1.386 − 1.693)/1) = **0.1%**.
  - Our musubi Ideogram 4 runs used `ideogram4_shift` (mean 0.693, std 1.5, per the KB):
    - P(σ > 0.5) = 67.8% (matches the KB's computed figure);
    - P(σ < 0.2) = Φ(−1.386) = **8.3%**.
  - The official recipe therefore spends roughly 80× fewer draws on the low-noise band, where fine texture forms (G:
    common lore, see the sibling run on timestep bias).
  - ai-toolkit's 4.6 options are `linear` or `sigmoid` (i2), a third distribution again.
- **The sampling preset is not the training distribution, and need not be.**
  - At 1024² the sampler's logit centre is 1.25 + 0.25·ln 4 = **1.60**, close to the trainer's 1.69.
  - Its spread is 2.25, against 1.0 for the trainer.
  - This is consistent with a step-spacing schedule, which must cover the whole range, versus a loss weighting. i2's
    "nothing explains the relation" still stands.
  - i1 corrected the fetcher's 0.693 shift, which used alpha 0.5, to 0.347 for the sampler. 0.5 is the trainer's alpha,
    not the sampler's.
  - All of this assumes both use the same sign convention. The KB already records that Ideogram's `pipeline.md` states
    its time convention backwards.
- **Adapter travel: the official recipe moves the LoRA much less.**
  - Under Adam, per-step movement scales with LR and not with batch size, so LR × steps bounds travel. This is the
    reach argument in `peak-then-fade.md` (G).
  - Official: 1e-5 × 2500 = **0.025**. Yarn-art: 1e-4 × 3000 = **0.30**. Our Ideogram 4 runs: ≤ 1e-4 × 1650 ≈
    **0.165** under cosine.
  - The official recipe buys capacity with rank 256 and stability with EMA, rather than with travel.
- **Data passes at the reported "best" points vary widely.**

  | Run | Calculation | Passes over the data |
  |---|---|---|
  | Official recipe, if run on 225 images | 48 × 2500 / 225 | 533 |
  | Yarn-art LoRA | 3000 / 18 | 167 |
  | Character LoRA, best at step 500 | 500 / 10 | 50 |
  | note.com character LoRA, settling at 700-800 | 750 / 30 | 25 |
  | Our Ideogram 4 best | 1650 / 225 | 7.3 |

  The official recipe is sized for a large dataset, which it does not name. The community peaks at LR 1e-4 sit 3-20×
  more passes than ours. On 4.6 there is also no CFG gain to amplify a small LoRA delta (next item), so an
  Ideogram-4-sized run may look weaker.
- **The CFG amplifier is gone.**
  - On Ideogram 4 the LoRA's change was multiplied by about 7 for 18 of 20 steps, through asymmetric CFG with a LoRA-free
    unconditional DiT (KB, inference).
  - 4.6 runs one pass at guidance 1, so a LoRA is read at gain 1.
  - Expect less all-or-nothing checkpoint-to-checkpoint flicker, and possibly a need for more training or a higher
    strength to see the same effect (G).
- **Text-cache size per token is unchanged.**
  - Each token is 53,248 channels × 2 bytes = 106,496 B in bf16. That gives the KB's ~100 MB at ~940 tokens.
  - SimpleTuner's "~104 MiB per 512-token caption" equals exactly 1024 bf16 tokens (109.05 MB = 104.0 MiB). Its cache
    is therefore either fp32 or padded.
  - The diffusers trainer zero-pads text to `max_sequence_length` (i2). A cache stored padded to 2048 would be ~218 MB
    per image, so **~49 GB for 225 images**, against ~34 MB per image for our ~320-token captions unpadded. Whether the
    cache stores the padding is unchecked.
- **Int8 file sizes agree.** The tutorial's 8.9 / 8.7 "GB" and comfyui-wiki's 9.6 / 9.4 are the same files in GiB vs
  GB (8.9 GiB = 9.56 GB, 8.7 GiB = 9.34 GB). The bf16 DiT at 9.3B × 2 B = 18.6 GB = 17.3 GiB matches SimpleTuner's
  "~18 GiB".
- **Inference cost should fall about 3× on a 96 GB card.**
  - Ideogram 4 took ~14.5 s per 1024² image (KB) for 40 DiT passes (20 steps × 2 DiTs), so ≤ 0.36 s per pass.
  - 4.6 runs 12 passes, so ~4.4 s if the per-pass cost is similar (G; bf16 vs FP8 matmul ignored).
  - Measured on other cards: 3.5 s int8 at 1 MP on a 4090 [E4, computingforgeeks].
  - Evaluation grids get correspondingly cheaper.
- **Reference token arithmetic.**
  - One token covers 32×32 px, so a 1024² reference costs 1024 tokens. A 1024² output costs 4096 tokens (16×
    downsampling, as on Ideogram 4).
  - The 20,480-token reference budget holds 20 references at 1024², or one 4096² (16,384) plus one 2048² (4096).
  - A 1024² edit with a 940-token caption runs ~6,060 tokens against ~5,040 for text-to-image: ~20% more sequence and
    ~45% more attention FLOPs (G).

## Converging principles

- **CFG-free, 12 steps is the normal path.** It appears in the official preset, ComfyUI docs, the ai-toolkit UI
  defaults (guidance 1.0, 12 steps), SimpleTuner's validation, and DiffSynth's `cfg_scale` 1.0 ("not trained with CFG";
  use 1.5-2.0 at most). [E3, i1, i2] CFG is an option only for a LoRA trained with caption dropout: `infer_lora.py`
  uses guidance 3 at 48 steps and says to try both. [E3, verified]
- **JSON captions remain the right input.**
  - The card says plain text works but JSON gives the best results. [E3]
  - The diffusers README says JSON is recommended and plain text works worse. [E3]
  - SimpleTuner can wrap plain captions into the JSON schema. [E3]
  - This is softer than Ideogram 4's "plain text will not work" (KB).
- **Snapback is a preservation tool.** Three independent sources plus Ideogram's LoRA example agree that it helps local
  edits and undoes whole-image restyles. [E3 Ideogram LoRA README; E4 helpfultiger, lilting.ch, buildfastwithai] With
  Snapback on and the magic prompt off, lilting.ch measured output **98.4% identical** to the source. [E4, verified]
- **The magic prompt is a convenience, not an evaluation tool.**
  - It is a sampled rewrite: same seed, different caption. [E3 Comfy tutorial]
  - It adds ~20 s and sometimes injects unrequested text. [E4, helpfultiger]
  - A hosted variant sends prompts and images off-box. [E3, i1]
  - It hurts long, detailed prompts. [E4]
  - Every lane that touched it recommends turning it off for A/B grids.
- **Small-data LoRAs peak early at LR 1e-4.** Two character reports and our Ideogram 4 runs agree: save every 100-250
  steps and pick a checkpoint rather than the last one. [E4 inlineresearch, note.com; E2 ours on 4]
- **Hosted and open differ.** The leaderboard score (first on the Rapidata multi-step edit board, 1818) belongs to the
  hosted Precise Edit mode, which the open release does not include. The README says the hosted API behaves differently.
  [E3 README; E4 blogs]

## Contradictions named

| # | Claims in conflict | What we believe, and on what evidence | What would settle it |
|---|---|---|---|
| C1 | i2: 4.6 is a "CFG-distilled" model. i1: no Ideogram page says "distilled". | Believe that it is **guidance-free in practice**. How guidance was removed is **unpublished**. "Distilled" comes from third-party sources (DiffSynth, the diffusers README, PR #15560) and the preset name `TURBO` [E3/E4]. For training, the practical point is the same either way: a guidance-free base can drift under fine-tuning. | An Ideogram technical report. Or test the base at guidance 3 with a null caption, using `infer_lora.py` without a LoRA. |
| C2 | i2: "non-commercial licence unchanged". i1, i3: commercial use allowed under US$1M annual revenue. | Believe **the carve-out**. The verifier confirmed it (row 7) [E3]. i2's line is wrong. The licence file itself was not opened. | Read `model_licenses/` in the repo. |
| C3 | i2: ai-toolkit and SimpleTuner load the training adapter by default. | **[partial]** The ai-toolkit code loads the adapter only when `assistant_lora_path` is set. i2 read the UI default from `ui.tsx` L2674-2716 [E3 lane read, not re-verified]. SimpleTuner's default-on behaviour (`disable_assistant_lora` to skip) was not verified. | Read both in source. |
| C4 | i3: no 4.6 style LoRA exists; TurboTime is "the only community 4.6 LoRA". i2: 15 adapters on HF, including a 4.6 yarn-art style LoRA with its full recipe. | Believe **i2**. It opened `linoyts/ideogram-4.6-yarn-art-lora` directly. i3's search found `ideogram4-yarn-art-*` repos labelled Ideogram 4, which are different repos. [E4] | Check that repo's `base_model` metadata. |
| C5 | i1: the 2048 text-token and 20,480 reference-token budgets are separate. i2: in the diffusers trainer, caption plus references must fit `MAX_SEQUENCE_LENGTH` (2048). | Both may hold. The model has separate budgets; the trainer may impose one combined cap. If i2 is right, a 1024² reference (1024 tokens) leaves ~1024 tokens for the caption when training an edit LoRA. | Read the trainer's sequence-length check. |
| C6 | i2: musubi #1174 "state Backlog". | **[partial]** It carries a Backlog label, but Projects reads "No projects". No board state exists. | n/a (wording) |
| C7 | i3: Ideogram 4 LoRAs do not transfer. i3/comfyui-wiki: the Ideogram 4 TurboTime LoRA was moved to 4.6 "without additional training". | Both hold. TurboTime shows that some tensor names line up (204 of 461 tensors verified in a premerge), not that a style LoRA works. Its own page says the 2-step claims were not reproduced. [E4] | Load an Ideogram 4 style LoRA in the 4.6 graph and compare with and without it. |
| C8 | Text editing: helpfultiger says all models spelled correctly and 4.6 followed layout most literally. computingforgeeks says long literals failed. lilting.ch says a text edit changed unrelated areas. | Both hold, split by prompt difficulty: short display text works, long literal strings and placement fray. [E4 × 3] | A local test on the target content. |
| C9 | ComfyUI #18357: int8 edits ignore the reference on a 16 GB Blackwell card. computingforgeeks could not reproduce it on a 4090. | Believe it is **setup-dependent**. bf16 works in both reports. [E4] | A one-image int8 vs bf16 edit A/B on our card. |
| C10 | Sides multiple of 16 (outputs) vs multiple of 32 (references). | **Not a conflict.** Outputs snap to 16 and references to 32 (the 32 px token). [E3] | n/a |
| C11 | Magic-prompt LoRA: 0.8 GB (Comfy) vs 2.9 GB (HF zoo). | Unexplained. The ratio (3.6×) is not a clean dtype factor. | Compare the safetensors headers. |
| C12 | First sigma: ~0.99945 (i1, fetcher read of `scheduler.py`) vs 0.99988 on Ideogram 4 (KB). | Unverified. The fetcher read is weak. | Read raw `scheduler.py`. |
| C13 | Safety: helpfultiger says 4.6 blocked 0 of 14 prompts, against Ideogram 4's 1 of 14. i1 says the code has Hive text, image and output filters. | Compatible. The Hive filters are external API calls, skipped with a warning when no key is set [E3]. The Ideogram 4 problem was a model-drawn placeholder card (KB), which one source does not see on 4.6 [E4]. | Count placeholder cards over a seed sweep. |
| C14 | i3: helpfultiger's "unchanged" threshold is unclear, and "window and wall 100% unchanged over six chained edits". | The verifier found the threshold stated: **within 8 brightness levels** [E4]. The six-edit figure is unconfirmed: the whole photo fell from 99% to 74%. | Done for the threshold. Re-read for the six-edit figure. |
| C15 | The ComfyUI magic-prompt seed is fixed at 42 in the template (helpfultiger) vs the same seed not reproducing (Comfy tutorial). | Unresolved. Both may hold if the rewrite and the image sampling use different seeds. [E3/E4] | Read the template JSON. |

## Negative results

- **No technical report** found, and no statement of how guidance was removed. [i1]
- **No measured style-LoRA outcome on 4.6.** The yarn-art card shows six samples, with no base-vs-LoRA grid and no step
  sweep. [E4, i2] There is **no adapter ablation** anywhere.
- **No VRAM or speed figure for 4.6 LoRA training at 1024+ on a large card.** The only training figure is ~11 s/step
  offloaded on a 12 GB card [E4, note.com].
- **No musubi 4.6 work**: no code (grep over `f8a1b03`), no PR, no branch, no maintainer reply on #1174. [E3/E4]
- **No test of an Ideogram 4 LoRA on 4.6.** [i3]
- **No reference-image style-transfer outcome** for any painterly style. One measured restyle request failed. An
  Ideogram creator post titled "style transfer" could not be opened. [i3]
- **No 4 vs 4.6 quality head-to-head.** lilting.ch, computingforgeeks and buildfastwithai each say they did not compare.
  [E4]
- **No denoise or strength control** in the official edit script [E4, lilting.ch]. Whether the ComfyUI edit template
  exposes one is unchecked.
- **No quantified quality loss for fp8, nf4 or int8.** Two reviewers saw int8 ≈ bf16 by eye [E4].
- **No local face-identity measurement for edits.** Only the mechanism is known [E3].
- **Reddit and Civitai were not opened.** The "54 edit types" Reddit test is known only third-hand [E4, i-scoop].

## Implications, ranked against the decision

The decision: whether and how to move the style-LoRA work (a 225-image painted-art style set) from Ideogram 4 to 4.6,
and which 4.6 capabilities to adopt.

1. **Treat the move as a fresh LoRA on ai-toolkit, with the diffusers official trainer as reference cross-check. Do not
   wait for musubi.**
   - Re-cache everything.
   - Reuse the JSON captions after running the 4.6 `caption_verifier.py` over them. Keep the trigger inside the JSON.
   - Evidence: E3 trainer code (i2), E3 cache incompatibility, E4 #1174.
   - Wrong if: an Ideogram 4 style LoRA loads in the 4.6 graph and visibly works (one test), or musubi ships 4.6 within
     days (re-check #1174).
2. **Make the first 4.6 experiment a training-adapter A/B on otherwise identical settings.**
   - Settings: rank 32, LR 1e-4 constant, batch 1, saves every 100-250 steps.
   - Optionally add a third arm after the official recipe: low LR, EMA 0.999, caption dropout 0.1.
   - Why: the community default and the official recipe disagree on the one choice nobody has measured. [E3 code; E4
     PR author's "poor results without it" claim, E5]
   - Wrong if: an outside ablation appears first, or the arms look the same (then drop the adapter for simplicity).
3. **Rewrite the evaluation protocol for 4.6.**
   - Sample CFG-free: 12 steps, Euler, mu 1.25, std 2.25, alpha 0.25, set by hand because the node defaults differ.
     [E3/E4]
   - Turn the magic prompt off, and Snapback off.
   - Sweep LoRA strength 0.7 / 1.0.
   - Add a CFG-3, 48-step arm only for LoRAs trained with caption dropout.
   - Expect different peak-then-fade behaviour, since the 7× CFG amplifier is gone (G).
   - Evaluation is ~3× cheaper per image (G).
   - Wrong if: dropout-trained LoRAs look clearly better under CFG 3. Then CFG becomes part of the protocol.
4. **Decide the timestep distribution deliberately.** At 1024² the official logit-normal puts ~95% of draws above σ 0.5
   and ~0.1% below σ 0.2. Our Ideogram 4 musubi setting put ~68% and ~8% there (computed). ai-toolkit's `linear` is
   different again. If brushwork forms at low noise, the official recipe may under-train it (G). Fold this into the
   sibling EMA/timestep-bias run's conclusions. Wrong if: a run on the official distribution captures texture as well
   as one with more low-noise weight.
5. **Adopt 4.6 editing for local fixes, not for restyling.**
   - Good uses: titles and lettering, small objects, expressions. Keep Snapback on for these.
   - Keep the existing img2img restyle path.
   - Test reference-image styling once, cheaply, but do not plan on it.
   - Evidence: E4 measurements (helpfultiger, lilting.ch), E3 Snapback mechanism, no style-transfer evidence.
   - Wrong if: a reference-style test with a few keeper images carries brushwork and palette onto a new subject.
6. **Run edits in bf16.** The int8 reference bug (#18357) is setup-dependent, and a 96 GB card can run bf16 anyway.
   [E4] Wrong if: an int8 vs bf16 A/B on our card shows identical edits.
7. **The licence is more permissive than Ideogram 4's.** It allows commercial use under US$1M annual revenue; hosting
   needs a separate agreement. [E3, verified] Whether a LoRA is a covered derivative is not stated (G). Read the
   licence file before any commercial use. Wrong if: the full licence text narrows the carve-out.

## Open questions

| Question | Where the answer comes from |
|---|---|
| Does the training adapter help or hurt a style LoRA? | Our A/B run (implication 2). |
| Was 4.6 initialised from Ideogram 4? Do DiT tensor names and shapes match? | A safetensors header diff of the two DiTs. |
| Does an Ideogram 4 style LoRA load and change 4.6 output? | One ComfyUI load test. |
| Is the base usable at guidance > 1 with a null caption? | `infer_lora.py` defaults run without a LoRA. |
| Does the diffusers trainer cap caption + references at 2048 tokens (C5)? | The trainer source. |
| Does the training cache store padded text (the ~49 GB case)? | The trainer source, or `du` after caching. |
| First sigma, clamps, final-norm on tap 35, latent constants; does the Ideogram 4 ComfyUI divergence recur? | Raw `scheduler.py` and `model_architecture`, ComfyUI's 4.6 model code. |
| Do LoRAs from ai-toolkit, diffusers and SimpleTuner load identically in ComfyUI's 4.6 nodes (key formats differ; SimpleTuner has `lora_format=comfyui`)? | A load test per trainer. |
| VRAM and speed for bf16 4.6 LoRA training at 1024 on 96 GB? | Our first run (measure it). |
| Is the ai-toolkit and SimpleTuner adapter default real (C3)? | `ui.tsx`, SimpleTuner `model.py`. |
| Does a t2i style LoRA keep working in the edit path? | A local test: LoRA on, edit graph. |
| Does the ComfyUI edit template expose a denoise control? | The template JSON. |
| How does the full licence treat LoRAs and outputs? | `model_licenses/` in the repo. |
| Community style results after the first week | HF adapter listing, Civitai base-model filter, r/StableDiffusion after 2026-12-09, #1174. |

## Verification

Verifier pass 1: gate **PASS**.

Counts are the sheet check's TALLY: 13 sampled, 9 supported, 2 partial, 0 contradicted, 0 not found, 2 unreachable
(demoted 2).
- The 2 demotions are `opened-elsewhere` sheet defects, not failed claims. The verifier's own verdict on both was
  SUPPORTED.
- By the sheet, these are most likely row 2, whose Source cell reads "same README", and row 4, opened at `/tree/main`
  rather than the cited page. This attribution is our reading of the sheet.

The two partials:
- **Row 6**, "ai-toolkit and SimpleTuner load the training adapter by default". The ai-toolkit code loads it only when
  `assistant_lora_path` is set. The default lives in the UI and was not checked. SimpleTuner was not checked. (C3)
- **Row 3**, "musubi #1174 Backlog board state". It carries a Backlog label, but "No projects". (C6)

| Axis | Mandatory | Score |
|---|---|---|
| Primary sources over news | yes | 2 |
| Hosted 4.6 vs open 4.6 Dev distinguished | yes | 2 |
| Version-dated | yes | 2 |
| Outcomes shown vs claims | yes | 2 |
| Claims grounded | yes | 2 |
| Gaps stated | yes | 2 |

Security check: clean. Scanner: 0 hold, 1 flag (i1:87, a benign mention of the gated repo's terms).

Verifier follow-ups applied here:
- C6 wording;
- C3 marked partial;
- helpfultiger's threshold (C14);
- first sigma flagged as a fetcher read (C12).
