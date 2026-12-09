---
question: What have people found when training LoRAs or finetunes on Ideogram 4 (settings, captioning, trigger binding, inference-pipeline divergences, trainer defaults), compared with our own runs?
run: 2026-12-08-ideogram4-lora-community-findings
date: 2026-12-08
retrieved: 2026-12-08
intensity: standard
shape: kb
confidence: well-supported
supersedes: []
volatile: true
audience: agents
---
# 01 — Synthesis: outside experience training Ideogram 4 LoRAs

## Answer

**Outside evidence cannot choose r08's training settings, but it does change how r08 should be
judged.** Six months after release, nobody has published a measured outcome for an Ideogram 4
style LoRA. There are settings without results (1.5e-5 to 2e-4, mostly 1e-4, rank 16-32 with alpha
equal to rank, 500-3000 steps), and nobody reports our failure modes: weak style, an unbound
trigger, an isolated good checkpoint, or style fading. The useful findings are about the pipeline.
The first sigma of 1.004 is **not** the reference's: the reference and stock ComfyUI both start at
0.99988. The 1.004 is musubi-tuner's own default, added to get past the model's drawn
"blocked" card. By default, musubi's trainer-side samples also run the negative pass through the
LoRA'd conditional DiT. Two of our three ComfyUI divergences (VAE latent de-normalisation; the
text-encoder final norm, when the full Qwen3-VL file is loaded) are confirmed in code, and nobody
has reported them. Confidence: **well-supported** for the code facts (E3); **uncertain** for
anything about which settings produce strong style, because no outside source measures it.

## Question recap

Brief: [00-brief.md](00-brief.md). It covers five sub-questions (settings, captioning, binding
failures, inference divergences, trainer defaults) for an art-style LoRA on a 225-image set, and
feeds the choice of r08 after r07 (terse captions, constant 4e-4, 3000 steps).

## Findings by sub-question

### 1. Small-dataset style settings

- **Published recipes with a config file** (w6, E3 for the settings, E4 for any outcome):
  - a film-look style LoRA: rank 32/32, **LR 1.5e-5**, 3000 steps, AdamW8bit, batch 1 x accumulation 2, EMA 0.99, caption dropout 0.05, multi-resolution buckets;
  - a starter trainer's demo: rank 16/alpha 8, 2e-4, 500 steps, constant, 1024, batch 1 x 4, attention only on blocks 0-9;
  - SimpleTuner's example: 1e-4 **Lion**, constant with 100 warmup steps, 1000 steps, rank 32;
  - an inpaint/edit LoRA (not style): rank 64/64, 5e-5, 7000 steps.
- **README-only recipes** (w3, w4, E4/E5): one style LoRA at rank 32/32, 1e-4, 2500 steps, AdamW8bit, 66 images. Two ai-toolkit guides: 1e-4, AdamW8bit, rank 16-32, 1500-3000 steps, 30-100 images, no measured result.
- **Trainer defaults** (w1, w6, E3): diffusers 1e-4 constant, with a script-default warmup of 500 that its README overrides to 0, and rank 4/4 (README example rank 16). OneTrainer preset 5e-5 at 512 px. Hosted SimpleTuner: 1e-4 with rank 32 / **alpha 4**. ai-toolkit and musubi set no Ideogram-specific LR; their generic defaults are 1e-6 and 2e-6.
- **Relation to E2:** nothing public is above 2e-4, so r07's 4e-4 has no outside support or contradiction (new). Rank 32, AdamW8bit, constant LR and 1024 px agree with ours. No source uses cosine decay, which agrees weakly with our "cosine settles into plain output", by absence only. Our alpha equals rank (rank 32 / alpha 32, per the r01 note), so the alpha/rank scaling that w1 and w6 flagged does not explain our weak style.

### 2. Captioning and trigger

- Every published LoRA that states a format uses JSON captions. Triggers sit **inside the JSON
  style fields** (`art_style` or the aesthetics slot), never as a bare prefix. Some style LoRAs ship
  with no trigger (w3, E4/E5). This agrees with our placement.
- The two guides conflict on where the trigger goes. One injects it through the trainer config
  and keeps captions free of it, with style vocabulary identical across files; the other puts it
  in every caption. Neither gives evidence (w4, E5).
- **No outside source tests terse against full captions.** Our "terse binds, full leaks" (E2)
  has no outside counterpart, for or against.
- The film-look and inpaint configs use caption dropout 0.05 (E3). musubi's Ideogram 4 trainer
  has no caption dropout (w1, E3).

### 3. Binding failures, isolated spikes, fading

- **None reported** in six trainer trackers, about 25 Hugging Face LoRA repos, a 35-LoRA mirror,
  one Civitai query, two guides, Hacker News and the base model's discussions (w1, w3, w4). Reddit
  could not be reached (thread T1).
- The only "overtraining" thread was an inference misconfiguration on a distillation LoRA (w3,
  E5). The guides' "pick an earlier checkpoint (1000-1750 of 2500)" advice targets over-strong
  style, the opposite of our symptom (w4, E4/E5).
- **No trainer trains the unconditional DiT or the text encoder by default**. Confirmed in musubi
  and ai-toolkit (verified); the lanes read it for diffusers, SimpleTuner and OneTrainer.
  ai-toolkit can load an "unconditional LoRA" used only on the negative pass, but no public code
  trains one for style (w1, w3, E3). Training the unconditional branch is therefore untested in
  public, not a known fix.

### 4. Inference divergences

| Item | Reference | Stock ComfyUI | musubi sampling | vs our E2 | Grade |
|---|---|---|---|---|---|
| (a) last text-encoder tap | raw layer output, no final norm | raw with the text-only Qwen3-8B file; **normed** with the full Qwen3-VL-8B file (`Qwen3VL_8BConfig` inherits `final_norm=True`) | raw | agrees, path-dependent | E3 |
| (b) first sigma | **0.99988** (t = 1.234e-4 from the schedule clamp); no 1.004 anywhere on the sampling path | 0.99988 | **1.004** default (`--initial_sigma`, step 0 at t = -0.004, unit noise) | **contradicts** "reference = 1.004" | E3 |
| (c) latent de-normalisation | `z*LATENT_SCALE + LATENT_SHIFT` | Flux2 identity format, VAE BN running stats | reference constants | agrees | E3 |
| LoRA on FP8 | n/a | merge with stochastic rounding, or a runtime patch under memory pressure; no user switch found | runtime hooks, merge refused | agrees; one README measures the bake-vs-hook gap at 4.0% (fp8) vs 0.2% (fp32) | E3 / E4 |
| Negative pass | separate unconditional DiT | separate DiT when wired (DualModelGuider) | **the LoRA'd conditional DiT on zero text** unless `--unconditional_dit` and `--use_unconditional_dit_for_lora_sampling` | new | E3 |
| Guidance | 7.0, then 3.0 on the last 2 of 20 steps | one constant cfg per guider; the stock `CFGOverride` node can drop it over a sigma range | from the preset | new | E3 (derived, not run) |
| Last sigma | 5.5e-4 | 0 | — | new, small | E3 |
| "Blocked" card | the code only calls external moderation, which rejects; it draws no card | the model draws it | — | new | E4 |

- **Why 1.004 exists** (w5, E3 for the record): the PR author who added it said it was there to
  get past the safety filter ("avoid safety filter"), and that the first step then "deviates from
  the original reasoning path". Nothing measures its effect on block rate or quality.
- **A ComfyUI patch that sets `sigmas[0] = 1.004` matches neither implementation.** ComfyUI also
  scales the starting noise by the first sigma, while musubi keeps unit noise (w5, E3-derived).
- **The blocked card** (reference issue #14, E4): seed-dependent, 163 of 228 renders blocked in one
  sweep, about 40% still blocked with JSON prompts. One commenter names `style_description` as a
  trigger (E5). The only mitigation found is aborting early and re-seeding.
- Nobody else has reported divergences (a), (b) or (c), and nobody has fixed them.

### 5. Trainers

- musubi-tuner, ai-toolkit, SimpleTuner, diffusers and OneTrainer all support Ideogram 4. kohya
  sd-scripts does not (w1, E3).
- musubi's default timestep sampling, `ideogram4_shift`, is logit-normal with std 1.5 and mean
  0.5·ln(pixels/512²), about 0.69 at 1024 px (E3, verified). diffusers and SimpleTuner use the same
  family. The starter trainer uses std 1.0. ai-toolkit uses linear or sigmoid with shift 1.0.
- musubi tracker items that matter for us (w2, E4, titles and summaries only):
  - **#1139**, merged 2026-09-27, fixed an uninitialised Ideogram 4 rotary embedding and recommends re-caching.
  - **#1171**, open, says sample generation during training ran the LoRA network outside eval mode, so dropout reached samples.
- SimpleTuner's maintainer says a validation pass that routes the negative through the conditional DiT is "structurally different" from true asymmetric CFG (PR #3076, E3). SimpleTuner's docs put normal step loss at 0.3-1.3 and advise judging by validation. This agrees with our flat, uninformative loss.

## Cross-lane work

- **Exposure index (derived, G-level heuristic).** LR x passes per image, with alpha = rank in
  every row:

  | Run | LR | Passes per image | LR x passes |
  |---|---|---|---|
  | film-look config | 1.5e-5 | 6000/87 ≈ 69 | ≈ 1.0e-3 |
  | README style recipe | 1e-4 | 2500/66 ≈ 38 | ≈ 3.8e-3 |
  | our r01 at step 4000 | 1e-4 | ≈ 17.8 | ≈ 1.8e-3 |
  | our 2e-4 spike at step 1000 | 2e-4 | ≈ 4.4 | ≈ 0.9e-3 |
  | r07 at step 3000 | 4e-4 | ≈ 13.3 | ≈ 5.3e-3 |

  On this crude index our runs were not under-dosed compared with published recipes. r07 is the
  highest dose in the table. If r07 is still weak, a further LR or step increase is the least
  supported lever. Evaluation, data and caption causes become likelier. This is wrong if the
  published LoRAs are themselves weak, since none reports a measured outcome.
- **Two sampling deviations stack in trainer samples.** musubi's trainer-side samples use the 1.004
  first step and a LoRA'd negative pass (w2, w5). Any trainer-sample impression, including
  spikes, is from a sampler that differs from the reference in two ways. Spikes should be judged
  on reference-schedule ComfyUI renders.
- **The safety card interacts with the trigger placement and the sigma choice.** Our trigger phrase
  lives in the style fields. One commenter names `style_description` as a card trigger (E5). The
  1.004 start exists to dodge the card (w5). Reverting to 0.99988 may raise the card rate.
  Counting cards per checkpoint at both starts, on fixed seeds, would show whether style ratings
  are confounded.

## Contradictions

- **Our E2 attribution "reference first sigma = 1.004" vs w2 and w5 (E3):** believe w5. It lists
  the whole reference tree (46 entries, one branch) and the files on the sampling path, and finds
  the musubi commit and PR that introduced 1.004, with its stated reason. The verifier marked the
  sigma claim PARTIAL because it opened only the scheduler file. A byte-level grep of a local clone
  would settle it.
- **w3 vs w6 on two recipes:** w3's README reading gave 2500 steps / 65 images and a 512 px demo.
  w6's config files say 3000 steps / 87 images and 1024 px. The config files win (E3 over E4).
- **The two guides on trigger placement** (config injection vs in every caption): unresolved, and
  both are E5.

## Negative results

- No public outcome measurement for any Ideogram 4 style LoRA.
- No public LR above 2e-4.
- No report of weak style, trigger non-binding, isolated spikes or fading.
- No public training of the unconditional DiT or the text encoder.
- No report or fix of ComfyUI divergences (a), (b) or (c).
- No terse-vs-full caption comparison.
- Reddit and safetensors metadata were not reachable with this run's tools.

## Implications for r08, ranked

1. **Fix the evaluation sampler before reading r07.** Set ComfyUI's first sigma back to stock
   0.99988 (E3). Keep the text-encoder norm patch only when the full Qwen3-VL file is loaded (E3).
   Keep the VAE shift/scale patch (E3). Keep the DiT-split guidance and the separate unconditional
   DiT. *Wrong if* a non-public Ideogram build starts at 1.004; no evidence of one exists.
2. **Check the musubi checkout for the rotary-embedding fix** (#1139, 2026-09-27; re-cache if it
   is older). A broken positional embedding would undermine every run (E4, title and summary
   only; read the PR first). *Wrong if* the checkout already includes it.
3. **Make trainer samples comparable, or stop using them.** Pass `--unconditional_dit`,
   `--use_unconditional_dit_for_lora_sampling` and `--initial_sigma 0.99988` (E3). Otherwise,
   judge only on ComfyUI renders.
4. **If r07 is weak, do not raise the dose again.** By the exposure index above (G), r07 already
   exceeds every published recipe. Change one non-dose variable instead. Candidates are caption
   dropout 0.05 (E3 configs; needs musubi support or empty-caption duplicates), a 100-step warmup
   (E3, SimpleTuner), or a Lion arm (E3 config, G on its effective scale). *Wrong if* r07 shows
   stronger style than r02 at matched exposure.
5. **If r07 overcooks**, use the guides' earlier-checkpoint advice (E4/E5) and dense checkpoints.
6. **Log blocked cards per checkpoint and seed,** and run one A/B of 0.99988 against 1.004 at fixed
   seeds, before a "strong checkpoint" call (E4/E5).
7. **Training the unconditional DiT or the text encoder is an open research arm,** with no outside
   evidence either way. Rank it below items 1-4.

## Open questions

- Byte-level confirmation that the reference has no 1.004: grep a local clone.
- Whether Ideogram's checkpoint BN running stats equal LATENT_SHIFT/SCALE: compare locally (T4).
- Whether `CFGOverride` reaches the dual-model guider: one seed with logged cfg (T6).
- Outcome reports on Reddit (T1); safetensors and tensorboard metadata of published LoRAs (T2, T7).

## Verification

From [verification.md](verification.md), with the counts from the sheet check's TALLY.

| Sampled | Supported | Partial | Contradicted | Not found | Unreachable |
|---|---|---|---|---|---|
| 15 | 11 | 2 | 0 | 0 | 2 |

- The sheet check demoted 2 rows to unreachable (`opened-elsewhere`). The verifier opened the
  `?per_page=100` comments URL and a raw README path instead of the cited URLs. Both cells also
  read SUPPORTED in the sheet.
- PARTIAL rows:
  - the reference first-sigma claim (only the scheduler file was opened);
  - "no trainer trains the unconditional DiT" (musubi and ai-toolkit opened).
- Gate: **CONCERNS** on mandatory axis S6, publishable (0). Lanes wrote a franchise name, a
  listing name, a person-named dataset URL and account handles into prose. The orchestrator
  replaced them with neutral descriptions before this synthesis (see the brief's ledger). The
  verifier has not re-scored S6 since the fix.
- Axes 1 (coverage: Reddit and metadata unreachable), 9 (implicit requirements: the same privacy
  point) and S1 (version pinning: diffusers, OneTrainer and the w3/w6 configs not pinned to a
  commit) scored 1.
- All other mandatory axes scored 2. Security was clean; the one scanner flag was adjudicated a
  benign mention.
