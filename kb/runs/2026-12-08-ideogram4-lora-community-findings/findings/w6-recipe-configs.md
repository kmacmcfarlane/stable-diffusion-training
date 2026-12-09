---
lane: w6-recipe-configs
run: 2026-12-08-ideogram4-lora-community-findings
date: 2026-12-08
sources: 19
confidence: well-supported
---
# Ideogram 4 LoRA recipes lifted from README prose to config files

Grades: E3 = config file or script source read; E4 = README or card text; E5 = community; G = general inference. All retrieved 2026-12-08. WebFetch passes pages through a small summarising model, so numbers below are as that model reported them from the raw file (no commit pinned, `main` branch).

## TL;DR
- **Four real config files exist; none is a pure style recipe at LR above 1e-4.** Film-look style LoRA yaml (ai-toolkit): rank 32/32, LR 1.5e-5, 3000 steps, adamw8bit, EMA on, 87 images (E3). starter-trainer penguin yaml: rank 16/alpha 8, LR 2e-4, 500 steps, constant, no EMA (E3). the inpaint author inpaint job: rank 64/64, LR 5e-5, 7000 steps (E3, edit LoRA not style). SimpleTuner example: LR 1e-4, optimi-lion, 1000 steps (E3). Relative to E2: the style yaml **contradicts** round 1's idea that published style recipes sit at 1e-4; the lowest-LR recipe is also the only one with a stated finished product, so LR is not the lever the community uses for strength.
- **Round-1 gap on trainer defaults is filled.** ai-toolkit has no Ideogram 4 example yaml in config/examples (listing of 24 files, none Ideogram; E3). Its core defaults are lr 1e-6, adamw, constant scheduler, timestep_type sigmoid, EMA off, steps 1000 (E3, `toolkit/config_modules.py`), and the Ideogram 4 model file sets `shift: 1.0`, no dynamic shifting (E3). SimpleTuner's example config states the numbers (above). diffusers script defaults: LR 1e-4, AdamW, constant, **500 warmup steps** (script default; the README example passes 0), rank 4/alpha 4, logit-normal std 1.5 (E3).
- **Alpha/rank ratio**: every ai-toolkit-family config uses alpha = rank (32/32, 64/64); the starter-trainer demo uses alpha = rank/2 (16/8); SimpleTuner via Replicate defaults to rank 32 / alpha 4 (alpha/rank = 0.125) unless a rank is given (E4, Replicate schema). If our r07 uses a lower alpha/rank than 1, that is a difference that weakens the effective per-step update. Our alpha is not in the brief; check it. G.
- **EMA differs.** The film-look yaml enables EMA (0.99); the starter-trainer, diffusers, the inpaint author and SimpleTuner configs have none (E3). Our r07 has not been stated as using EMA. Agrees with E2 only in the sense that nothing here relies on EMA for strength.
- **Timestep sampling differs across trainers and is the largest unexplained setting.** diffusers and SimpleTuner: logit-normal mean 0, std 1.5 with a resolution-aware shift (E3/E3). starter-trainer: mean 0, std 1.0 (E3). ai-toolkit: `timestep_type` linear in the inpaint author's job (E3), unspecified in the film-look yaml (so the core default `sigmoid` applies unless the UI overrides, G), shift 1.0. Ours (r07) is not in the brief. w5 owns the sigma origin; only the config values are recorded here.
- **No config exists for the effective strong-style case.** No file pairs a recipe with measured outcome, so nothing here confirms that 4e-4 constant is or is not the right direction (absence). Evidence level for "higher LR gives stronger style" stays E2 only.
- **Not reachable:** the yarn-art repo's tensorboard events file (37 MB binary, not parseable with WebFetch; E3 would need local `tensorboard` or a Range read), and safetensors headers.

## Findings

### Deliverable 1: configs and logs found

| # | Repo and file | Date/commit | LR | Steps | Rank/alpha | Optimiser | Scheduler/warmup | Timestep | Res | Batch x accum | EMA | Captions/dropout | Trigger | DiT trained | Grade |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | HF Ideogram-4.0-LoRAs `train_ektachrome_style_v1.yaml` (a film-look style LoRA; same file listed in the single-LoRA repo) | main, not pinned | 1.5e-5 | 3000 | 32/32 | adamw8bit | not set (core default constant, G) | not set (core default sigmoid, G); noise_scheduler flowmatch | [512,768,1024] buckets | 1 x 2 | on, 0.99 | `.txt`, dropout 0.05; JSON-or-plain not stated in the file | none set (`content_or_style: style`); card says trigger in `art_style` (round 1) | `train_unet: true`, model `ideogram-4-fp8` (conditional only, G: arch trains the Ideogram4Transformer2DModel), quantize true | E3 |
| B | HF Ideogram4-Inpaint-LoRA `ai-toolkit_example_job_config.json` | main, not pinned | 5e-5 | 7000 (card: best V3 checkpoint 6400) | 64/64, `lokr_full_rank: true` listed | adamw8bit, weight_decay 1e-4 | none set | `timestep_type: linear`, flowmatch, shift not set | [512,1024,1328] | 1 x 1 | off (decay 0.99 listed) | bbox JSON edit pairs (round 1), dropout 0.05 | null | `ideogram-ai/ideogram-4-fp8`, qfloat8, bf16, reference-image mode (`use_reference_images`) | E3 (edit LoRA, not style) |
| C | GitHub ideogram-lora `examples/configs/penguin.yaml` + `ideogram_lora/train_lora.py` | main, not pinned | 2e-4 (script default 1e-4) | 500 (script default 500) | 16/8 (script default 16/16); attention q,k,v,o only, blocks 0-9 of 34 | torch AdamW, no decay set | constant, no warmup | `t_sample_mean 0.0`, `t_sample_std 1.0`; form defined in `flow_utils` (not read) | 1024 | 1 x 4 | none | per-image txt, no dropout, no CFG dropout | none in code | conditional only (`pipe.unconditional_transformer = None`); base `ideogram-4-nf4`; grad clip 1.0 | E3 |
| D | GitHub bghira/SimpleTuner `simpletuner/examples/ideogram/fp8/default/peft-lora/config.json` | main, not pinned | 1e-4 | 1000 | rank 32, alpha not set | optimi-lion | constant_with_warmup, warmup 100 | `ideogram_schedule_mu 0.0`, `ideogram_schedule_std 1.5` | 1024 pixel_area | 1 | off | instanceprompt JSON; dropout 0.0 | `<token>` inside JSON instance prompt (quickstart) | not named in guide; frozen uncond transformer is optional and validation-only | E3 (config), E4 (quickstart) |
| E | GitHub huggingface/diffusers `examples/dreambooth/train_dreambooth_lora_ideogram4.py` (argparse defaults) | main, not pinned | 1e-4 | none (epochs 1) | 4/4; targets to_q,k,v,out,w1,w2,w3 | AdamW (or Prodigy), wd 1e-4, betas .9/.999, clip 1.0 | constant, **warmup 500** | logit-normal, mean 0.0 with resolution-aware mu, std 1.5 | 512 default | 4 x 1 | none | no caption dropout; empty caption falls back to instance prompt | instance prompt | transformer (conditional) only | E3 |
| F | HF ideogram4-yarn-art-fp8 `logs/dreambooth-ideogram4-lora/events.out.tfevents...` | file listed (37.1 MB) | unread | unread | unread | - | - | - | - | - | - | - | `yarn art style` | - | not read (binary) |

Other reads:
- ai-toolkit Ideogram 4 model file (`extensions_built_in/diffusion_models/ideogram4/ideogram4.py`, E3): scheduler CustomFlowMatchEulerDiscrete, num_train_timesteps 1000, `shift 1.0`, `use_dynamic_shifting False`; LoRA target `Ideogram4Transformer2DModel`; target = noise minus latents; max_text_length 3072 default; no loss weighting; the file's own comment says the unconditional model is "never trained". Timestep distribution is left to the base trainer.
- ai-toolkit core defaults (`toolkit/config_modules.py`, E3): lr 1e-6, optimizer adamw, lr_scheduler constant, steps 1000, timestep_type sigmoid, content_or_style balanced, EMA off (decay 0.999 if enabled), network linear/rank 4, alpha 1.0, dataset caption_dropout 0.0.
- ai-toolkit UI: `options.tsx` has only shared defaults (qfloat8); Ideogram 4 arch defaults live in another UI file I did not find (not in `ui/src/app/jobs/new`: SimpleJob.tsx, jobConfig.ts, options.tsx, page.tsx, utils.ts). Per-arch default LR/steps for the UI is **not determined**.
- SimpleTuner quickstart `documentation/quickstart/IDEOGRAM4.md` (E4): recommends rank 16-32 ("best default"), 8-16 on small cards; LR, optimiser, steps, EMA "not documented" in the guide; peak VRAM 15.6 GiB at batch 1 on H100 (FP8, rank 32); step loss bounces 0.3-1.3.
- SimpleTuner on Replicate (`replicate.com/simpletuner/ideogram-4/api`, E4 for a hosted trainer): learning_rate default 1e-4, rank empty -> rank 32/alpha 4, explicit rank -> alpha equal, pixel_area 1024, batch 1, trigger word `TOK`, 25 epochs default, lora_dropout 0.
- DiffSynth-Studio doc (E4): lists flags but no values (LR, rank, epochs), BF16 repackage only. Nothing usable.
- Repos with no config file: the panorama author panorama (only safetensors + PNGs), author D (3 safetensors + samples), author A single repo (safetensors + yaml A), author A `block_mission_2004/` (safetensors + 6 JPGs; **no yaml**, so that round-1 recipe stays E4).

### Deliverable 2: round-1 numbers confirmed, changed, or filled
- **Changed**: round 1 said the second author A recipe was "rank 32/32, 1.5e-5, 2500 steps, 65 images". The one yaml I found (A) says 1.5e-5, **3000** steps, **87** images (`training_images_all_87`), gradient accumulation 2, EMA on. Possibly a different LoRA from the repo's other recipe, or the card was inexact; I cannot tell which (E3 vs E4; trust the yaml).
- **Confirmed** (E4 -> E3): diffusers example LR 1e-4, rank 16, constant (the README passes warmup 0; the script default is 500, so a user who does not pass the flag gets warmup 500: **new**). starter-trainer demo 2e-4, rank 16/alpha 8, 500 steps, 1024 px (round 1 said 512 px; the yaml says 1024, so **changed**; round 1 may have read a separate demo command).
- **Filled in**: SimpleTuner LR 1e-4, lion, 1000 steps, warmup 100, no EMA. ai-toolkit: no Ideogram 4 example yaml (so "trainer default LR for Ideogram 4" is the core default 1e-6 and users always override); the inpaint author's job gives 5e-5 and linear timesteps as one real ai-toolkit Ideogram 4 job.
- **Not confirmable**: block-mission 1e-4 / 66 images (no yaml in repo; E4 stands).

### Deliverable 3: settings that differ from ours and could change strength per step
Our r07 (as stated in the brief): constant 4e-4, 3000 steps, rank 32, AdamW8bit, 1024, 225 images, terse JSON captions. Not stated: alpha, EMA, warmup, timestep distribution, batch.
1. **Optimiser LR scale**: SimpleTuner's 1e-4 is with lion, which normally takes a several-fold smaller LR than AdamW (G). Its effective step is comparable to an AdamW LR several times higher, near 3e-4 to 1e-3 (G, rule of thumb, unverified here). Gives weak support that the published "1e-4" band is not uniform across optimisers; our 4e-4 AdamW8bit would not be out of line with that scale. Relation to E2: **new**, ambiguous.
2. **Alpha/rank**: ai-toolkit configs use alpha = rank (scale 1.0); Replicate SimpleTuner default 32/4 (scale 0.125); starter-trainer 16/8 (scale 0.5). If our alpha is below rank, the LoRA output is scaled down and a higher LR compensates only partly (G). Check ours.
3. **Warmup**: published configs have none (A, B, C) or 100 (D) or 500 (E default). Constant LR with no warmup at 4e-4 AdamW8bit could be unstable early; no config tests it. New.
4. **EMA**: only A uses EMA (0.99). EMA on 3000 steps with accumulation 2 smooths weights toward a more averaged, often weaker-looking state; it would not strengthen style (G). So absence of EMA in ours is not a cause of weakness. Agrees with E2 (we saw weak style without noting EMA).
5. **Timestep distribution**: logit-normal std 1.5 with resolution-aware mu (diffusers, SimpleTuner) vs std 1.0 (starter-trainer) vs ai-toolkit shift 1.0 and linear/sigmoid. Differing sigma mass changes which noise levels get gradient; style is mostly learned at mid-to-high noise (G). Ours unknown; w5 covers sigma origin.
6. **Steps per image and dataset size**: A: 3000 steps x batch 2 = 6000 samples over 87 images (about 69 samples/img); B: 7000 over 1000 pairs (7); r07: 3000 over 225 (13, batch not stated). A's per-image exposure is 5x ours at an LR 27x lower, which suggests exposure matters more than LR for the film look (G, no outcome measurement).
7. **Resolution buckets**: A and B use multi-resolution buckets (512-1328), ours is fixed 1024; no evidence this matters for style strength.
8. **Caption dropout 0.05**: A and B use it; D and C use none; ours unknown. Dropout teaches the conditional model an empty-prompt state; not obviously relevant.

## Implications
1. **For r08, consider a change in step/sample budget or accumulation before LR.** The only style config with a shipped result (A) trains at 1.5e-5 for 69 samples/img, i.e. long and gentle, not hot and short. Needs: A's outcome quality, which is E4 (card samples), not measured. Wrong if: A's style is itself weak.
2. **Check alpha/rank and warmup in r07** before attributing weakness to LR. Cheap and config-only. Wrong if r07 already has alpha = rank and warmup.
3. **Do not treat "1e-4 recipe band" as confirmed.** Of four configs, LRs are 1.5e-5, 5e-5, 1e-4 (lion), 2e-4 (demo); with optimiser differences, 4e-4 AdamW8bit is above all published configs, and still has no outside support or refutation.
4. **If timestep sampling is a variable, log it.** Different trainers use std 1.0, 1.5 or sigmoid; test one setting at a time, using w5's findings.
5. Leave EMA off (agrees with 4 of 5 configs; EMA unlikely to add strength).

## Could not verify
- Yarn-art tensorboard events (37 MB): not parseable via WebFetch; would show args/loss if opened with tensorboard or `tfevents` reader locally. Per policy, not downloaded with curl.
- ai-toolkit UI per-arch defaults for Ideogram 4 (file not located; the tree listing was cut off at 100k chars per call, I read three windows but did not find a model-arch file).
- Whether yaml A's `timestep_type` default really resolves to sigmoid for the Ideogram 4 arch (file omits it; core default is sigmoid; arch may override).
- SimpleTuner `lora_alpha` default for Ideogram (config omits it; Replicate says 4 for rank 32 only when rank is left empty).
- starter-trainer `flow_utils.sample_timesteps` form (not fetched).
- Whether commit hashes pinned any of these (all fetched from `main`).
- DiffSynth example scripts (values not shown on the docs page).

## Open questions
- Read the yarn-art events locally with tensorboard (needs the sandbox to download the file; this lane may not use curl). Fastest path to an E3 diffusers-trainer loss curve.
- Fetch `flow_utils.py` in starter-trainer and ai-toolkit's base trainer timestep_type 'sigmoid'/'linear' code (w5 territory).
- Measure our r07 with alpha=rank and 100-step warmup as one controlled change.

## Sources
- https://huggingface.co/api/models/BitPoet/Ideogram4-Inpaint-LoRA/tree/main · primary · 2026-12-08 · file listing
- https://huggingface.co/BitPoet/Ideogram4-Inpaint-LoRA/raw/main/ai-toolkit_example_job_config.json · primary · 2026-12-08 · row B
- https://huggingface.co/api/models/linoyts/ideogram4-yarn-art-fp8/tree/main/logs/dreambooth-ideogram4-lora · primary · 2026-12-08 · row F listing
- https://huggingface.co/linoyts/ideogram4-yarn-art-fp8/raw/main/README.md · primary · 2026-12-08 · card has no flags
- https://huggingface.co/api/models/jmanhype/Ideogram-4.0-LoRAs/tree/main (+ /block_mission_2004) · primary · 2026-12-08 · listings
- https://huggingface.co/jmanhype/Ideogram-4.0-LoRAs/raw/main/train_ektachrome_style_v1.yaml · primary · 2026-12-08 · row A
- https://huggingface.co/api/models/jmanhype/Ektachrome-LoRA-v1-Ideogram-v4/tree/main · primary · 2026-12-08 · listing
- https://huggingface.co/api/models/kayte0342/ideogram4_panorama_lora/tree/main · primary · 2026-12-08 · listing, no config
- https://huggingface.co/api/models/DeverStyle/Ideogram-4.0-Loras/tree/main · primary · 2026-12-08 · listing, no config
- https://api.github.com/repos/ostris/ai-toolkit/git/trees/main?recursive=1 · primary · 2026-12-08 · ideogram paths
- https://api.github.com/repos/ostris/ai-toolkit/contents/config/examples · primary · 2026-12-08 · no Ideogram example
- https://raw.githubusercontent.com/ostris/ai-toolkit/main/extensions_built_in/diffusion_models/ideogram4/ideogram4.py · primary · 2026-12-08 · arch defaults
- https://raw.githubusercontent.com/ostris/ai-toolkit/main/toolkit/config_modules.py · primary · 2026-12-08 · core defaults
- https://raw.githubusercontent.com/ostris/ai-toolkit/main/ui/src/app/jobs/new/options.tsx · primary · 2026-12-08 · shared UI defaults
- https://raw.githubusercontent.com/bghira/SimpleTuner/main/documentation/quickstart/IDEOGRAM4.md · primary · 2026-12-08 · quickstart
- https://raw.githubusercontent.com/bghira/SimpleTuner/main/simpletuner/examples/ideogram/fp8/default/peft-lora/config.json · primary · 2026-12-08 · row D
- https://replicate.com/simpletuner/ideogram-4/api · secondary (hosted trainer schema) · 2026-12-08 · defaults
- https://raw.githubusercontent.com/huggingface/diffusers/main/examples/dreambooth/train_dreambooth_lora_ideogram4.py · primary · 2026-12-08 · row E
- https://raw.githubusercontent.com/3xela/ideogram-lora/main/examples/configs/penguin.yaml and `.../ideogram_lora/train_lora.py` · primary · 2026-12-08 · row C
- https://diffsynth-studio-doc.readthedocs.io/en/latest/Model_Details/Ideogram-4.html · primary docs · 2026-12-08 · flags only
