---
lane: w6-practitioner-reports
run: 2026-12-12-style-lora-peak-then-fade
date: 2026-12-12
sources: 11
confidence: uncertain
---
# w6 — Practitioner reports of peak-then-fade, seed variance, and remedies

## TL;DR
- No practitioner report found of an isolated, single-checkpoint style spike with plain neighbours on either side (our r02 pattern). Evidence of absence is weak: Reddit, Civitai article pages and Medium returned 403 or were not reached, so most community material was seen only through search snippets. Verdict: **new** relative to our E2 (confidence: uncertain).
- Closest matches to "style weakens or changes with more steps" are mild and monotone, not spiky. (a) Flux.2 klein style LoRA: 1500 of 3000 steps was best, and more steps added "excessive realism" (vendor doc, E4, single run, agrees in kind: later is not better). (b) An LLM style LoRA at rank 512: going from 3 to 10 epochs softened the style and the incoherence (E4, single run, qualitative). Both are slow drift, not a spike.
- Practitioner consensus is "save often, sweep, pick the best checkpoint, the last is often not best" (E4/E5, many sources). It agrees with how we sweep and says nothing about why.
- No measured seed-to-seed variance for diffusion LoRA was found. The only hard numbers are from BERT fine-tuning (Dodge et al. 2020, E3 in regime, G for us): std of validation score 0.06 to 0.10 on small sets, and a fraction of runs diverge. Weight-init seed and data-order seed contribute about equally. This supports reading a non-repeat in r09 as plausible noise (G, suggests an experiment only).
- Practitioners name non-determinism (non-deterministic kernels, BF16 stochastic rounding, multi-GPU) as a reason identical settings give different LoRAs (E5, snippets only). Nobody measured it.
- Remedies reported with outcomes are thin: LR decay or shorter runs (single user claim, E5), EMA off for tiny datasets because identity lagged previews (E5, snippet), larger batch with fewer steps (E4-weak, one user), merging best checkpoints (E5, no outcome). No source reports EMA or averaging fixing a spike.
- Mechanisms the reports point to: transients and LR (cosine/lower end-LR), caption-vs-trigger (weak, one user), capacity/rank (LLM), noise (BERT). No report points to timestep/CFG.

## Findings

### 1. Peak-then-fade or weakening with more steps
| # | Report | Model, settings | What it says | Grade | vs our E2 | Mechanism hinted |
|---|---|---|---|---|---|---|
| 1 | BFL FLUX.2 klein training example (primary vendor doc, retrieved 2026-12-12), https://docs.bfl.ai/flux_2/flux2_klein_training_example | Style LoRA, 27 images, LR 9.5e-5, linear rank 128 / alpha 64 (conv 64/32), 3000 steps configured, saved every 150, timestep type "shift", weight decay 0.00015 | The 1500-step checkpoint was best. Higher step counts "introduced excessive realism, compromising painterly spontaneity". Loose sketch-like looks need shorter training. | E4 (settings and result, single run) | Agrees in direction (later is not better, best is mid-run). Contradicts in shape: a smooth drift toward the base's realism, no spike. | Base prior pulling back, or content learnt over style (not tested by the source) |
| 2 | Runpod blog on LoRA rank, epochs, LR (secondary, retrieved 2026-12-12), https://www.runpod.io/blog/effects-of-rank-epochs-learning-rate-textual-loras | Llama-2-7b, prose-style LoRA, one author text, LR 3e-4, rank 512 | 3 epochs: confusing, incoherent prose. 10 epochs: "style and coherence problems are weaker", less literary. LR 3e-6 gave a similar softening. Rank 256 at 3 epochs was the best balance. No measure across steps. | E4 for LLM, G for us | New: more training reduced strength at high rank. This is a decline in a rank-512 adapter that began over-strong, not a peak followed by a fade. | Capacity / effective LR (rank sets strength; epochs and LR are finer controls) |
| 3 | Kohya sd-scripts discussion 1497, Flux LoRA tips (community, retrieved 2026-12-12), https://github.com/kohya-ss/sd-scripts/discussions/1497 | Flux; one user reports Lion, cosine, 3e-4, dim/alpha 8/8, 30 epochs; another AdamW8bit, 36 epochs, 1e-4, 3 cosine restarts ("acceptable" only) | A user says a unique trigger token alone gave "makeup ... more faded and a lot of times looks messy"; others report AdamW8bit giving no great results at any schedule and prefer schedule-free or Adafactor. No peak-then-fade report. | E5 | New. Faint support for caption/trigger weakness. AdamW8bit complaints are relevant to us (we use AdamW8bit) but unquantified. | Caption/trigger; optimiser |
| 4 | Musubi-tuner discussion 455, Wan 2.2 advice (community, retrieved 2026-12-12), https://github.com/kohya-ss/musubi-tuner/discussions/455 | Wan 2.2 motion LoRA rank 32 / alpha 32, LR 1e-4, cosine | One user trained 40 epochs and resumed for 40 more: the final LoRA gave "almost identical results" to the half-length one (then attributed to a resume LR-schedule bug). Another found rank 8 as good as rank 32. | E5 | Neutral. Shows plateau, not fade. The resume-schedule bug is a reminder that resumed runs misreport total steps. | LR schedule |
| 5 | Diffusers default-params write-up (HF blog, retrieved 2026-12-12), https://huggingface.co/blog/alvdansen/revisit-diffusers-default-params | SDXL; suggests 60-210 steps per image checkpoints, max 250 steps x images, UNet LR 5e-5, TE 1e-5 | Presets with too-high LR train fast, force fewer steps and give weaker results. Early overfitting "can look like underfitting". The article does not discuss fading. | E4 (advice with settings, no grid seen) | Partly agrees: LR is the main lever, and high LR with short runs gave worse results. Our 2e-4 and 4e-4 are far above 5e-5 (different model, not comparable). | Transients / LR |
| 6 | Same author, "Thoughts on LoRA Training #1" (HF blog, 2026-12-12), https://huggingface.co/blog/alvdansen/thoughts-on-lora-training-1 | SDXL, no numbers | Diagnostic: shorten training and rerun. If the style becomes more generic, the run was underfit; if the problem resolves, it was overfit. Dataset and caption quality often matter more than parameters. | E5 (no settings) | Agrees weakly: "plain" can mean either under- or over-trained, so a plain checkpoint needs a neighbouring-step comparison. | Caption quality |

Secondhand only (search-engine summaries, page not opened by me, so not claims): a Civitai guide says that if epoch 4 of 8 looks best, the run would have done better stopping at 4 or 5 because it ended on a lower LR (https://civitai.com/articles/7547, 403 on fetch); a practitioner write-up across several bases reports Anima peaking at epoch 8 of 12 and says the author would not read a step rule into three runs (https://civitai.com/articles/38060, 403 on fetch). Both E5, both consistent with "last is not best", neither spiky.

Folklore check: the "overfit then image breaks" story is the dominant narrative in these sources (e.g. Scenario docs and Layer.ai walkthroughs via search snippets say more training means higher overfit risk; one Layer.ai Flux style walkthrough reports style got more consistent through 1000 epochs). Our observed self-healing is not described anywhere I could open.

### 2. Measured seed-to-seed or checkpoint-to-checkpoint variance
- **Dodge et al. 2020, "Fine-Tuning Pretrained Language Models: Weight Initializations, Data Orders, and Early Stopping"** (preprint, opened as PDF, retrieved 2026-12-12; https://arxiv.org/abs/2002.06305). BERT fine-tuned hundreds of times per task, changing only the seed. Table 3 (expected std of validation score): MRPC 0.061, RTE 0.069, CoLA 0.101, SST 0.0028 overall. Weight-init seed and data-order seed each give nearly the same std as the total (e.g. RTE 0.066 and 0.067 vs 0.069), so they contribute comparably. On the small sets (MRPC, RTE, CoLA) a fraction of runs diverge to near-majority performance, with bimodal distributions; divergence can often be seen early. Regime: full fine-tuning, encoder LM, classification, thousands of examples. Grade G for us (E3 in its own regime). Relation to E2: suggests seed noise can be large on small data; does not show spikes. It supports a reseed (r09) as a noise check and supports running more than one seed.
- Search-snippet claims, not opened, listed under Could not verify: LoRA rank-2 seed std 0.063 vs 0.008 full FT (text-to-SQL); same-seed runs spreading as widely as different-seed runs because of non-deterministic kernels; a lucky seed reaching a given FID with up to 2x less compute.
- Diffusion LoRA seed variance: **none found measured** (absence of evidence from a thin search). Practitioner explanations (E5, snippets only): non-determinism from consumer GPUs and multi-GPU parallelism, imperfect RNG state handling, BF16 stochastic rounding. A RunComfy page (opened, 2026-12-12; https://www.runcomfy.com/trainer/ai-toolkit/ai-toolkit-preview-vs-inference-mismatch) says that in "~99% of cases" a preview/inference mismatch is an inference-setup problem and lists seed/RNG handling as one of seven causes; it gives no run-to-run variance. That caveat matters because our r09 comparison must hold the inference stack fixed (already settled by the 2026-12-08 run).
- Checkpoint-to-checkpoint variance within one run: no number found anywhere.

### 3. What practitioners do
| Remedy | Source | Outcome reported? | Grade |
|---|---|---|---|
| Save many checkpoints, sweep, pick best (not last) | BFL doc (saves every 150 steps, picks 1500 of 3000); diffusers write-up (60-210 steps per image); kohya wiki per-epoch save | BFL: yes, single run | E4 |
| Lower LR / shorter run / LR decay | Diffusers write-up; Civitai guide via snippet (epoch 4 of 8 best because of lower end-LR) | No grid seen | E4/E5 |
| Larger batch, fewer steps | Kohya discussion 1497: one user sees better results at 500 steps batch 6 than 1000 steps batch 3 | Qualitative, one user | E5 |
| Schedule-free optimiser or Adafactor instead of AdamW8bit | Kohya discussion 1497 | Qualitative: "difference mostly gone", AdamW8bit "no great results" | E5 |
| Rank-dropout / module-dropout 0.1, min-SNR 10, multires noise | Kohya discussion 1497 reference run, no comparison reported | No | E5 |
| EMA | SimpleTuner OPTIONS doc (primary, retrieved 2026-12-12, https://raw.githubusercontent.com/bghira/SimpleTuner/main/documentation/OPTIONS.md): `--use_ema`, `--ema_decay` (0.999 slow and stable, 0.99 faster), `--ema_warmup_steps`; docs say it "can improve training stability" at resource cost; no outcome data, no checkpoint-stability claim. A Wan 2.2 settings post (snippet only): EMA made identity lag behind previews on tiny datasets, so turn it off for small runs. | Only the negative anecdote | E5 |
| Merge best checkpoints into one model | A Qwen-Image post (snippet only) | No outcome | E5 |
| Caption richer than a lone trigger | Kohya discussion 1497 ("clown test") | Qualitative | E5 |
| Caption dropout | Not found in any opened practitioner source | n/a | n/a |
| Reseed and compare | Dodge et al. recommend more trials and early stopping of weak runs (G) | Yes in BERT | G |

No practitioner source reports averaging or EMA turning an isolated spike into a stable effect. (Trainer-code support for EMA in musubi is w1's.)

### 4. Mechanism pointers
- Noise / seed variance (mechanism 1): Dodge et al. (G); non-determinism anecdotes (E5). Predicts non-repeat at r09 with similar average behaviour.
- Transients / LR (2): diffusers write-up (E4, LR too high gives weaker results); Civitai via snippet (end-LR). Predicts earlier checkpoints at high LR differ from settled late ones.
- Caption explaining-away (3): only one weak user claim (E5). Nothing quantified.
- Capacity (4): rank-512 LLM result (E4, G for us): rank sets strength and more epochs soften an over-strong adapter. Suggests the sign of the epoch effect depends on whether rank/LR is over- or under-powered.
- Non-monotonic dynamics (5): none of the opened reports. Not found.
- Timestep / CFG (6): BFL uses "shift" timestep type but does not tie it to the step effect. No report links CFG to fading.

## Implications
1. Treat r09 as a noise measurement; plan the reading before running. Dodge et al. give the only quantitative precedent: std comparable to the whole spread and a fraction of divergent runs on small data (G). Would be wrong if diffusion LoRA seed noise is far smaller than BERT's, which no source here measures. A cheap check: two or three seeds of r02's recipe, score a fixed transfer-prompt set at every 250 steps.
2. Do not expect outside support for "spike at one checkpoint". Practitioner sweeps with fine spacing (every 150 steps in the BFL case) found a broad best region, not an isolated one. If r09 shows spikes at different steps, that fits noise; if at the same step, a deterministic transient. Would be wrong only if practitioners simply never sampled finely enough, which is plausible.
3. Read "plain" with care: the HF SDXL write-up warns underfit and overfit both look generic. Compare a checkpoint with its neighbours and with a shorter/longer run before calling it faded.
4. Low-cost remedies that practitioners report are LR decay and picking the mid-run checkpoint; our cosine runs "settle plain", so decay alone has not worked for us. EMA is unproven and has one negative anecdote for tiny datasets; test it only after r09 sets the noise baseline.
5. AdamW8bit is named as weak by two kohya users (E5); an optimiser arm is a candidate but low priority.

## Could not verify
- Reddit r/StableDiffusion, r/FluxAI threads: not reached directly. A few appeared only as search results and were not opened. Nothing from Reddit is used as a claim.
- Civitai article pages (7547, 38060, 11394, 14137) and the Medium "50 Flux.2 klein LoRA training runs" article returned 403; only search summaries seen. The 50-runs article might contain a step-vs-quality sweep or seed comparisons; unread.
- Search-snippet-only arXiv items (text-to-SQL LoRA seed std 0.063 vs 0.008, arXiv 2607.25583; quantized-LoRA same-seed spread, 2608.23816; FID seed sensitivity, HF paper 2606.20536). Not opened, so not used as claims. Their ids are recent and I could not check them. Papers belong to w1-w5.
- LLM "spurious forgetting" or format-learned-then-lost analogues: no search run for it (budget), no source found. Belongs with w4.
- Kohya sd-scripts and ai-toolkit issue trackers: only discussion 1497 and musubi 455 were opened; no issue-tracker search for "weaker with more epochs" was run beyond one web search that found none. OneTrainer wiki and diffusers training docs not read.
- Whether the Layer.ai "1000 epochs more consistent" and Scenario docs claims hold: snippets only.

## Open questions
- Does the Klein 50-runs article or the ai-toolkit/musubi issue trackers hold a seed-repeat or step sweep? A direct tracker search (GitHub search UI) would find it.
- Is there any LoRA diffusion paper or blog that repeats the same recipe over several seeds and shows per-checkpoint outputs? (w1 may know.)
- Do trainers using stochastic rounding or 8-bit optimiser state add run-to-run noise beyond seed? Reading the musubi/bitsandbytes code would settle it (w1).

## Sources
- https://docs.bfl.ai/flux_2/flux2_klein_training_example · primary (vendor doc) · 2026-12-12 · style LoRA best at 1500 of 3000 steps, settings
- https://www.runpod.io/blog/effects-of-rank-epochs-learning-rate-textual-loras · secondary · 2026-12-12 · LLM LoRA rank/epoch/LR table
- https://huggingface.co/blog/alvdansen/revisit-diffusers-default-params · secondary · 2026-12-12 · SDXL LR, checkpoints per image, overfit signs
- https://huggingface.co/blog/alvdansen/thoughts-on-lora-training-1 · secondary · 2026-12-12 · underfit/overfit diagnostic
- https://github.com/kohya-ss/sd-scripts/discussions/1497 · community · 2026-12-12 · optimiser, trigger-only caption, batch remarks
- https://github.com/kohya-ss/musubi-tuner/discussions/455 · community · 2026-12-12 · resume/plateau reports, Wan 2.2
- https://raw.githubusercontent.com/bghira/SimpleTuner/main/documentation/OPTIONS.md · primary (docs) · 2026-12-12 · EMA options and wording
- https://www.runcomfy.com/trainer/ai-toolkit/ai-toolkit-preview-vs-inference-mismatch · secondary · 2026-12-12 · seed/RNG and mismatch causes
- https://arxiv.org/abs/2002.06305 (PDF read, Table 3) · primary preprint (published ICML-era NLP paper; peer-review status not checked) · 2026-12-12 · seed variance numbers
- Search-result summaries (not opened pages): https://civitai.com/articles/7547 and https://civitai.com/articles/38060 · community · 2026-12-12 · secondhand mentions only
- Search result list for Layer.ai, Scenario and dev.to seed claims · community · 2026-12-12 · secondhand mentions only, not used as claims
