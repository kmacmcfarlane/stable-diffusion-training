---
lane: w3-lora-capacity-and-breaking
run: 2026-12-12-style-lora-peak-then-fade
date: 2026-12-12
sources: 12
confidence: uncertain
---
# LoRA capacity, collapse resistance and breaking (mechanisms 4 and 7)

## TL;DR
- The strongest outside evidence that LoRA "forgets less" is from LLMs (Llama-2-7B, billions of tokens, code/math), not diffusion. For us it is G (general): it supports a bounded-drift story but does not show that a 225-image style LoRA cannot break. Confidence: well-supported for LLMs, uncertain for us.
- The same LLM study says LoRA is more LR-sensitive than full fine-tuning, improves monotonically with LR "up to a value at which training diverges", and wants LR about 10x the full-FT LR (5e-5 to 5e-4 for 7B LLMs). Our 4e-4 break and 1e-4 near-base fit this shape (agree, G). Single source (Biderman 2024, TMLR), E4/G.
- Read from musubi code: scale = alpha / rank, and alpha = rank gives scale 1 at any rank. So rank 64/alpha 64 is NOT matched effective LR to rank 32/alpha 32. Under rsLoRA theory (proved for SGD only), a constant scale gives a larger update as rank grows. Expect rank 64 at alpha 64 to behave like a higher LR (roughly 1.4x to 2x, inference, not measured). Confidence: code is established; the size of the effect is uncertain.
- Nothing I opened shows a documented LR threshold for LoRA on a flow/DiT model. The only numbers are SD-XL/FLUX personalisation settings (1e-4 at rank 64, 500-800 steps, batch 1; Prodigy for FLUX). Our E2 thresholds (4e-4 breaks, 2e-4 peaks, 1e-4 stays near base) are new data, not confirmed or contradicted.
- r07 (collapse at 2000, strong but distorted at 3000) is consistent with a transient excursion of a bounded adapter at too-high LR, not permanent damage. That is a hypothesis (E2 plus G); the cheapest check is per-checkpoint adapter norm and the product norm `|scale*B@A|`.
- Fade vs break are separable measurements: fading = the adapter product norm stays modest or shrinks while the transfer effect drops; breaking = norm grows or spikes together with off-distribution artefacts. No one has published this discrimination for diffusion LoRA that I could open.
- T-LoRA (single-image SD-XL/FLUX) finds overfitting concentrated at high-noise timesteps (t in 800-1000, DDPM convention). Qualitative only. Regime: 1-3 images, so G for 225 images. Timestep sampling belongs to w5.

## Findings

### 1. Why LoRA resists collapse: evidence and regime

| Claim | Source (tier, retrieved 2026-12-12) | Regime | Grade | vs our E2 |
|---|---|---|---|---|
| LoRA underperforms full FT on target domain at common ranks (16-64) but forgets less; forgetting scales with rank and training length; "learns less, forgets less" | Biderman et al. 2024, arXiv 2405.09673, TMLR (primary, read via pdftotext) | Llama-2-7B; code and math; CPT up to 20B tokens, IFT up to ~16 epochs; ranks 16/64/256 | G (LLM, large data) | New/agree: consistent with "near base" at 1e-4, says nothing about our 225-image regime |
| Learning-forgetting curves move up-left with more data and higher rank | same | same | G | Agree in direction (more update, more change) |
| LoRA forgets less than weight decay and attention dropout, which hurt at longer training | same, Fig. 4 | Llama-2-7B | G | New |
| Full FT does not learn low-rank perturbations: delta-W needs a rank 10-100x typical LoRA ranks to explain 90% variance; grows with training data | same, sec. 4.6 | Llama-2-7B, Starcoder CPT | G | New: suggests rank 32 cannot express a full-FT-like change, a capacity ceiling on drift |
| LoRA is more LR-sensitive than full FT; improves monotonically with LR until divergence; best LoRA LR about 10x full-FT LR, 5e-5 to 5e-4 | same, sec. 4/App. B | Llama-2-7B IFT, 2 epochs | G | Agree: our 1e-4 (weak), 2e-4 (peak), 4e-4 (collapse) is a monotone-then-diverge pattern |
| LoRA with small fixed alpha plus high LR "creates instabilities and often leads to inferior performance"; alpha = 2r recommended | same, sec. 4.7 | Llama-2-7B r=256 | G | New for alpha; we use alpha = r (scale 1), not 2r (scale 2) |
| Instabilities forced lower LRs at high rank (2e-4 at r=16/64, 1e-4 at r=256 with alpha=2r) | same, App. (lines on training details) | Llama-2-7B | G | Supports "higher rank at fixed scale needs lower LR" |
| Intruder dimensions: LoRA adds new high-norm singular vectors absent in full FT; their number correlates with forgetting; higher LR and alpha produce more; scaling them down recovers pre-training behaviour with small downstream loss | Shuttleworth et al., arXiv 2410.21228 (primary, abstract plus text read) | RoBERTa-base (6 tasks), Llama-2-7B | G | New: a candidate signature of "break" in weight space (spectral outliers in B@A, not just norm) |
| Number of intruder dimensions appears to drop at very high rank (r=2048 case) | same, sec. 5 | Llama-2-7B math | G | New; relevant only if we raise rank a lot |
| In DDPM U-Net/Tiny DiT on CIFAR-10, rank 4-8 gave the best FID; higher ranks limited gains | Khazrak et al., arXiv 2609.10656 (primary, abstract only, v1; peer-review status not checked) | CIFAR-10, ranks 2-32, fixed optimiser settings, no overfitting analysis | G, weak | Neutral: wrong scale and no LR retuning |

Mechanism reading (inference, G): three bounds act together. (a) The frozen base fixes the feature set. (b) B is zero at init (confirmed in musubi `lora.py`), so the adapter starts at the base and grows only as gradients push it. (c) Rank caps the update's dimensionality. None of the three bounds the norm of the update. Only LR, steps and scale do. So "resists collapse" is true in the sense of bounded function-space reach, not unconditional. Our r07 shows it can still be pushed to visible collapse.

Disagreement worth naming: Biderman et al. say the gap to full FT is large for code/CPT but nearly closed for IFT at high rank. They themselves note IFT-like (small, structured) tasks are where LoRA matches. A style LoRA on 225 images is closer to the IFT/small-data end, so "LoRA can't learn much" is weak support for our case. The LLM result also covers hundreds of millions of tokens; 10,000 steps at batch 1 on 225 images is about 44 epochs on a tiny set, with no LLM analogue in this paper.

### 2. When LoRA breaks a model

- No source I opened gives an LR/rank/step threshold at which a DiT or flow-model LoRA collapses. I did not find a controlled diffusion LoRA sweep. A web search for colour/saturation collapse at high LR returned only practitioner advice and unrelated papers (Could not verify below).
- Practitioner post (community, anecdote): a Hugging Face blog by a LoRA trainer argues diffusers' default LoRA LRs (UNet, text encoder) are too high for diffusion LoRA, citing fidelity loss and concept overfitting, and suggests UNet 5e-5, steps about 250 per image (https://huggingface.co/blog/alvdansen/revisit-diffusers-default-params; seen only as a search snippet, not opened; E5). SD-era UNet, not flow DiT. w6 owns practitioner reports.
- T-LoRA settings as a data point (primary, arXiv 2507.05964 HTML, preprint): SD-XL, Adam, batch 1, LR 1e-4, weight decay 1e-4, rank 64, 500-800 steps on ONE image, where overfitting is the failure they target. FLUX.1-dev: Prodigy (LR 1), 400-500 steps. They report no collapse threshold. Grade G for us. It shows that "break" in the personalisation sense is memorisation of the single input (poses, backgrounds), not colour collapse.
- T-LoRA finds high-noise timesteps overfit most (t in 800-1000 on a 0-1000 scale where 1000 is noise), evidenced by qualitative SD-XL figures, with no numeric per-timestep overfit score (primary, preprint). Grade G for us (SD-XL/FLUX, 1-3 images). Mapping to Ideogram's flow parametrisation and shifted logit-normal sampling is w5's.
- DreamBooth language drift and prior preservation: I opened only the abstract, which names the class-specific prior-preservation loss but not language drift or LR. I cannot cite it for drift (https://arxiv.org/abs/2208.12242, primary, retrieved 2026-12-12). Not relevant to a style set without a class token anyway; noted and dropped.
- rsLoRA (arXiv 2312.03732, primary, read via pdftotext): Theorem 3.2 says that unless the scale gamma_r is in Theta(1/sqrt(r)), learning is unstable or collapsing for large r; the proof is for SGD; the authors note AdamW may change this and report instability for rank 2048 when scaling by init only. Regime: Llama-2, ranks 4 to 2048. Grade G.
- LoRA+ (arXiv 2402.12354, abstract only): same LR on A and B is suboptimal at large width; a ratio gives 1-2% gains and up to ~2x speed-up. Regime: LLM/vision-language fine-tuning (model families not read). Musubi's visible trainer code had no LoRA+ handling in the part I read (the file was truncated at ~100k of ~105k characters), so I cannot say whether a ratio option exists. Grade G.
- Alpha vs LR (arXiv 2606.12883, abstract only, preprint, status unknown): claims alpha scaling gives gains LR scaling cannot, optimal alpha rises roughly as sqrt(rank). Unverified detail; single abstract. Grade G, weak.

### 3. Reading r07 (4e-4 constant: dark collapse at 2000, strong but distorted at 3000)

All of this is inference, graded E2 plus G; no outside source describes this signature.
- A collapse followed by a stronger-but-distorted state at 3000 means the run did not diverge to NaN or to a permanently destroyed adapter. That fits a spike (Adam with 8-bit state and batch 1 produces occasional large steps) that the loss-gradient then partly corrected. It does not fit a monotone drift.
- "Dark" is a global, low-frequency change (mean exposure/contrast). A low-rank adapter in every block can add a coherent global bias when its norm is large. That predicts the adapter-product norm peaks at or just before step 2000. This is testable on the saved checkpoints.
- Intruder-dimension view (G): large LR/alpha creates a few high-norm singular directions that damage base behaviour; "distorted" outputs at 3000 may be the same directions less extreme. Predicts top singular values of `scale*B@A` per layer exceed the 1e-4 and 2e-4 runs by a visible margin at 2000.

### 4. Rank/alpha/LR interaction, read from musubi code (S6)

Source: `src/musubi_tuner/networks/lora.py` on the main branch, fetched via WebFetch and summarised, retrieved 2026-12-12 (primary; I read a fetch summary, not a line-by-line view, so quotes are the tool's paraphrase).
- `scale = alpha / lora_dim`; alpha None or 0 becomes `lora_dim` (scale 1). Delta added in forward is `lx * multiplier * scale`. Defaults in `create_network`: dim 4, alpha 1.0 (scale 0.25) if not given.
- `lora_down` is Kaiming-uniform (a=sqrt(5)); `lora_up` is zero. Optional dropout, rank dropout (scale compensated by 1/(1-p)) and module dropout exist and are off unless set.
- Ideogram 4 network (`lora_ideogram4.py`): targets `Ideogram4TransformerBlock`, excludes `.*adaln_modulation.*`, passes `network_dim`/`network_alpha` straight to `lora.create_network`; no LoRA+ param groups in that file.
- Trainer (`training/trainer_base.py`, truncated fetch): optimiser built as `optimizer_class(trainable_params, lr=lr, **optimizer_kwargs)` from `--optimizer_args`; no per-group weight decay; gradient clipping only if `max_grad_norm != 0`; default values of weight decay and max_grad_norm were not visible. So adapter weight decay is the bitsandbytes default unless the operator set it. I did not open the bitsandbytes default; do not rely on a number.

Consequences (inference from code plus rsLoRA theory; E2-untested):
- Rank 64/alpha 64 gives scale 1, same as 32/32. The multiplier on each rank component is unchanged, but there are twice as many components. Under rsLoRA's analysis a constant scale makes the function-space update grow with rank: roughly sqrt(2) if components add incoherently, up to 2x if coherently. Adam normalises per-element step size, so the argument for Adam is heuristic (theorem is SGD).
- A matched-effective-step rank-64 arm would use scale between 0.5 and 0.71, i.e. alpha 32 to 45 at rank 64. Alpha 32 is the simplest choice (scale 0.5).
- Capacity for style: rank 32 across all attention/FFN projections in a DiT is a large parameter budget; a painterly style is generally low-dimensional. No source I opened measures style rank. I expect rank to matter less than LR/steps (inference); the LLM literature's rank dependence is for code/math knowledge acquisition (Biderman), a different demand.
- Weight decay: AdamW decoupled decay shrinks B and A each step by lr*wd; with lr 1e-4 and wd 1e-2 that is 1e-6 per step relative, about 1% over 10,000 steps, negligible against the gradient signal (arithmetic, assuming the default is 1e-2; unverified). Therefore weight decay is unlikely to explain fading in our runs unless the operator set a larger value. Check `optimizer_args` in the run logs.

### 5. Predictions: fade vs break, and the cheapest discriminating tests

| Regime | Adapter norm trajectory (`scale*|B@A|`) | Samples | Likely settings |
|---|---|---|---|
| Fade (self-healing) | modest, plateaus or shrinks relative to peak; no spectral outliers | coherent, style on transfer prompts shrinks | LR at or below ~2e-4 at scale 1; 1e-4 run to 10,000 steps |
| Break | grows or spikes, top singular values large | colour/exposure shifts, artefacts, subject-class loss | 4e-4 at scale 1; rank/alpha raised without LR cut |
| Excursion then recovery | spike at a checkpoint then relaxes | one bad checkpoint then strong but distorted | r07 |

If the norm tracks the effect (rise then fall together), fading is real weight movement back toward base. If the norm keeps growing while the transfer effect falls, fading is not "the adapter shrinks" but the adapter's direction changing (rotation) or the conditioning shortcut of w2. Both predictions are inference.

Cheapest tests, in order (no new GPU training for the first two):
1. Offline, on existing r02/r07/r08 checkpoints: per layer Frobenius norm of `scale*B@A`, top-5 singular values (intruder-style outliers), and the cosine between successive checkpoints' deltas. Cost: minutes on CPU/GPU, no sampling. Tells excursion from monotone drift, and whether 1000 is a peak in norm or in direction.
2. Sampling-only: scale the adapter multiplier (0.5, 0.75, 1.0, 1.25) on the peak checkpoint and a faded checkpoint. If the faded checkpoint at multiplier 1.5 resembles the peak, the fade is mostly magnitude. If it does not, the direction changed. Cost: a handful of images.
3. One training pair at matched effective step: rank 32/alpha 32 vs rank 64/alpha 32 at 2e-4 (r02 recipe), same seed, same caption set. Predicts: if rank only adds capacity, the peak shape is unchanged; if the peak window shifts or shortens, effective step was the driver. Note w1 owns seed noise: run r09 first or share the reseed so rank is not confounded with seed.
4. Optional: rank 64/alpha 64 vs 32/32 at 2e-4, to confirm that unmatched scale acts like an LR increase (expect the 4e-4-like early excursion).

## Implications (ranked)
1. Do not raise rank at alpha = rank as a "more capacity" test: it also raises effective step (code-read; size uncertain). If rank is tested, hold the step with alpha about half to 0.7 of rank. Would be wrong if Adam's per-element normalisation makes the update independent of rank in practice; test 4 settles it.
2. Run test 1 (adapter norm and spectrum per checkpoint) before r09 is read: it separates "fade" from "break" without a new run, and it is the cheapest discriminator. Would be wrong if norm is uninformative because the effect lives in a few tiny directions; the singular-value view in the same test mitigates that.
3. Treat 4e-4 at scale 1 as past the stable range and 2e-4 as the edge; the LLM literature says the best LoRA LR is the highest stable one, consistent with our peak at 2e-4. Not a recommendation to raise LR; the evidence is G.
4. Read the sweep for excursions: a single bad checkpoint (r07) is not a "broken model". Judge by whether neighbouring checkpoints recover.
5. Check `optimizer_args` and `max_grad_norm` in the r02/r07 run configs. Clipping on or off changes how much of r07's spike the optimiser can absorb.

## Could not verify
- A diffusion or flow-model LoRA LR/rank threshold study with controlled sweeps: searched once (generic query); only a practitioner post and unrelated papers surfaced. Absence of evidence in my search, not evidence of absence.
- Colour/contrast/saturation collapse at high LR as a documented signature: no source found or opened.
- DreamBooth language drift and LR details: only the abstract opened; it does not mention drift.
- LoRA+ ratio values and its experiments (abstract only); rsLoRA experiments beyond the theorem; the 2606.12883 paper beyond the abstract.
- Musubi: default weight decay and `max_grad_norm`, whether a LoRA+ option exists (fetch truncated, `parser_common.py` not opened); bitsandbytes AdamW8bit default weight decay (not opened).
- The musubi `lora.py` details come from the fetch tool's summary of the file, not a full read.
- T-LoRA full read (HTML summary only); the FLUX LR=1 setting is for Prodigy.

## Open questions
- Does Adam's per-element normalisation make a rank-64/alpha-64 adapter's function-space step grow with rank in practice? Answer: test 3/4 above, or a norm-per-step log from a short run.
- Which singular-value or norm signature precedes the dark collapse in r07? Answer: test 1 on r07 checkpoints 1500-2500 if saved (finer spacing helps).
- Is the fading a magnitude or a direction effect? Answer: test 2.
- Weight decay actually set in the runs: operator's run config.
- Timestep interplay with the high-noise overfitting finding (w5) and caption shortcuts (w2).

## Sources
- https://arxiv.org/abs/2405.09673 (PDF at https://arxiv.org/pdf/2405.09673) · primary, TMLR 2024 · 2026-12-12 · LoRA learns less/forgets less; LR sensitivity, alpha=2r, rank of full-FT delta
- https://arxiv.org/abs/2410.21228 (PDF) · primary, arXiv preprint v3 · 2026-12-12 · intruder dimensions, LR/alpha effect on them
- https://arxiv.org/pdf/2312.03732 · primary, arXiv preprint · 2026-12-12 · rsLoRA theorem 3.2 (SGD), instability at high rank
- https://arxiv.org/abs/2312.03732 · primary abstract · 2026-12-12 · rsLoRA claim
- https://arxiv.org/abs/2402.12354 · primary abstract · 2026-12-12 · LoRA+ claim (abstract only)
- https://arxiv.org/html/2507.05964 and https://arxiv.org/abs/2507.05964 · primary, preprint · 2026-12-12 · T-LoRA timestep overfitting, training settings
- https://arxiv.org/abs/2609.10656 · primary abstract, preprint · 2026-12-12 · rank trade-off on CIFAR-10 DDPM (weak)
- https://arxiv.org/abs/2606.12883 · primary abstract, preprint · 2026-12-12 · alpha vs LR claim (weak)
- https://arxiv.org/abs/2208.12242 · primary abstract · 2026-12-12 · DreamBooth (not usable for drift)
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/networks/lora.py · primary code (fetch summary) · 2026-12-12 · scale, init, dropout
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/networks/lora_ideogram4.py and .../training/trainer_base.py · primary code (fetch summaries, trainer truncated) · 2026-12-12 · target modules, optimiser creation
- https://huggingface.co/blog/alvdansen/revisit-diffusers-default-params · community, search snippet only · 2026-12-12 · LR advice anecdote (not opened)
