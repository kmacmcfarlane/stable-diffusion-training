---
lane: w4-nonmonotonic-memorisation
run: 2026-12-12-style-lora-peak-then-fade
date: 2026-12-12
sources: 11
confidence: uncertain
---
# Non-monotonic dynamics (grokking, epoch-wise double descent, diffusion memorisation) vs a style-LoRA peak-then-fade

Reading depth: only Favero et al. (arXiv 2505.16959) was read beyond the abstract (full text via pdftotext, section and appendix numbers below are from that text). All others were read at abstract level only, so they support regime and headline claims and nothing finer. Every borrowed result is G for us (pre-training or full training, or full fine-tuning of a U-Net at large N). None was shown for LoRA fine-tuning of a flow-matching DiT.

## TL;DR
- None of the three phenomena predicts a 250-step-wide peak in out-of-distribution (OOD) style transfer followed by a fade. The literature's non-monotonic curves are in test loss or FID versus training time, over thousands to hundreds of thousands of steps. Confidence: well-supported as a "does not predict" reading, though it rests on abstracts for most papers. Grade G.
- The one result with a usable quantitative scaling is Favero, Sclocchi and Wyart. Memorisation onset time is proportional to dataset size P, counted in optimiser steps, not epochs. It was shown for iDDPM on CelebA and CIFAR-10 and for Stable Diffusion v2.1 fine-tuned on LAION subsets (primary, preprint v3, TMLR 2026 header). Grade G. Our 225 images give no calibrated onset, because the constant is unknown and their batch size was 16.
- That law has the opposite shape to our observation. It predicts generalisation first, then memorisation (copying), with a gap that widens as the data grows. The late anchor drift toward the dataset look is consistent in direction with memorisation onset. The fade of transfer is not predicted by it. Verdict: partial agreement with the anchor drift, no account of the peak.
- Grokking and epoch-wise double descent predict improvement after a long plateau or after a loss bump. They need weight decay or an algorithmic task (grokking) or label noise and heavy overparameterisation (double descent). We have neither a weight-decay-driven norm collapse (not established) nor label noise. Treat both as weak candidates. Grade G.
- Fine-tuning-specific evidence is thin. Few-shot diffusion fine-tuning shows a non-monotonic "corruption stage" (fidelity improves, then noisy patterns appear, then it recovers with severe overfitting) (abstract only). LoRA is reported to memorise less than full fine-tuning in an LLM study, and in one SD Imagenette study, per a search snippet. Nothing found on a "style transfer peaks then fades" curve. Absence of evidence in what I searched, not evidence of absence.
- Cheapest discriminating test: for each existing checkpoint, render the anchor prompts (dataset-like) and the OOD prompts with fixed seeds, and compute nearest-neighbour similarity (an SSCD or DINOv2 embedding) of every render against the 225 training images. Memorisation predicts anchor NN similarity rising monotonically with steps, with OOD renders unaffected. Pure noise predicts no trend. This is sampling-only and needs no new training.

## Findings

### F1. Favero, Sclocchi, Wyart, "Bigger Isn't Always Memorizing" (arXiv 2505.16959)
- Source: https://arxiv.org/abs/2505.16959 and https://arxiv.org/pdf/2505.16959 (v3, header "Published in TMLR 06/2026"). Primary, peer-reviewed venue per header, retrieved 2026-12-12.
- Claim: a generalisation window tau_gen << tau << tau_mem, where tau_mem grows linearly in P (Eq. 1, "tau_mem ∝ P"; also text near Sec. 4). Test-split FID is non-monotonic with a minimum near tau_mem (Fig. 1). Before tau_mem two models trained on disjoint subsets generate nearly the same images (Fig. 2, CelebA P=2048). After tau_mem they diverge and copy.
- Regime: iDDPM U-Nets from scratch on CIFAR-10 and CelebA, P in {2048..16384}, 262,144 steps (App. B). Also GPT-style language diffusion, and a random-hierarchy grammar toy. Stable Diffusion v2.1 full U-Net fine-tune (App. C): 262,144 steps, 8,192 LAION images, 256 px, batch 16, constant LR 5e-6 with 5,000 warm-up steps. Their early-stop checkpoint was tau = 8,192 steps (= P, as plotted). The similarity-to-nearest-training-image (SSCD) score at 262,144 steps is higher than at 8,192 (Fig. 7b). No LoRA, no flow-matching DiT, no style task.
- Claim: total optimisation steps, not epochs, control tau_mem. It is essentially unchanged from small-batch SGD to full-batch GD (Fig. 17), and Adam shifts it only by a constant factor (Fig. 18) (Sec. 4 text).
- Grade G (pre-training and full fine-tune, large P). Versus our E2: new. It implies that "4.4 epochs at step 1000" is not the right unit; steps and batch matter.
- Caveat on extrapolating: the linear law has an unknown constant. With the SD example the early-stop point was about P steps at batch 16. Taking that at face value for P=225 gives a few hundred steps, but their LR was 5e-6 (full U-Net), ours is 1e-4 to 4e-4 on a rank-32 adapter, so the constant is not transferable. I do not claim a predicted onset for us.

### F2. Pham et al., associative-memory view (arXiv 2505.21777)
- Source: https://arxiv.org/abs/2505.21777, abstract only. Primary (preprint), 2026-12-12.
- Claim: diffusion models form a separate attractor per training sample below a critical storage capacity, and move to generalisation as data grows. "Spurious states" appear beyond capacity and are argued to be the first signs of generative ability.
- Regime: theory plus small-scale experiments across architectures and datasets (per abstract). Predicts a dataset-size transition, not a step-wise peak. Grade G. Versus E2: new, no direct test. It would say a 225-image set sits deep in the memorisation-attractor regime for a model trained to convergence, but our LoRA at 1e-4 to 2e-4 is nowhere near convergence of the full score.

### F3. arXiv 2605.06077 (Marion and Wu), position paper
- Source: https://arxiv.org/abs/2605.06077, abstract only, retrieved 2026-12-12. Secondary/primary position paper with a CIFAR-10 study.
- Claim: memorisation and generalisation are incompatible in diffusion models; the research priority is the pre-memorisation phase. No quantitative dynamics read. Grade G. Versus E2: no content on peak-then-fade. Low relevance beyond framing.

### F4. Kadkhodaie et al. (arXiv 2310.02557)
- Source: https://arxiv.org/abs/2310.02557, abstract only. Primary, retrieved 2026-12-12.
- Claim: with enough training data, two networks trained on disjoint sets learn nearly the same score; the denoiser shrinks in a geometry-adaptive harmonic basis. The page gave no numeric N threshold. I did not read the paper, so I make no claim about the transition size.
- Regime: from-scratch training, large image sets. Grade G. Versus E2: new but not time-resolved. It gives no step-wise prediction.

### F5. Gu et al. "On Memorization in Diffusion Models" (arXiv 2310.02664)
- Source: https://arxiv.org/abs/2310.02664, abstract only. Primary (TMLR per page), 2026-12-12.
- Claims: memorisation tends to appear on small training sets; "effective model memorization" (EMM) is the largest set size at which a model still matches the memorising optimum; conditioning on uninformative random labels sharply increases memorisation.
- Regime: from-scratch models on small image sets. Grade G. Versus E2: the random-label finding is a hint for w2's lane (uninformative conditioning increases memorisation), not tested by us. Dataset size 225 is deep in the small-data memorisation region by their framing.

### F6. Somepalli et al. 2023 (arXiv 2212.03860)
- Source: https://arxiv.org/abs/2212.03860, abstract only. Primary, 2026-12-12.
- Claim: replication is measured by image retrieval against training data; training-set size affects replication rate; SD copies in some cases. The page did not give the effect numbers. I did not read the body, so claims about their fine-tuning protocol come only through Favero's description (their code base is reused by Favero for SD fine-tuning on LAION-10k). Grade G.
- The SSCD-based nearest-neighbour similarity score used here is also what F1 uses, so it is an established metric for the proposed test.

### F7. Carlini et al. 2023 (extraction from diffusion models)
- Not opened. Listed in the brief; I did not retrieve it. See Could not verify.

### F8. Grokking
- Power et al. 2022, arXiv 2201.02177, https://arxiv.org/abs/2201.02177, abstract only, primary (workshop preprint). Small algorithmic datasets; generalisation arrives long after overfit; smaller datasets need more optimisation. Grade G. No step counts read.
- Liu et al. "Omnigrok", arXiv 2210.01117, https://arxiv.org/abs/2210.01117, abstract only, primary. Cause attributed to a mismatch of train loss ("L") and test loss ("U") as functions of weight norm; depends on data size and weight decay; grokking induced on image, language and molecule tasks, eliminated on algorithmic ones. Grade G.
- Nanda et al.: not opened.
- Regime: from-scratch training, mostly modular arithmetic, with weight decay. Prediction: delayed generalisation after memorisation, the reverse ordering of the diffusion result. Fading of an already-learned behaviour is not what grokking predicts.
- Versus E2: contradicts (wrong direction: grokking is late gain, we see early gain then fade). Applies only if the OOD-transfer feature is the late-emerging one, which our data does not show for r08 (to 10,000 steps, near base throughout).

### F9. Epoch-wise double descent
- Nakkiran et al. 2019, arXiv 1912.02292, https://arxiv.org/abs/1912.02292, abstract only. Primary. Test performance can worsen then improve as a function of training epochs; defined via effective model complexity.
- Regime: supervised classification (and translation per the paper, not verified here), usually with label noise, from scratch. Prediction: a bump in test error at the interpolation threshold. A bump followed by recovery could in principle be mapped onto "peak then fade", but the map is reversed (the bump is a degradation, ours is a gain). Grade G. Versus E2: no direct support. The effective-model-complexity idea would need training near interpolation, which a rank-32 LoRA at a flat loss of ~0.78 is not.

### F10. Fine-tuning and LoRA memorisation evidence (what exists)
- Few-shot corruption stage: https://arxiv.org/abs/2405.19931, abstract only, preprint. Fidelity first improves, then degrades with noisy patterns, then recovers alongside severe overfitting. Attributed to a narrowed learning distribution. Model, step counts, LoRA or not: not given on the abstract page. Grade E4 at best for the existence of a non-monotonic few-shot curve; for us G because setup unread. Versus E2: partially agrees (non-monotonic curve exists in few-shot fine-tuning), but the described shape is degrade-then-recover, which is not our fade.
- LoRA memorises less than full fine-tuning: LLM study, https://arxiv.org/abs/2506.20856, abstract only. LLM, not diffusion; grade G. A search snippet (not opened) also reports a diffusion Imagenette finding that higher LoRA rank raises memorisation; secondhand, community-level search summary of https://arxiv.org/abs/2405.19458 (MemControl, not opened), so not a claim.
- Search done: one standard web search (memorisation in diffusion fine-tuning, LoRA, DreamBooth, onset) plus the fetches above. Found no paper that tracks memorisation versus step in LoRA fine-tuning of a DiT and reports a transfer peak. Only 1 search was spent on this, so the "none found" is weak.

### Table: phenomenon, prediction, regime

| Phenomenon | Predicts, in steps and size | Regime shown | Fit to 250-step peak at ~4 epochs then fade | Grade |
|---|---|---|---|---|
| Diffusion memorisation onset (F1) | tau_mem ∝ P steps; generalise first, copy later; FID minimum near tau_mem | U-Net from scratch at 2k-16k images; SD2.1 full fine-tune at 8k images | Shape reversed; matches late anchor copying only | G |
| Spurious/associative memory (F2) | transition with data size, not time | theory plus small experiments | none | G |
| Grokking (F8) | late generalisation after overfit; steps rise as data shrinks; needs weight decay | algorithmic tasks, from scratch | wrong direction | G |
| Epoch-wise double descent (F9) | error bump then recovery near interpolation | classification, label noise | wrong sign, not near interpolation | G |
| Few-shot corruption stage (F10) | improve, degrade with noise patterns, recover with overfit | diffusion few-shot fine-tune (details unread) | partial analogy | G/E4 |

## Implications (ranked)
1. These theories are unlikely to explain a 250-step-wide peak, so treat the r02 step-1000 spike first as noise or an optimiser or caption effect (w1, w2) until a repeat (r09) says otherwise. Would be wrong if r09 reproduces a peak at a similar step on a new seed; then a real phase (even if not these theories) becomes more likely.
2. The late anchor drift is the one observation these theories speak to. A memorisation-onset reading predicts nearest-neighbour similarity of anchor renders to the training images rising with step and gaining a gap versus OOD prompts. Cheap to run on existing checkpoints. Would be wrong if the similarity is flat while the "look" still drifts, which would point to style transfer rather than copying.
3. Count in steps, not epochs, when planning r09/r10 horizons (F1: steps control onset, optimiser changes it only by a constant). Caveat: shown for full models, not LoRA, grade G. Would be wrong if LoRA onset scales with epochs.
4. Do not read a flat training loss as a sign of no memorisation. F1 detects onset through a train/validation loss gap. Hold out 20-30 images and log held-out loss at fixed sigma and seed per checkpoint; a gap opening is the cheap memorisation signature. That costs one extra eval pass per checkpoint. Would be wrong if the gap is too noisy at that sample size.
5. Grokking and double descent: drop from the candidate list unless a fixed-LR run with weight decay shows delayed late gain. Low cost to ignore.

## Prediction for our observations and discriminating test
- Peak at step 1000, plain at 750 and 1250 (r02): memorisation, grokking and double descent all predict smooth, wide trends, not a one-checkpoint spike. Predict: not explained here.
- Late anchor drift (r08): memorisation predicts drift. Test A (sampling-only): per checkpoint, 8-16 anchor prompts and 8-16 OOD prompts, 4 fixed seeds; embed renders and the 225 training images (SSCD as in F1 and F6, or DINOv2 as a stand-in, my choice, not from a source); report mean max cosine similarity versus step. Memorisation: anchor rises, OOD flat. Noise: no trend. Style transfer: both rise, OOD rises with the peak.
- Test B (training-time): hold out a small image set; measure noise-matched loss on train versus held-out at fixed sigma and seed each checkpoint. A widening gap marks tau_mem. Dataset-size scaling test (expensive, optional): run 112 versus 225 images at the same recipe; the law predicts the gap onset roughly halves in steps. One extra run.

## Could not verify
- Carlini et al. 2023 and Nanda et al. 2023: not opened.
- Body of Kadkhodaie, Somepalli, Gu, Pham, Marion and Wu, Power, Liu, Nakkiran: abstract level only. Dataset-size thresholds for Kadkhodaie's transition not retrieved.
- Whether the few-shot corruption-stage paper (2405.19931) uses LoRA or DreamBooth, and at what steps: not given on the abstract page.
- "Higher LoRA rank raises memorisation in SD" is from a search snippet of an unopened paper (secondhand).
- The Favero SD experiment's exact tau_mem in steps for each P was read from a plot description and the early-stop checkpoint, not from a numeric table.

## Open questions
- Does memorisation onset in a rank-32 LoRA on a DiT scale with steps like the full-model result? Would come from Test B on a P=112 versus 225 pair.
- Is the r02 spike one checkpoint of a smooth oscillation? Answer from adjacent checkpoints (every 50-100 steps around 750-1250); w1's lane.
- Sibling notes: seed noise and averaging belong to w1; the effect of caption conditioning on memorisation (random-label finding) to w2; the LoRA-versus-full memorisation evidence to w3.

## Sources
- https://arxiv.org/abs/2505.16959 and https://arxiv.org/pdf/2505.16959 · primary · 2026-12-12 · full text read (pdftotext), scaling law, SD fine-tune setup
- https://arxiv.org/abs/2505.21777 · primary · 2026-12-12 · abstract, associative memory
- https://arxiv.org/abs/2605.06077 · primary · 2026-12-12 · abstract, position paper
- https://arxiv.org/abs/2310.02557 · primary · 2026-12-12 · abstract, generalisation geometry
- https://arxiv.org/abs/2310.02664 · primary · 2026-12-12 · abstract, dataset-size effect
- https://arxiv.org/abs/2212.03860 · primary · 2026-12-12 · abstract, replication
- https://arxiv.org/abs/2201.02177 · primary · 2026-12-12 · abstract, grokking
- https://arxiv.org/abs/2210.01117 · primary · 2026-12-12 · abstract, Omnigrok
- https://arxiv.org/abs/1912.02292 · primary · 2026-12-12 · abstract, double descent
- https://arxiv.org/abs/2405.19931 · primary · 2026-12-12 · abstract, few-shot corruption stage
- https://arxiv.org/abs/2506.20856 · primary · 2026-12-12 · abstract, LoRA memorisation in LLMs
