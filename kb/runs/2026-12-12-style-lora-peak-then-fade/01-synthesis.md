---
question: Why does a style LoRA's effect on out-of-distribution subjects peak at an early or isolated checkpoint and then fade back toward the base model with further training, instead of overfitting and breaking the model, and when does each outcome happen?
run: 2026-12-12-style-lora-peak-then-fade
date: 2026-12-12
retrieved: 2026-12-12
intensity: standard
shape: kb
confidence: well-supported (the code facts and the "no outside theory predicts a one-checkpoint peak" reading); uncertain (which mechanism caused our spike)
supersedes: []
volatile: true
audience: agents
---
# 01 — Synthesis: why a style LoRA peaks and then fades

Sources: 7 lanes (w1-w6 web, l1 musubi-tuner code read locally at commit f8a1b03, 2026-09-27).
Grades follow KB.md: E3 reproducible, E4 reported, E5 talk, G general (borrowed from another
regime); **code** = read line by line in the trainer; **inference** = our reasoning, G until a run
measures it. Our observations are E2.

## Answer

**Confidence: well-supported for the frame, uncertain for the cause of our particular spike.**

The model is not "self-healing". The evidence points to three things acting together.

1. **The LoRA keeps learning the dataset, but in a content-bound form.** Anchor prompts that
   resemble the dataset drift toward its look late in training (E2). That is what diffusion
   "overfitting" looks like on a frozen base: **copying the training distribution on prompts
   that resemble it**, not breaking the model (w4, G; Favero et al.: models generalise first and
   memorise later, with the onset set by dataset size in optimiser steps). With detailed per-image
   captions, the per-image tokens explain most of each image, so a fixed trigger phrase carries
   only a small, shared residual (w2, theory G; one LoRA preprint, E4). Transfer to
   out-of-distribution (OOD) subjects is a weak by-product.
2. **What we see on OOD prompts is a small, noisy adapter delta read through a 7x amplifier.**
   In our reference-correct ComfyUI renders the negative pass runs through a separate
   unconditional DiT with no LoRA. Guidance therefore multiplies the LoRA's change to the
   conditional prediction by about 7 for 18 of 20 steps (code plus arithmetic, l1, w5;
   unmeasured). At batch 1 and constant LR, the adapter wanders (SGD-noise theory, G; the noise
   grows with LR). A high-gain readout turns small wandering into all-or-nothing visibility: one
   checkpoint crosses the threshold and its neighbours 250 steps away do not. LR decay (our
   cosine runs) behaves like averaging and settles at the trajectory's mean, which on OOD
   prompts is plain.
3. **The adapter cannot move far enough to break the model at moderate LR.** It starts at zero
   (B = 0), is rank 32 on a frozen base, and gradient clipping at 1.0 is on by default (code). Its
   reach is bounded by LR × steps × scale, not by training length alone. LLM evidence says LoRA
   "learns less and forgets less", and that it improves with LR until it diverges (Biderman et
   al., G). Breaking needs a high enough LR at scale 1: 4e-4 did it (r07, E2), 2e-4 sat at the
   edge, 1e-4 stayed near base.

**When each outcome happens:**

- **Fade, or plain:** LR at or below the edge (1e-4 to 2e-4 here); any LR decay or averaging; OOD
  prompts; detailed captions.
- **Content-bound copying:** long training; prompts resembling the dataset.
- **Break:** LR above the edge at scale 1 (4e-4 here), rank raised at alpha = rank (more effective
  step), or a full fine-tune, where the reach is not bounded.

r07's "collapse at 2000, distorted but strong at 3000" reads as an excursion of a bounded adapter.
A global bias such as darkness is exactly what a 7x guidance multiplier makes catastrophic. This
is inference only.

**What none of the literature predicts:** a one-checkpoint, 250-step-wide peak. Grokking, double
descent and memorisation transitions act over thousands of steps, in loss or FID, and in the wrong
direction (w4, G). No practitioner report of an isolated spike was found (w6). Until r09 repeats
the step-1000 spike, treat it as noise. A no-warmup Adam transient remains possible: Adam's
second-moment timescale is about 1000 steps at beta2 0.999 (w1, G).

## Mechanisms ranked for our case

| # | Mechanism | Grade of the evidence | Fit to our E2 | Cheapest discriminating test |
|---|---|---|---|---|
| 1 | Noise excursions (batch 1, constant LR) read through reference CFG's ~7x amplification of a conditional-only delta | G (SDE theory: Smith & Le; Malladi) + **code** (CFG path) + inference (the 7x) | **Best.** Explains the isolated r02 spike, the LR dependence (2e-4 spikes, 1e-4 flat) and cosine runs settling plain | Inference only, on r02 750/1000/1250 and a late save: a guidance sweep (1, 3, 7, and 7-then-3) and a LoRA multiplier sweep (0.5-2). Then the r09 reseed with saves every 50-100 steps over 500-1500 |
| 2 | Content-bound learning: caption explaining-away plus memorisation of the dataset look | E4 (FAD preprint) + G (shortcut learning, Favero) | **Good for the fade's direction and for the anchor drift**; does not explain a single-checkpoint peak | A prompt-variant render grid on existing checkpoints (trigger-only OOD / no trigger / OOD plus the dataset's style wording / a held-in caption with and without the trigger), scored as the difference from base at the same seed. Plus nearest-neighbour similarity of anchor renders to the training set per checkpoint (SSCD or DINOv2) |
| 3 | Timestep allocation: little training at the noise levels where coarse style forms | E4 (Style-Friendly sampler) vs E4 (K-LoRA), contested; computed fractions | **Moderate.** Explains weak OOD style overall, not the spike | One training arm: `--timestep_sampling logsnr --logit_mean -6 --logit_std 2` (flag-only). Our default puts 6.2% of draws below log-SNR -6; the paper's sampler puts 50% there |
| 4 | Bounded LoRA reach: low rank, zero init, frozen base, clipping | G (Biderman; Shuttleworth intruder dimensions; rsLoRA) + **code** | **Good for fade-not-break and for the 4e-4 edge** | Offline, minutes: per checkpoint, the norm of `scale·B@A`, its top singular values and the cosine between successive deltas, on r02/r07/r08. Then a multiplier sweep: if the faded save at 1.5x looks like the peak, the fade is magnitude; if not, direction |
| 5 | Early transient: no warmup, Adam second-moment timescale ~1000 steps | G (Ma & Yarats; Adam) | **Possible**: matches step 1000, but r07's event at 2000 does not fit | The r09 reseed: a peak near 1000 again points to a transient; a moved or missing peak points to noise. Then a warmup arm (`--lr_scheduler constant_with_warmup --lr_warmup_steps 1000-2000`) |
| 6 | Grokking, epoch-wise double descent | G | **Poor**: wrong direction or wrong sign, wrong timescale | Drop unless a late gain appears |

## Findings by sub-question

1. **Checkpoint fluctuation and averaging (w1, l1).**
   - No source measures checkpoint-to-checkpoint fluctuation for LoRA or diffusion fine-tuning (G).
   - Averaging helps more at high LR and wide checkpoint spacing, but every result is from
     pre-training or classification fine-tuning: SWA, LAWA, EDM2 post-hoc EMA, model soups (G).
   - musubi has **no in-training EMA** for Ideogram 4 (code). It ships `lora_post_hoc_ema.py`,
     which counts **one file as one EMA step** (code). Its weights, from l1's exact arithmetic on
     the code:
     - default `--beta 0.95` puts 70-86% of the weight on the *oldest* of 4-8 files;
     - in `--sigma_rel` mode the first file gets weight 0;
     - `--sigma_rel` ≥ 0.2887 crashes;
     - no flag gives a plain mean (repeating the first file with `--sigma_rel` 0.28 approximates one);
     - files are ordered by mtime unless `--no_sort` is passed;
     - it averages B and A separately, a valid approximation within one run, not across seeds.
2. **Early transients (w1, l1).** No-warmup Adam is the only transient on a ~10^3-step scale (G).
   Catapult acts earlier, and edge-of-stability needs large batches. In musubi, warmup with
   `--lr_scheduler constant` raises an error; it needs `constant_with_warmup` (code).
3. **Captions (w2).**
   - A trigger entangles with the descriptive words it co-occurs with (FAD, arXiv 2603.27199;
     LoRA, about 50 images, 1,500 steps, characters; E4). This agrees with our "full captions
     leak, terse bind".
   - No study tracks a trigger's effect across checkpoints. Explaining-away predicts a plateau and
     leakage, not a fade on its own (G).
   - Practice is contested: BFL's guide says to leave style words out of captions (E4); a kohya
     commenter favours detailed captions (E5).
   - musubi has no caption dropout of any kind (code, a grep across the repo).
4. **LoRA capacity (w3, l1).**
   - Scale = alpha/rank (code). Rank 64/alpha 64 has the same scale as 32/32 but more components,
     so it takes a larger effective step (rsLoRA reasoning, G).
   - A step-matched rank arm is rank 64 with alpha about 32-45.
   - LoRA+ (`loraplus_lr_ratio`), rank and module dropout, and a norm cap
     (`--scale_weight_norms`) are flags (code). There is no rsLoRA.
5. **Non-monotonic dynamics (w4).**
   - Memorisation onset ∝ dataset size, counted in steps; the optimiser shifts it only by a
     constant factor (Favero et al.; iDDPM and a full SD2.1 fine-tune, 8,192 images; G). The
     verifier confirmed "∝ dataset size" from the abstract; the steps-not-epochs wording is from
     the lane's PDF read.
   - It predicts generalisation, then copying: a match for the anchor drift, no account of the peak.
   - A few-shot fine-tuning "corruption stage" (arXiv 2405.19931) has the shape degrade-then-
     recover and was seen at abstract level only.
6. **Timesteps, CFG, prior (w5, l1).**
   - musubi's `ideogram4_shift` is t = sigmoid(0.693 + 1.5z) at 1024 px. Its std is hard-coded:
     `--sigmoid_scale` and `--discrete_flow_shift` have no effect on it (code).
   - Of its draws, 67.8% are at t > 0.5 and 6.2% at log-SNR < -6 (computed; the verifier checked
     the 67.8%).
   - `logsnr`, `--min/max_timestep` with `--preserve_distribution_shape`, and
     `--num_timestep_buckets` are all selectable. Loss weighting is rejected (code).
   - The camps disagree on where style forms. Style-Friendly says high noise (the first 10% of
     steps); K-LoRA says late texture. Our reconciliation (inference): palette, composition and
     brush scale form at high noise, fine texture at low noise.
   - A flat loss of ~0.78 is expected and carries no information. The cheap informative metric is
     a fixed-noise, fixed-sigma held-out loss, LoRA on minus LoRA off (G, design only).
7. **When models break (w3, w6).**
   - No controlled LR or rank threshold study for DiT or flow LoRA was found; our thresholds are
     new data (E2).
   - LLM LoRA improves with LR until it diverges, and its best LR is ~10x the full-fine-tune LR
     (Biderman, verified; G).
   - The nearest practitioner result: a FLUX.2 klein style LoRA (27 images) was best at 1500 of
     3000 steps, and later saves drifted toward the base's realism (E4, single run). That is a
     slow drift, not a spike.
   - Seed variance has hard numbers only from BERT fine-tuning: std 0.06-0.10 on small sets, with
     init and data order contributing about equally (Dodge et al., G).

## Cross-lane work

- **The amplifier (w5 theory × l1 code).**
  - With guided output u + w(c − u) and a LoRA only in c, the guided change is w·δ.
  - Reference renders use w = 7 for 18 of 20 steps, then 3.
  - musubi's default trainer samples run the negative through the LoRA'd DiT, so a
    prompt-independent shift enters at about 1x. They also render at **256×256** unless each
    prompt sets the size (code).
  - So trainer samples and reference renders can disagree about whether a spike exists. That
    makes our reference-only judging the right call. It also means the visible effect has about
    7x gain, which makes small weight changes look like on/off switches. Inference, unmeasured.
- **Cosine decay behaves like averaging (w1 × E2).** SWA's premise is that constant-LR iterates
  wander around a mean, and that decay or averaging reaches it. Our cosine runs settle plain.
  So the mean on OOD prompts is plain, and **EMA or checkpoint averaging is expected to give
  plain output, not stable style**. Averaging is a diagnostic here, not a fix.
- **Overfitting on a frozen base is copying, not breaking (w4 × w3 × E2).**
  - Favero: generalise first, then copy.
  - Biderman: LoRA forgets less.
  - Our data: anchor drift late, and no break at 1e-4 to 10,000 steps.

  Together they answer the operator's expectation: long training on a small set breaks a model
  when the update can reach far (full fine-tune, or a high LR at scale 1). A rank-32 LoRA at
  moderate LR shows its overfitting as dataset-look copying on similar prompts.
- **The reseed confounds everything (l1 × w6).** One `--seed` sets LoRA init, data order,
  timesteps and noise together (code). Dodge et al. found init and data order contribute about
  equally to fine-tuning variance (G). One reseed can tell whether the spike is luck. It cannot
  tell which of those streams made it.
- **Exposure (run 2026-12-08 × w3).** r02's spike at step 1000 has an exposure index of
  ≈ 0.9e-3, below every published recipe. So the spike is not "more dose"; that fits mechanism 1.

## Contradictions

- **Where style lives in the noise schedule:** Style-Friendly (high noise) vs K-LoRA (late, low
  noise). Both are qualitative E4. Unresolved; the r10 timestep arm would test it on our model.
- **Caption detail:** BFL (E4) and FAD (E4) favour leaving style words out, against one kohya
  commenter (E5). We side with terse captions on our own E2 and the E4 sources.
- **w3 vs l1 on LoRA+:** w3 could not find it, l1 found it in code. l1 wins (verbatim read).
- **w1/w5 vs l1 on flags:** `--sigmoid_scale` and `--discrete_flow_shift` do not reach
  `ideogram4_shift` (l1, code).

## Negative results

- No measured checkpoint-to-checkpoint or seed-to-seed variance for a diffusion LoRA.
- No study of EMA or checkpoint averaging on a diffusion LoRA. One E5 anecdote says EMA lagged on
  tiny datasets.
- No controlled LR or rank collapse threshold for a DiT or flow LoRA.
- No study tracking a trigger's effect across checkpoints, or comparing dense with sparse captions
  for style binding.
- No measurement of CFG amplification of a conditional-only adapter.
- No practitioner report of an isolated one-checkpoint style spike (Reddit, Civitai and Medium
  were unreachable).

## Implications for r09/r10, ranked

1. **Run the no-training tests first, on existing r02/r07/r08 checkpoints.**
   - The guidance and multiplier sweeps (mechanism 1).
   - The adapter norm and spectrum (mechanism 4).
   - The prompt-variant grid and the anchor nearest-neighbour similarity (mechanism 2).

   They cost renders and minutes, and together they split noise, magnitude, direction and
   caption-binding. *Wrong if* ComfyUI's merged LoRA does not respond to the multiplier as the
   hook does; check one save in musubi's generator with `--unconditional_dit`.
2. **r09 = the r02 recipe with a new seed.**
   - Save every 50-100 steps over 500-1500, then every 250.
   - Set `weight_decay` explicitly; musubi passes none, so bitsandbytes' unpinned default
     applies.
   - Render on reference ComfyUI at fixed seeds.

   Reading: a peak near 1000 again points to a transient or a real effect. A peak elsewhere, or
   none, means noise. *Wrong if* one reseed is too few; budget a second seed.
3. **Treat single-checkpoint spikes as noise when reading sweeps.** Require the effect on at least
   two adjacent checkpoints and two seeds, judged under reference CFG and at a lower guidance.
   *Wrong if* r09 repeats the peak at the same step.
4. **Use averaging as a diagnostic, not a fix.** If `lora_post_hoc_ema.py` is used, pass
   `--no_sort` and avoid the defaults (see sub-question 1). Expected result: plain. *Wrong if* the
   average of 750-1250 shows the style, which would make the spike real but narrow.
5. **r10 candidates, one variable each, after the above:**
   - the style-friendly timestep arm (`logsnr`, mean -6, std 2; flag-only);
   - a warmup arm (`constant_with_warmup`, 1000-2000 steps);
   - terse captions with the style fields dropped part of the time (needs a patch, since musubi
     has no caption dropout);
   - rank 64 at alpha 32-45, **not** alpha 64.

   Do not raise the LR past 2e-4 at scale 1. *Wrong if* the inference tests show the fade is pure
   magnitude, in which case a norm-preserving change (multiplier at inference, or
   `--scale_weight_norms`) is the cheaper lever.

## Open questions

- Is our LoRA's shift mostly prompt-independent? One render of a single save through both CFG
  paths at the same seed would answer it.
- What is bitsandbytes' `AdamW8bit` default weight decay on the training host? A one-line
  `inspect.signature` check there.
- Does the per-sigma held-out loss (LoRA on minus off) track the visual peak? Needs a small eval
  script.

## Verification

Verifier pass 1: gate **PASS**. Counts are the sheet check's TALLY: 14 sampled, 7 supported,
1 partial, 0 contradicted, 0 not found, 6 unreachable (demoted 6). The 6 demotions are
`opened-elsewhere` sheet defects: rows 1-5 and 11 name the local trainer clone by short name in
the Source cell. The verifier's own verdicts on those rows were SUPPORTED, and their code
excerpts match l1. The PARTIAL is Favero's steps-not-epochs wording (abstract only on the
verifier's side).

| Axis | Mandatory | Score |
|---|---|---|
| 1 Coverage | yes | 2 |
| 2 Grounding | yes | 2 |
| 3 Citation fidelity | yes | 2 |
| 4 Source quality | yes | 1 |
| 5 Recency | yes | 2 |
| 6 Triangulation | no | 1 |
| 7 Disagreement handling | no | 2 |
| 8 Calibration | yes | 2 |
| 9 Implicit requirements | yes | 2 |
| 10 Synthesis | yes | n/a (not in sample scope) |
| 11 Actionability | no | 2 |
| 12 Efficiency | no | n/a |
| S1 Primary paper read | yes | 1 |
| S2 Regime match | yes | 2 |
| S3 Evidence grade | yes | 2 |
| S4 Prediction and test | yes | 2 |
| S5 Effect size | no | 2 |
| S6 Trainer behaviour from code | yes | 2 |

Security check: clean; scanner 0 hold, 0 flag.
