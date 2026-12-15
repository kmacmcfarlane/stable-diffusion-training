---
question: Would EMA of LoRA weights and biasing training timesteps toward style-forming noise levels improve an Ideogram 4 style LoRA trained with musubi-tuner, and how is each done there?
run: 2026-12-15-ema-timestep-bias
date: 2026-12-15
retrieved: 2026-12-15
intensity: standard
shape: kb
confidence: well-supported (musubi code facts; "no EMA in the next plan"); contested (which noise levels carry style, so whether the timestep arm helps)
supersedes: []
volatile: true
audience: agents
---
# 01 — Synthesis: EMA and timestep bias for an Ideogram 4 style LoRA

Sources: 2 lanes (e1 EMA, e2 timestep bias), 43 source entries (sources.md), code read on the `main` branches
of musubi-tuner, ai-toolkit, SimpleTuner, OneTrainer and sd-scripts on 2026-12-15. Grades follow
KB.md: E3 reproducible (code, configs), E4 reported, E5 talk, G general (borrowed from another
regime). **computed** = arithmetic from a stated formula (reproducible; script in the sidecar).
Our own measurement is E2.

## Answer

**Confidence: well-supported for "no EMA in the next plan"; contested for the timestep arm,
which is still the one worth running.**

1. **Do not add EMA to the next plan.**
   - musubi-tuner has no in-training EMA that works. The only EMA code is a Flux.2 Self-Flow
     teacher stub that raises `NotImplementedError` [E3].
   - No outside source shows EMA or checkpoint averaging improving a diffusion style LoRA. Every
     recommendation (musubi docs, sd-scripts, ai-toolkit, SimpleTuner) is an expectation without
     a result [E3 for the texts, E5 for the advice; absence found by several searches].
   - Our own check settles the usual case. Post-hoc EMA (0.99 per step over 50-step saves) at
     r14's last LR minimum (step 1650) moved the weights by **0.21% relative L2** from the raw
     save [E2]. At an LR minimum the annealed tail has already averaged.
   - Post-hoc averaging stays a free diagnostic for two other cases: a pick taken mid-cycle at
     high LR, and a plain mean of the low-LR ends of several cycles [G].
2. **Add one timestep arm:** `--timestep_sampling logsnr --logit_mean -6 --logit_std 3`, against
   the default `ideogram4_shift` control, with everything else equal.
   - It is the only timestep lever with a shown outcome: Style-Friendly, FLUX rank-32 LoRAs, DINO
     style similarity 0.373 → 0.478 [E4].
   - That outcome comes from 300-step, single-reference runs. The direction is contested in the
     literature, and nothing has been tested on Ideogram 4 [E4 + absence].
   - Before training, run a free check: render one finished checkpoint with the LoRA gated to the
     high-noise part of the schedule or to the low-noise part. If the high-noise gate carries the
     style, run the arm. If the low-noise gate does, drop it [G, design].
3. **Neither lever has evidence for identity drift in portraits, murky CFG-1 output, title-text
   damage or over-fitting to one look** [absence]. Both address something else: EMA addresses
   checkpoint-to-checkpoint noise [G], and timestep bias addresses which noise band the LoRA
   learns [E4].

## Cross-lane computation

**Decay units: the trainer counts steps, the musubi script counts files.** At 50-step saves, a
per-step decay d equals d^50 per file [computed]:

| per-step d | per-file beta (50-step saves) | window | used by |
|---|---|---|---|
| 0.99 | 0.605 | ~100 steps ≈ 2 saves | the ai-toolkit how-to; our E2 check |
| 0.9955 | 0.80 | ~250 steps ≈ 5 saves | e1's suggested short window |
| 0.998 | 0.905 | ~500 steps ≈ 10 saves | |
| 0.999 | 0.951 | ~1000 steps ≈ 20 saves | ai-toolkit and OneTrainer config default; ≈ musubi's `--beta 0.95` |

What follows from the table [computed + G]:

- A 0.99-per-step EMA barely averages 50-step saves. The how-to's value is mild and close to
  harmless.
- 0.999 without warm-up (ai-toolkit) keeps 0.999^2000 = 13.5% of the zero-delta initial LoRA after
  2000 steps and lags the raw weights by about 1000 steps. That is too long for 1650-2050-step runs.
- musubi's default `--beta 0.95` over 40 files is the same ~1000-step window and keeps 13.5% on the
  first file.

**The size of our E2 result.** 0.21% relative L2 is a change in the LoRA tensors (A and B), not a
rendered difference.

- Guidance multiplies the LoRA's whole effect by about 7 under asymmetric CFG (KB, inference). A
  0.21% change in the LoRA is therefore about 0.2% of its visible effect, not 7 × 0.2% [G, inference].
- For scale, one custom-node README measured a 4.0% gap between merging and hooking the same LoRA
  on the FP8 DiT (method not stated) [E4]. The EMA change sits well below the noise floor of
  ComfyUI's own LoRA path.
- This agrees with the pre-training preprint's variability numbers. There, checkpoint variance at
  constant LR is about 7, cosine-decayed about 7e-4, and EMA after decay gives a further ~6x [E4,
  regime pre-training; the decayed-LR figures were not in the part the verifier read].

**Timestep densities, all as log-SNR λ, with t = sigmoid(−λ/2)** [computed from the musubi code, E3,
and the paper's settings, E4]:

| sampler | λ distribution | P(λ < −6) | P(λ > 0) | median t |
|---|---|---|---|---|
| `ideogram4_shift`, 1024² | N(−1.39, 3²) | 6.2% | 32.2% | 0.67 |
| `ideogram4_shift`, 1456² (ours) | N(−2.09, 3²) | 9.6% | 24.3% | 0.74 |
| SD3/FLUX sampler (the paper's baseline) | N(−2.2, 2²) | 2.9% | 13.6% | 0.75 |
| `logsnr` −4 / 3 (milder) | N(−4, 3²) | 25.2% | 9.1% | 0.88 |
| `logsnr` −6 / 3 (Style-Friendly, FLUX) | N(−6, 3²) | 50% | 2.3% | 0.95 |
| `logsnr` −6 / 2 (Style-Friendly, SD3.5) | N(−6, 2²) | 50% | 0.1% | 0.95 |

What follows from the table:

- Ideogram 4's default at our bucket has the same centre as the baseline the paper beat, and is
  already wider (std 3 against 2). So part of the paper's gain, including its σ 3 > σ 2 result, is
  already in our default. The arm is a pure mean shift of about −3.9 in λ [computed].
- `logsnr` ignores resolution, so every bucket gets the same density, while the default gives
  smaller buckets less noise [E3].
- If the trainer's t clamp is missing on the `logsnr` path (not seen), it would matter for only
  0.003% of draws at −6/3 [computed].

**Save storage.** At rank 32 a LoRA file is 341 MB (KB, measured). 40 saves at 50-step spacing
take 13.6 GB, and denser 25-step saves would take 27 GB. Since averaging at an LR minimum does
nothing (E2), there is no case for denser saves [computed + E2].

## Converging principles

- **LR decay already does what EMA does.** EDM2's optimal-EMA analysis, the constant-vs-cosine
  preprint, SWA theory and our 0.21% all point the same way. Averaging matters when the trajectory
  still wanders (constant or high LR) and adds little at an annealed minimum [E4 pre-training + G + E2].
- **The best EMA length depends on guidance.** EDM2 finds a very short EMA best at low guidance
  [E4, pre-training]. With judging at CFG 7→3, any average should be short (5-10 saves) and judged
  at both guidance levels [G].
- **Across hard restarts, averaging two cycles is a different operation from averaging one tail.**
  A plain mean of cycle-end snapshots is SWA or snapshot-ensemble logic, not EMA [G]. musubi
  averages A and B separately, which is exact only when the factors move little. The error is
  largest across a restart [E3 behaviour, inference for size].
- **The sampling density is the only timestep lever in musubi for Ideogram 4.** The trainer
  rejects loss weighting and has no content/style switch [E3].
- **"Style" is not one thing in this literature.** Global colour, lighting and layout form at high
  noise, while texture and brushwork form at low noise. The papers disagree because they measure
  different parts of style [G, reading of E4 sources].

## Contradictions

**1. Style-Friendly (style at high noise) vs low-noise claims vs T-LoRA.**

- Style-Friendly measures style as global colour, illumination and layout, and finds it "emerges"
  early, at high noise. Shifting training to λ ≈ N(−6, 3²) raised DINO 0.373 → 0.478 (FLUX) and
  won a human study 56% to 35% [E4]. Its DINO metric rewards similarity to the reference, so it
  also rewards copying.
- SPAST cites earlier work for a three-stage view in which low noise "primarily impacts style
  patterns" [E4, secondhand], and CRAFT-LoRA gates a style LoRA to mid-late steps [E4, search
  summary only]. Both mean texture and rendering.
- T-LoRA trains SDXL on fixed ranges. t 800-1000 overfits fastest, memorising poses and
  backgrounds, yet is needed for shape [E4, qualitative, single image].

**What I believe.** The fade we see on new subjects is mostly a failure to carry global look
(palette, lighting, overall rendering) to unseen subjects. That is the part Style-Friendly locates
at high noise, so a high-noise arm is the better bet [G + E2 context]. T-LoRA's warning is real for
a set with repeated compositions: the arm's main risk is copying layout or backgrounds [E4]. I hold
this at low confidence. No source covers a many-image set, about 2000 steps, or Ideogram 4.

**What would settle it:**

- The free step-gated render on an existing checkpoint (LoRA active only where t > ~0.8, against
  only where t < ~0.8; full LoRA as the reference). It shows where our LoRA's style lives,
  without training [G, design; ComfyUI wiring not tried].
- The A/B arm itself, judged per the rules in peak-then-fade.

**2. ai-toolkit's "style = favour later timesteps" vs the paper.**

- In ai-toolkit's code, `content_or_style: style` draws index (1 − u³)·N. The flow-match scheduler
  orders timesteps descending, with index 0 at pure noise, so under `timestep_type: linear`
  (the how-to's setting) "style" means **low noise** [E3]. The direction under the default
  `sigmoid` type was not checked.
- The code comment says the rule "is from diffusers training code" [E3]. A likely origin is an
  index convention: in DDPM-style code a "later" timestep can mean higher t, which is more noise,
  and ai-toolkit's descending index array flips that [G, hypothesis, unverified].
- I believe the code over the label. ai-toolkit "style" is a low-noise bias, the opposite of
  Style-Friendly, and no comparison exists for either setting [E3 + absence]. The how-to's advice
  to "lean to style if content bleeds" has no evidence behind it [E5].
- To settle it, draw 10k timesteps from ai-toolkit's sampler under `linear` and `sigmoid` (a few
  lines, no GPU), and read the diffusers help text the comment points to.

## Negative results

- **No shown EMA or averaging outcome for any diffusion or flow style LoRA.** Searched in two runs
  (2026-12-12 and 2026-12-15), with community phrasing included. One Qwen-Image LoRA author
  planned to merge checkpoints but posted no result [E5, snippet only]. This is absence, not
  proof: Discord and Civitai content is not indexed.
- **The measured EMA gains are from other regimes.** Diffusion pre-training (EDM2; the constant-LR
  preprint) and LoRA RL post-training (DiffusionART, where EMA stabilises a feedback loop that
  supervised training lacks) [E4, G for us]. A small-BERT LoRA study found EMA hurt in short runs
  [E4 via snippet, LLM, G].
- **No source shows either lever affecting identity drift, text rendering or CFG-1 murk** [absence].
  Style-Friendly's own text-alignment score dipped slightly (CLIP-T 0.350 → 0.343, FLUX) and it
  dropped small object details [E4].
- **No published side-by-side exists for ai-toolkit `content_or_style`** [absence].

## Implications for the next plan (ranked)

1. **Add the high-noise timestep arm, after the free step-gated check.**
   - Arm B: `--timestep_sampling logsnr --logit_mean -6 --logit_std 3`.
   - Control A: the default `ideogram4_shift`.
   - Keep the same data, LR, cosine-with-restarts schedule, 1456 buckets and 50-step saves.
   - Do not pass `--weighting_scheme`, which errors, or `--sigmoid_scale`/`--discrete_flow_shift`,
     which are ignored [E3].
   - Confirm if transfer-prompt style is at least as strong at an earlier step, with portrait
     identity, title text and anchor similarity no worse at matched steps. Judge in ComfyUI at
     CFG 7→3 on two adjacent checkpoints.
   - Same-seed reruns do not reproduce in musubi [E2], so a positive result needs a second seed
     before it counts (peak-then-fade rule).
   - Kill if composition or backgrounds copy from training images, or text or identity get worse.
   - *Wrong if:* the step-gated render shows the style carried by the low-noise steps (then bias
     the other way, or not at all). Also wrong if Style-Friendly's single-image, 300-step effect
     does not transfer to a 225-image, ~2000-step run.
   - Fallback if −6 copies layout: `--logit_mean -4 --logit_std 3`.
2. **No in-training EMA, and no post-hoc EMA by default at the final LR minimum** [E3 + E2].
   - *Wrong if* the operator's pick is a mid-cycle, high-LR save whose average differs by
     several percent and renders better, or if a cycle-end mean beats the last cycle in a blind
     review.
   - Screen first with the same weight-space metric (relative L2 against the raw save): under
     ~1% means skip the render [G threshold, set by the 4% merge gap above].
3. **If averaging is tried, use short windows and explicit order.**
   - `--no_sort` with files listed oldest first, and only the stretch wanted.
   - `--beta 0.8`, a ~5-save window, or `--sigma_rel ~0.1` over the run.
   - A plain mean, not `--beta`, for 2-4 cycle-end snapshots.
   - Judge at CFG 7 and at CFG 3 [E3 traps + E4/G length].
   - *Wrong if* EDM2's dependence on guidance does not carry over to LoRAs (shown only in
     pre-training).
4. **Do not port ai-toolkit `style` as "the style setting".** It is a low-noise bias [E3].
   *Wrong if* the step-gated render shows our style lives at low noise. Then
   `--min_timestep/--max_timestep` with `--preserve_distribution_shape` is the musubi
   equivalent [E3].
5. **When reading outside configs, convert EMA decays to our save spacing.** 0.99 per step is
   about 2 saves and harmless. ai-toolkit's 0.999 default with no warm-up lags about 1000 steps and
   keeps 13.5% of the initial LoRA over 2000 steps [E3 + computed]. ai-toolkit's example config
   says EMA "will smooth out learning, but could slow it down. Recommended to leave on" [E5].
   *Wrong if* ai-toolkit gains a warm-up for LoRA EMA (not exposed in config on 2026-12-15).

## Open questions

- In the step-gated render, where does our LoRA's style live? (Free; settles contradiction 1
  for us.)
- At a mid-cycle, high-LR save, how far does post-hoc EMA move the weights? (Free; one
  script run.)
- Does Style-Friendly's effect transfer to a many-image art set at about 2000 steps, and does it
  change identity or text at all? (The arm.)
- What direction does ai-toolkit's `style` take under the `sigmoid` timestep type, and where does
  the "favour later timesteps" comment come from?
- For averages that span a restart, how large is the error from averaging A and B separately
  rather than ΔW? (A 20-line offline comparison.)
- Has musubi's Self-Flow EMA (PR #913) merged? Does the `logsnr` path apply the t clamp? Does the
  Ideogram 4 trainer support fp32 saves for averaging?

## Verification

Verifier pass 1: gate **PASS**. Counts are the checked TALLY: **15 sampled, 13 supported,
2 partial, 0 contradicted, 0 not found, 0 unreachable**. Security check clean: scanner 0 hold,
1 flag, judged benign (a ranked recommendation, not an authority claim).

The two PARTIALs, and how this synthesis handles them:

- The pre-training EMA preprint's cosine-decay variability figures (7.4e-4, 1.2e-4) were not in
  the part the verifier read. The synthesis does not rest on them: our own 0.21% (E2) carries the
  "LR decay already averages" point.
- The ai-toolkit config comment was quoted without its "Recommended to leave on" half. Restored
  above, graded E5.

| Axis | Mandatory | Score |
|---|---|---|
| Sourced, dated claims | yes | 2 |
| Primary over secondary, grades E3-E5/G | yes | 2 |
| Evidence on diffusion/flow LoRAs, not LLMs | yes | 2 |
| Outcome shown, not just config | yes | 2 |
| Applicable to musubi + Ideogram 4 | yes | 2 |

Verifier follow-ups not done here:

- ai-toolkit's direction under the `sigmoid` type.
- SPAST, CRAFT-LoRA and the SimpleTuner claims, which were not sampled.
- Running the `sigma_rel` crash once. The computed threshold is just above 1/(2√3) ≈ 0.28868:
  0.2886 still yields a root, 0.28868 does not.
