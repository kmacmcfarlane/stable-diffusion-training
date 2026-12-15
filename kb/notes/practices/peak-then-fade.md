---
question: Why does a style LoRA's effect on new subjects peak at an early or isolated checkpoint and then fade toward the base model, instead of overfitting and breaking it, and when does training break a model?
run: 2026-12-12-style-lora-peak-then-fade
date: 2026-12-12
retrieved: 2026-12-12
intensity: standard
shape: kb
confidence: well-supported (frame and trainer facts); uncertain (the cause of any one spike)
supersedes: []
volatile: true
audience: agents
---
# Peak then fade: why a style LoRA "self-heals", and when training breaks a model

**TL;DR:** a LoRA on a frozen base does not heal; it keeps learning, but what it learns is tied
to dataset-like content. Its overfitting shows as **copying the dataset look on prompts that
resemble the training set**, not as a broken model [E2 + G]. On new (out-of-distribution) subjects
the visible effect is a small, noisy adapter change. Under true asymmetric CFG (the base
unconditional model, no LoRA on the negative pass) guidance multiplies it by the guidance scale,
about 7x on Ideogram 4 [code + inference]. So batch-1, constant-LR wandering shows up as
all-or-nothing spikes at single checkpoints. LR decay and averaging settle at the trajectory's
mean, which can be plain [G + E2]. A model breaks when the update can reach far: a full fine-tune,
an LR above the edge at LoRA scale 1, or rank raised at alpha = rank [E2 + G]. No outside theory
predicts a one-checkpoint peak (grokking, double descent and memorisation transitions are all
slow), so **treat a lone spike as noise until a reseed repeats it** [G].
Evidence: [run 2026-12-12](../../runs/2026-12-12-style-lora-peak-then-fade/01-synthesis.md).

## Fade, copy or break: which happens when

| Outcome | Shows as | When | Grade |
|---|---|---|---|
| Fade / plain | transfer prompts drift back to base; images stay coherent | LR at or below the edge; any LR decay or averaging; detailed per-image captions | E2 (Ideogram 4: 1e-4 to 10k steps near base; cosine runs plain) + G |
| Content-bound copying | prompts resembling the dataset take on its look late in training | long training on a small set; no prior-preservation term | E2 (anchor drift) + G (diffusion models generalise first and memorise later, onset ∝ dataset size in steps; Favero et al., full models) |
| Excursion | one or two checkpoints strong, distorted or collapsed, neighbours recover | high LR at batch 1 | E2 (Ideogram 4 at 4e-4: dark at 2000, strong but distorted at 3000) |
| Break | colour/exposure collapse, artefacts, subject class lost, persisting | LR above the edge at scale 1; full fine-tune past its narrow band | E2 (here 4e-4); E1-E2 for Qwen-Image full FT ([LR note](learning-rate-and-schedules.md)); G (LLM LoRA improves with LR until it diverges, Biderman et al.) |

Why a LoRA resists breaking [G + code]: it starts exactly at the base (B = 0). It is low-rank on
frozen weights, and gradient clipping is usually on (musubi: 1.0). Its reach is LR × steps ×
scale, not training length alone. LLM work finds LoRA "learns less and forgets less" than full
fine-tuning [G, Llama-2-7B].

## Candidate mechanisms and their tests

Ranked by fit to our Ideogram 4 observations. Each test is cheap; the first four need no training.

1. **Noise excursions through a high-gain readout** [G theory + code].
   - Prediction: a reseed moves the peak or loses it; a lower LR or a larger effective batch
     calms it; decay or averaging gives plain output.
   - Test: on the spike save and its neighbours, sweep guidance (1, 3, 7) and the LoRA
     multiplier (0.5-2). Then reseed with saves every 50-100 steps around the peak.
2. **Content-bound learning: caption explaining-away** [E4 preprint + G].
   - A trigger entangles with its co-occurring caption words, so detailed captions leave it a
     small residual.
   - Prediction: style survives in prompts that reuse the dataset's style wording but fades for
     the trigger alone; anchors copy the dataset.
   - Test: a prompt-variant grid (trigger only / none / dataset style wording / held-in caption
     with and without the trigger), scored as the difference from base at fixed seeds. Plus the
     nearest-neighbour similarity of anchor renders to the training set per checkpoint.
3. **Too little training at style-forming noise levels** [E4, contested].
   - Style-Friendly (FLUX/SD3.5 LoRAs, 300 steps, one reference image) finds global style (colour,
     lighting, layout) forms at high noise; training at log-SNR ≈ N(-6, 3²) raised DINO style
     similarity 0.373 → 0.478 on FLUX (σ 2 is its SD3.5 setting) [E4]. Others put texture and
     brushwork at low noise [E4, secondhand], and T-LoRA finds the noisiest steps memorise poses
     and backgrounds [E4, SDXL, one image]. The papers mean different parts of "style".
   - ai-toolkit's `content_or_style: style` is a **low**-noise bias under `linear` timesteps, the
     opposite of Style-Friendly [E3].
   - Ideogram 4's default at a 1456 px bucket is already log-SNR ≈ N(-2.1, 3²), as wide as the
     paper's best setting, so the arm is a mean shift of about -4 [computed].
   - Test, free first: render one checkpoint with the LoRA active only at high noise (t > ~0.8)
     and only at low noise; whichever carries the style sets the direction [G, design]. Then one
     training arm (flags: [ideogram-4](../models/ideogram-4.md#musubi-tuner)).
   - Nothing shows timestep bias changing identity drift or text [absence].
4. **Bounded reach (fade is magnitude or direction?)** [G + code].
   - Test: per checkpoint, the norm and top singular values of `scale·B@A` and the cosine between
     successive deltas. Then a multiplier sweep: if the faded save at 1.5x looks like the peak, the
     fade is magnitude.
5. **No-warmup Adam transient** [G].
   - Adam's second-moment timescale is about 1000 steps at beta2 0.999; a warmup of
     2/(1-beta2) is suggested.
   - Prediction: a reseed peaks at the same step again; warmup removes the peak.
6. **Grokking / double descent** [G]: the wrong direction and timescale; drop them unless a late
   gain appears.

## Rules for reading sweeps and designing the next run

- **A spike counts only if it repeats**: on at least two adjacent checkpoints and two seeds,
  judged in the real inference tool, at the normal and a lower guidance. [G; adopted]
- **Averaging and EMA are diagnostics, not fixes**, when decayed runs already settle plain: the
  mean of a wandering trajectory is what they return. [G + E2]
  - At an LR minimum the annealed tail has already averaged: post-hoc EMA (0.99 per step,
    50-step saves) at a run's last cosine minimum moved the weights 0.21% (relative L2) from the
    raw save [E2, r14]. Average only a high-LR mid-cycle pick, or the low-LR ends of several
    cycles as a plain mean (SWA-style) [G].
  - No outside source shows EMA or averaging improving a diffusion style LoRA. The measured gains
    come from pre-training at constant LR (EDM2, a 2026 preprint) and from LoRA RL stability [G].
    Nothing shows averaging fixing identity drift, CFG-1 murk or over-fitting to one look [absence].
  - Convert decays before comparing: a per-step d is d^50 per 50-step save. 0.99 per step is a
    window of about 2 saves; 0.999 is about 20 saves and, with no warm-up, keeps 13.5% of the
    initial LoRA after 2000 steps [computed].
- **Hold one variable per arm**, and remember one trainer seed usually drives init, data order,
  timesteps and noise together (musubi: code), so a reseed cannot say which stream mattered. [code]
- **Raise rank only with alpha lowered** (scale = alpha/rank; rank 64/alpha 64 steps larger than
  32/32). Use alpha ≈ 32-45 at rank 64 for a matched step. [code + G]
- **Do not read a flat training loss.** The flow-matching loss is dominated by irreducible noise.
  Use a fixed-noise, fixed-sigma held-out loss, LoRA on minus off, if a number is wanted.
  [G, design only]

Model-specific flags and pitfalls (post-hoc EMA script weights, warmup scheduler, timestep
options): [ideogram-4](../models/ideogram-4.md#musubi-tuner). Sampling rules:
[evaluating-runs](evaluating-runs.md).

## Open

- No outside measurement of checkpoint-to-checkpoint or seed variance for any diffusion LoRA; the
  only numbers are BERT fine-tuning (std 0.06-0.10 on small sets; G).
- No shown outcome of EMA or of timestep bias on a many-image style LoRA; Style-Friendly's
  single-image, 300-step result is the closest [E4].
- No controlled LR/rank collapse threshold for DiT or flow LoRAs; ours (Ideogram 4: 1e-4 near
  base, 2e-4 edge, 4e-4 breaks) are the only data [E2].

## History

- 2026-12-12: created from [run 2026-12-12-style-lora-peak-then-fade](../../runs/2026-12-12-style-lora-peak-then-fade/01-synthesis.md)
  (7 lanes, verifier PASS) and our Ideogram 4 runs r02, r07 and r08 (E2).
- 2026-12-15: mechanism 3 corrected (Style-Friendly's FLUX setting is σ 3, not 2) and extended
  (the direction conflict, ai-toolkit's low-noise "style", a free step-gated test); averaging rule
  extended with r14's post-hoc EMA at an LR minimum (0.21%, E2) and decay conversion
  ([run 2026-12-15-ema-timestep-bias](../../runs/2026-12-15-ema-timestep-bias/01-synthesis.md)).
