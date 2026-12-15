---
question: How do we tell whether a training run is undertrained or overbaked, and how should checkpoints be sampled and chosen?
run: 2026-12-07-small-dataset-training-sources
date: 2026-12-07
retrieved: 2026-12-07
intensity: standard
shape: kb
confidence: well-supported
supersedes: []
volatile: false
audience: agents
---
# Evaluating runs

**TL;DR:** sample every checkpoint at **CFG 1 and at the normal CFG (2-3)**, with fixed seeds,
the same sampler settings, and a **step-0 baseline**. Choose the **earliest checkpoint where the
normal CFG shows the style clearly and CFG 1 still draws the right subject**. CFG 1 shows prior
damage long before CFG 3 does: in the operator's runs, CFG 3 looked "awesome" at checkpoints
where CFG 1 had already turned the subject into swirls [observed].

## Why CFG 1

- At CFG 1 the model's own prediction runs without guidance pushing it toward the prompt. Damage
  to the prior (texture noise, broken anatomy, lost subject) shows there first. CFG 2-3 can
  "pull it back together" and hide the damage. [observed]
- Healthy: CFG 1 coherent (maybe looser than base), and CFG 2-3 *improves* the image.
  Past the window: CFG 2-3 *rescues* a collapsing CFG 1. [advice; the operator's working rule]
- Stop rule: CFG 1 loses the subject class (a human is no longer a human) across several seeds,
  not on one bad seed. [observed + advice]
- Method-specific: when the adapter changes only the conditional branch (some LoRA trainers), CFG 1
  shows the adapted conditional pass alone, and CFG > 1 amplifies the difference from the base
  unconditional pass. The CFG 1 vs CFG 3 pattern may then differ from a full finetune. Confirm on
  the first run. [inference] musubi-tuner's Ideogram 4 LoRA is such a case; its generator needs a
  guidance-1 preset for CFG 1 ([ideogram-4](../models/ideogram-4.md)). [observed]

## Sample harness

- **Fixed seeds**, 2-4 per prompt; no negative prompt while diagnosing; the same steps, sampler and
  resolution. [advice; adopted]
- **Step 0**: sample before training (musubi `sample_at_first = true`), and keep a fixed base-model set. [observed]
- **Cadence**: checkpoint and sample every 250-500 steps. Coarser cadences (every 20-50 epochs)
  missed the good window. [observed]
- **Prompt types** [advice; adopted]:
  - *anchor*: trigger phrase + minimal subject from the set's own territory;
  - *transfer*: trigger phrase + content not in the set (an animal, a person, a landscape);
  - *trigger ablations*: slug only / phrase only / neither, same subject.
- **Group by prompt**: CFG 1, 2, 3 next to each other for each prompt. In musubi, `cfg_scale` can
  be set per prompt subset. [observed]
- **Use simple prompts** to show style transfer. Long prose prompts made progress hard to read. [observed]
  Exception, for a style LoRA trained on detailed captions: keep the subject simple but write the
  style fields in the dataset's voice (next section). Neutral wording hid most of the learned
  style. [E2, Ideogram 4]
- **Trainer-side samples are not the reference sampler.** On Ideogram 4, musubi's training samples:
  - start at sigma 1.004, a safety-filter workaround (the reference starts at 0.99988);
  - run the negative pass through the LoRA'd DiT, unless the unconditional-DiT sampling flags are set.

  Judge style, and confirm any isolated spike, on renders from the real inference tool with
  the reference schedule. Count model-drawn refusal cards per checkpoint before rating it. [E3;
  [model note](../models/ideogram-4.md#inference-reference-vs-comfyui-vs-musubi)]

## Prompt in the dataset's voice

A style LoRA trained on detailed captions learns its style tied to the caption wording. It
shows the style when the prompt uses that wording, and looks near base on neutral prompts.
[E2, Ideogram 4 r02-r09 in ComfyUI ([series](../experiments/2026/2026-12-12-ideogram4-lora-series-r02-r10.md))]

- **Write the style fields the way the training captions do.** Lighting, background and palette
  in the captions' recurring words. Keep the subject free. Avoid wording that summons the base
  model's own prior (for a painted set: daylight, overcast, plain or studio backdrop).
- **Judge against base on the same prompt.** That wording also moves the base model, so a LoRA's
  effect is LoRA minus base on identical prompts and seeds.
- **Keep one neutral-voice arm** to see how far the style generalises beyond its own wording.
- **Sweep strength 0.75 / 1.0 / 1.25** before calling a checkpoint weak or overcooked. On Ideogram 4
  the usable band was 0.75-1.0. [E2]

## Reading spikes and fades

Why spikes and fades happen: [peak-then-fade](peak-then-fade.md).

- **One strong checkpoint between plain neighbours is noise until shown otherwise.** Count it
  only if it holds on two adjacent checkpoints and on a second seed. [G; adopted 2026-12-12]
- **Sweep the readout before retraining.** On the spike save, its neighbours and a late save,
  vary the guidance (1, 3, 7) and the LoRA multiplier (0.5-2) at fixed seeds. [G]
  - A spike that vanishes at low guidance was amplification.
  - A faded save that recovers at a 1.5x multiplier lost magnitude, not style.
- **Conditional-only LoRAs are amplified by true asymmetric CFG.** With the base unconditional
  model on the negative pass, guidance w multiplies the LoRA's change by w (about 7 on
  Ideogram 4). Single-model CFG with the LoRA on both passes shows it at about 1x. The two
  paths can disagree on whether a spike exists. [code + inference, unmeasured]
- **Trainer samples may be small.** musubi renders trainer samples at 256×256 unless each prompt
  sets the size. [code]
- **Averaging is a diagnostic.** If an average of the saves around a spike is plain, the spike
  was an excursion. [G]
- **Dense saves around a suspected peak** (every 50-100 steps) show its width. Use them in a
  reseed, not as routine. [G]

## Bookkeeping (where most errors came from)

- A run labelled constant that was really cosine, and a run labelled AdamW that was really
  Adafactor, plus evaluating the wrong checkpoints, made a good LR (2e-6) look like a dead zone
  for several runs. [observed]
- Put the true scheduler, LR, optimizer, text-encoder LR and step in every output name. Check
  the config against the name before reading the samples.
- Trainer-side sample prompts are read once at start (musubi). For new prompts mid-run, sample
  from saved checkpoints with a separate inference tool. [observed + advice]

## Automatic metrics

Numbers beside renders are uncalibrated until they correlate with the operator's verdicts; read them as paired deltas against the base render. Shortlist and reasons: [sample-telemetry](sample-telemetry.md).

## History

- 2026-12-07: created from the operator's Qwen-Image runs and chatbot conversation
  ([run](../../runs/2026-12-07-small-dataset-training-sources/01-synthesis.md), E2, E5).
- 2026-12-07: linked the Ideogram 4 conditional-only LoRA case.
- 2026-12-08: trainer-side samples vs reference sampler, from
  [run 2026-12-08](../../runs/2026-12-08-ideogram4-lora-community-findings/01-synthesis.md).
- 2026-12-12: reading spikes and fades (repeat rule, readout sweeps, CFG amplification, 256 px
  trainer samples), from [run 2026-12-12](../../runs/2026-12-12-style-lora-peak-then-fade/01-synthesis.md).
- 2026-12-12: prompt in the dataset's voice; strength sweep before judging (Ideogram 4 series r02-r10, E2).
- 2026-12-15: pointer to sample-telemetry (automatic metrics, uncalibrated).
