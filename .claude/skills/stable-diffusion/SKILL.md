---
name: stable-diffusion
description: General, model-agnostic know-how for image generation and LoRA work in this repo — model families and their settings ranges, ComfyUI pipeline pitfalls, prompting per model family (including structured JSON captions), LoRA strength and evaluation practice. Use when choosing inference settings, writing evaluation or showcase prompts, setting up a ComfyUI workflow for a model, or judging whether an inference path matches a model's reference. For this operator's own defaults, read their private workflow profile if present.
---

# Stable Diffusion (general)

General method only; it is public and holds nothing personal. Settled facts and their evidence
grades live in `kb/` (start at `kb/INDEX.md`); this skill points to them and says how to apply
them.

## Before choosing settings or prompts

1. Read the model's note in `kb/notes/models/` (e.g. `ideogram-4.md`): schema, reference
   settings, pipeline pitfalls.
2. If the operator's private workflow profile exists
   (`.claude-sandbox/research/operator-workflow/workflow-profile.md`), take their defaults from
   it (CFG, steps, sampler, resolution, LoRA strength). Otherwise use the model's reference
   values from `kb/`.
3. Evaluate in the pipeline the result will be used in (see the `experiment-loop` skill).

## Inference pipelines: check against the reference

A new inference path (a ComfyUI node set, a trainer's sampler) can differ silently from the
model's reference implementation. Before trusting its images, compare on one prompt and seed:
text-encoder features (layers, normalisation), the noise schedule's first step, and latent
decode constants. `kb/notes/models/ideogram-4.md` records three such divergences found in
ComfyUI for Ideogram 4.

## Prompts

- Use the model's own prompt format (for Ideogram 4: the JSON caption schema; verifier rules
  in the model note).
- Evaluation prompts: a mix of subjects unlike the training data (transfer), dataset-like
  anchors, and trigger ablations. Length near the training captions' length.
- Write at least one **full-form showcase prompt**: every field rich and specific, to show what
  the model and the LoRA can do together.
- **Prompt a style LoRA in the dataset's voice.** Keep the subject free, but write the lighting,
  background and palette in the training captions' recurring words. Avoid words that summon the
  base model's own look (for a painted style: daylight, overcast, plain or studio backdrop). A
  neutral prompt can make a well-trained style LoRA look like base. Keep one neutral arm, and
  compare against base on the same prompt and seed, since the wording moves base too. Once the
  wording carries the style, the trigger phrase can be optional
  (`kb/notes/practices/evaluating-runs.md` § Prompt in the dataset's voice).

## LoRA strength and guidance

- Sweep LoRA strength (e.g. 0.5-2) and guidance across the range the operator actually uses
  before concluding a LoRA is weak; a conditional-only LoRA's visibility scales with guidance.
- Typical usable band for a style LoRA is strength 0.75-1.0. Above that, subjects dissolve
  before the style gets better (Ideogram 4, E2).

## Keep this skill current

Add a section when `kb/` settles a general rule worth applying by default; keep model specifics
in the model notes and personal preferences in the private profile.
