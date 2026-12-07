---
question: Should a style be trained on a bare trigger word or a descriptive trigger phrase, and where and how should it be written?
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
# Trigger words and phrases

**TL;DR:** use a **slug followed by a short descriptive phrase of real style words**, identical
and in the same order in every training caption and every sample prompt. On a 7-image
Qwen-Image full finetune, the slug alone did not carry the style. With the phrase added,
outputs became "really good" and CFG behaved [observed]. The phrase works because its
words already mean something to the text encoder. A made-up slug does not, and with the text
encoder frozen it cannot learn a meaning of its own [advice].

## What to do

- **Structure:** `<trigger>. <style phrase>. <content>`. Example from the 225-image painted
  visionary-art set: `psai4rt. psychedelic visionary art, fractal geometry, ornate maximal detail, surreal atmosphere.`
  [observed, the operator's own phrase]
- **3-6 strong concepts** that are true of most of the set. Don't name a palette if colours vary.
  Don't claim a medium (oil, ink) unless it is true. Leave out vague words. [advice]
- **Same string everywhere**: every caption and every sample prompt, in the same order, with no
  per-image variants. A stray extra phrase in the sample prompt spoiled one run's comparisons.
  [observed]
- **Keep the slug** next to the phrase. It is cheap and is the hook for a later slug-only stage. [advice]
- **ASCII slug.** A non-ASCII character as the slug risks odd tokenization. [advice]
- **Never** put the slug or phrase in regularization captions. That teaches "trigger means base
  look". [advice]

## Making the phrase optional later (untested)

- Stage 2 "binding" pass from the best checkpoint: ~70-80% slug + phrase, 15-25% slug only,
  5-10% phrase only, for 2k-6k steps. Sample slug-only, phrase-only and both. Stop when slug-only
  matches. [advice; on the operator's to-do list]
- For style across unrelated prompts rather than a switch: keep the phrase in 70-85% of captions and
  leave it out of 15-30%. [advice]
- A full finetune gives a weak "intensity dial": prompt weighting of the slug barely moved the
  style [observed]. A LoRA's strength setting is the natural dial. [advice]

## Structured captions (e.g. JSON schemas)

No run on record yet. The same logic suggests putting the fixed phrase in the schema's style
fields (where a fixed string is meant to describe the look) and the slug at the start of the main
description. Per-image style words in the same fields may compete with the phrase.

## History

- 2026-12-07: created from the 7-image and 225-image Qwen-Image runs
  ([run](../../runs/2026-12-07-small-dataset-training-sources/01-synthesis.md);
  [small-set series](../experiments/2026/2026-12-07-qwen-image-small-set-full-finetune-series.md)).
