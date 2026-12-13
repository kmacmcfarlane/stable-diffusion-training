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

Observed first (E2, Ideogram 4 LoRA, phrase in every caption): prompts that use the dataset's style
wording without the phrase looked the same as with it. The wording carries the style, so the phrase
can be optional at inference without a binding stage
([series](../experiments/2026/2026-12-12-ideogram4-lora-series-r02-r10.md)). The stages below are for a slug that works *alone*.

- Stage 2 "binding" pass from the best checkpoint: ~70-80% slug + phrase, 15-25% slug only,
  5-10% phrase only, for 2k-6k steps. Sample slug-only, phrase-only and both. Stop when slug-only
  matches. [advice; on the operator's to-do list]
- For style across unrelated prompts rather than a switch: keep the phrase in 70-85% of captions and
  leave it out of 15-30%. [advice]
- A full finetune gives a weak "intensity dial": prompt weighting of the slug barely moved the
  style [observed]. A LoRA's strength setting is the natural dial. [advice]

## Structured captions (e.g. JSON schemas)

- **Never a bare prefix before the JSON.** `psai4rt {...}` is no longer valid JSON and, in some
  trainers, is not minified. Put the slug inside a field. (ai-toolkit prepends its `trigger_word`
  unless the caption contains a `[trigger]` placeholder.) [observed: code reading]
- **Community placement varies** (Ideogram 4): slug at the start of `high_level_description`,
  slug or a fixed style string in `art_style`, the style fields themselves as the trigger, or no
  trigger at all. No one has published a comparison. [community]
  - Published Ideogram 4 LoRAs that state a trigger put it in `art_style` or the aesthetics slot
    [E4].
  - Two ai-toolkit guides disagree on where the trigger goes [E5, neither with evidence]. One
    injects it through the trainer config and keeps captions free of it, with identical style
    vocabulary in every file. The other puts it in every caption.
  - No outside source compares terse and full captions
    ([run 2026-12-08](../../runs/2026-12-08-ideogram4-lora-community-findings/01-synthesis.md)).
- **This KB's first placement (Ideogram 4 run r01):** the operator's proven Qwen-Image phrase,
  split across the style fields and identical in every caption:
  - `high_level_description`: `psai4rt. <per-image content>`
  - `art_style`: `psychedelic visionary art, fractal geometry, ornate maximal detail`
  - `aesthetics`: `surreal atmosphere`
  - `lighting`, `medium`, `color_palette`, `background` stay per image.

  Why: it is the only phrase with evidence (slug alone failed, phrase worked, on Qwen-Image);
  the style fields are where a fixed string is meant to say "this look". Results:
  [r01](../experiments/2026/2026-12-07-ideogram4-lora-r01.md) (pending).
- **Watch for competing words.** Style words the captioner repeats across most captions act
  like a second, uncontrolled trigger; a word that overlaps the phrase (e.g. "ornate") blurs
  which text carries the style. Gate on it: [measuring-prompt-leakage](measuring-prompt-leakage.md).
- **Later arms (untested):** fixed phrase plus per-image technique text in `art_style` (does
  per-image style text help or compete?), and the slug-only curriculum above.
- The medium choice matters: a `photograph` medium drops `art_style` from the Ideogram schema,
  and the phrase with it. See [captioning](captioning.md).

## History

- 2026-12-07: created from the 7-image and 225-image Qwen-Image runs
  ([run](../../runs/2026-12-07-small-dataset-training-sources/01-synthesis.md);
  [small-set series](../experiments/2026/2026-12-07-qwen-image-small-set-full-finetune-series.md)).
- 2026-12-07: structured-caption section rewritten with the Ideogram 4 r01 placement and
  community practice (this repo's Ideogram 4 spike).
- 2026-12-08: outside trigger placement and the guides' conflict
  ([run](../../runs/2026-12-08-ideogram4-lora-community-findings/01-synthesis.md)).
