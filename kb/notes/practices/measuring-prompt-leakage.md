---
question: How do we measure how much a captioning prompt's own wording leaks into VLM-written captions, and gate a caption set on it?
run: none (source: this repo's Ideogram 4 spike, 2026-12; notes in the untracked sidecar)
date: 2026-12-07
retrieved: 2026-12-07
intensity: standard
shape: kb
confidence: well-supported
supersedes: []
volatile: false
audience: agents
---
# Measuring prompt leakage in captions

**TL;DR:** a VLM captioner copies words from its own prompt (examples, motif lists, cue words)
into captions. Measure it with a **prompt-only ablation** (same captioner, same images, count a
fixed term list), add a **neutral third arm** to separate "stopped copying" from "avoids even
when true", plant a **canary phrase** to measure a captioner's raw copying tendency, and gate a
full caption set on a **stock-word check** (no style word in ≥ 40% of captions). In this repo's
Ideogram 4 spike, removing example values cut Claude's use of 30 listed terms from 23 to 7
[measured].

## Why it matters

Copied words are wrong when the image lacks the thing, and they make captions alike. A word in
most captions behaves like an extra trigger: the LoRA ties the style to it, by accident and with
varying placement. A trigger phrase is the same mechanism used on purpose, fixed, in one known
place ([trigger-words-and-phrases](trigger-words-and-phrases.md)). [inference]

## Methods

1. **Ablation.** Hold the captioner and images fixed; change only the prompt. Count captions
   containing each term from a list built from the old prompt's examples, motif list and cue
   words (stems such as `symmetr*`). The difference between arms is the prompt's contribution.
   [adopted]
2. **Neutral third arm.** An "avoid these words" rule conflates two effects: it stops copying
   and also suppresses true uses. A third prompt with no example words *and* no avoid rule gives
   the honest base rate between the two. [advice; not yet run]
3. **Canary.** Put an invented example phrase in the prompt (a word combination no image
   warrants). Any appearance in a caption is pure copying. Use it to compare captioners'
   copying tendency before trusting one at scale. [advice; not yet run]
4. **Stock-word gate.** Count every style word across the full set; flag any in ≥ 40% of
   captions. It catches vocabulary not on the list, including the captioner's own tics. Run it
   before training. [adopted]
5. **Cue audit.** A rule's own wording is a cue: v3 asked for "symmetry or its absence" and
   `symmetr*` then appeared in 11 of 20 captions; dropping the cue brought it to 7. [measured]

## Numbers on record (Claude Opus captioner, Ideogram 4 JSON)

| Prompt | Images | Listed terms used | Notes |
|---|---|---|---|
| v2 (examples + motif list) | 20 | 23 of 30 | Local VLMs copied more: up to 15/20 per term |
| v3 (no examples, avoid rule) | 20 | 7 of 30 | `symmetr*` 11/20, cued by v3's own text; true motifs suppressed |
| v3.1 (cue dropped, name unmistakable motifs) | 20 | — | `symmetr*` 7/20; "ornate" back in 4/20 |
| v3.2 (full set) | 225 | gate passed | No listed term ≥ 40%; highest "airbrush" 58/225 (26%), `symmetr*` 35, "acrylic" 34, "spiral" 25, "mandala" 22 |

Per-captioner copy counts for v2 are in [captioning](captioning.md);
details in the [prompt series](../experiments/2026/2026-12-07-ideogram4-caption-prompt-series.md).

## Caveats

- Regex counts include legitimate uses; read a sample before acting on a count.
- Some frequent words are guesses rather than copies (several "acrylic" claims were the
  captioner guessing the medium). A frequency gate finds candidates, not verdicts.

## History

- 2026-12-07: created from this repo's Ideogram 4 spike (caption prompt rounds v2-v3.2).
