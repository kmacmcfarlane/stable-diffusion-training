---
question: What did successive image-to-JSON caption prompts (v1 to v3.2) for Ideogram 4 change, and how did each score?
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
# Ideogram 4 caption prompt series, v1 → v3.2 (2026-12-05 to 2026-12-07)

**TL;DR:** five prompt versions for VLM-written Ideogram 4 JSON captions of a 225-image painted
visionary-art style set. The big wins were **dropping bounding boxes and element lists**,
**removing every example value** from the prompt (copied words fell from 23 to 7 of 30 listed
terms) and **short, literal backgrounds**. Claude Opus was the best captioner (operator rating
32 vs 18), and v3 beat v2 56 to 41. v3.2 captioned the full set: 225/225 pass the verifier,
median 325 tokens, no stock word in ≥ 40% of captions.

## Setup

- Target: Ideogram 4 JSON schema ([model note](../../models/ideogram-4.md)); captions checked with
  Ideogram's verifier and an exact Qwen3-VL token count.
- Comparison set: 20 images, seeded sample. Captioners: Claude Opus (in-session sub-agents, no
  API key) and local VLMs on a temporary llama-server.
- Ratings: the operator marked each field of each caption usable (1) or strong (2) on a
  side-by-side page ([method](../../practices/comparing-captioners.md)). Raw captions, pages and
  rating files stay in the untracked sidecar.

## Versions

| Version | What changed | Captioners | Numbers | Outcome |
|---|---|---|---|---|
| v1 | Exhaustive prompt adapted from ai-toolkit's: long HLD and element descs, per-element palettes, x-first boxes converted in code, a motif vocabulary in the dataset instructions | Claude Opus, Qwen3-VL 8B / 30B-A3B / 32B | Claude 20/20 pass; each local model 19/20 parsed, all parsed pass; tokens median 854 (Claude), 596-715 (local); every local model looped on 1 image; one 8,059-token caption | Every captioner boxed abstract regions. Operator: no boxes |
| v2 | No boxes; elements kept as type + desc; retry on cut-off; signatures dropped | Claude Opus + Qwen3-VL 32B, Qwen3.8 27B, Qwen3.8 Flash-Next, Qwen3.6 35B-A3B, Gemma 4 31B | All 20/20 usable; tokens median 448-801; Claude 761 | Rated (4 images): Claude 32, best local 18. Elements "wildly inaccurate" → `[]`. Analysis of rejections: copied prompt words, content in style fields, inventories of busy regions, hedges |
| v3 | No example values anywhere; motif list removed; style fields may not name depicted things; HLD gist-first ≤ ~50 words; background ≤ 2 sentences; elements `[]` | Claude Opus | 20/20 pass; tokens 243/340/374 (min/med/max); listed terms 23 → 7 of 30; background median 37 words | Rated vs v2 (10 images, Claude): **v3 56, v2 41**. Over-corrected: true motif names suppressed; `symmetr*` 11/20 from v3's own cue; photo-composites split photograph/painting |
| v3.1 | Lighting by frame position only; name unmistakable motifs; photo-composites are `painting`; symmetry cue dropped; dense-image HLD names only the dominant subject | Claude Opus | 20/20 pass; tokens 250/321/372; never `photograph`; `symmetr*` 7/20; HLD median 36.5 words | Good enough for the full set. New finding: captioner reads file names; "ornate" back in 4/20 |
| v3.2 | Anonymised previews (shuffled neutral ids); otherwise v3.1 | Claude Opus, 225 images in 28 batches | 225/225 pass; tokens 221/325/395; none > 2,048; medium painting 178, illustration 27, 3d_render 17, graphic_design 3, photograph 0; no listed term ≥ 40% (top: 26%) | Training captions for [r01](2026-12-07-ideogram4-lora-r01.md) |

## Known issues left for a v3.3

- The palette rule "6 to 16 colours" forces invented colours on two-colour images: use a maximum
  only.
- With `elements: []`, visible text (signs) is never captioned.
- Medium for flat generated patterns splits between `3d_render`, `illustration` and
  `graphic_design`.
- 20 captions still use "-like"/"-style" suffixes.
- Some medium claims (e.g. "acrylic") are guesses.

## Conclusion

The captioning prompt is a training input in its own right: its wording reaches the captions.
Iterate it on a small rated set with mechanical gates (verifier, tokens, leakage counts) before
captioning the full set.

## Informed

[captioning](../../practices/captioning.md),
[measuring-prompt-leakage](../../practices/measuring-prompt-leakage.md),
[comparing-captioners](../../practices/comparing-captioners.md),
[ideogram-4](../../models/ideogram-4.md).

## History

- 2026-12-07: created from this repo's Ideogram 4 spike.
