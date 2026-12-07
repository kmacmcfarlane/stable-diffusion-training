---
question: How do we compare image captioners (VLMs) for a training set, and which did best for structured JSON captions?
run: none (source: this repo's Ideogram 4 spike, 2026-12; notes in the untracked sidecar)
date: 2026-12-07
retrieved: 2026-12-07
intensity: standard
shape: kb
confidence: uncertain
supersedes: []
volatile: true
audience: agents
---
# Comparing captioners

**TL;DR:** compare captioners **field by field**, not caption by caption: the operator marks
each field of each caption *usable* (1) or *strong* (2) on a side-by-side page, and the scores
are summed per captioner and per field. On Ideogram 4 JSON captions of a painted visionary-art
set, **Claude Opus scored 32 against 18 for the best local VLM** (4 images, 6 captioners), and
prompt v3 beat v2 **56 to 41** on 10 images with Claude [measured]. Samples are small; the
method matters more than the ranking.

## Method

1. **Same images, same prompt**, a seeded sample of ~20 images covering the set's variety.
   Every captioner gets the same rendered system prompt.
2. **Mechanical checks first**, per captioner: parse rate, schema verifier pass, token count
   (median and max, against the text encoder's limit), time per image, peak VRAM, retries.
3. **Rule-following counts**: regex counts of hedges ("x or y"), impression words, copied
   prompt vocabulary ([measuring-prompt-leakage](measuring-prompt-leakage.md)).
4. **Field-by-field rating page**: one column per captioner (anonymise names if you want a
   blind read), one row per field. The rater marks fields usable or strong; unmarked means not
   usable. Ratings save to a JSON file kept with the raw data, out of the public repo.
5. **Read the rejections**, not only the totals: which fields fail, and why. That is what feeds
   the next prompt round (see [captioning](captioning.md)).
6. Drop fields the rater cannot judge reliably (here: element lists, "too much to read and
   compare") and say so.

## Results on record

Rating 1 (2026-12-06), prompt v2, 4 images, operator, usable = 1, strong = 2:

| Captioner | Total | Notes |
|---|---|---|
| Claude Opus (in-session sub-agents) | **32** | Best in HLD, art style, lighting, palette, background |
| Qwen3.6 35B-A3B (Q8) | 18 | Terse; misses small objects |
| Qwen3.8 Flash-Next (Q4) | 17 | 82 GB peak VRAM |
| Qwen3.8 27B (abliterated, Q8) | 15 | 4 retries on 20 images; 40 s/image |
| Gemma 4 31B (Q8) | 14 | Shortest captions; fewest hedges among local models |
| Qwen3-VL 32B (Q8) | 13 | Copied prompt vocabulary most; many hedges |

`medium` was usable for every captioner (it is a coarse token). Background was rejected for 5 of
6 captioners on both busy images.

Rating 2 (2026-12-07), Claude only, v2 vs v3 prompt, 10 images: **v3 56, v2 41**; v3 won or tied
every field (high-level description 16 vs 10, art style 13 vs 9, aesthetics 11 vs 9,
lighting 9 vs 8, medium 5 vs 5).

Mechanical numbers, 20 images, prompt v2 (all 20/20 usable after retries; all pass the verifier):

| Captioner | Tokens median (max) | Time/image | Peak VRAM |
|---|---|---|---|
| Qwen3-VL 32B Q8_0 | 723 (964) | 19.6 s | 45 GB |
| Qwen3.8 27B Q8_0_L | 707 (1062) | 40.5 s | 39 GB |
| Qwen3.8 Flash-Next Q4_K_XL | 801 (1273) | 13.9 s | 82 GB |
| Qwen3.6 35B-A3B Q8_K_XL | 509 (678) | 17.7 s | 39 GB |
| Gemma 4 31B Q8_K_XL | 448 (531) | 47.8 s | 40 GB |
| Claude Opus | 761 (977) | ~15 s | — |

Earlier v1 round (with boxes): Qwen3-VL 8B, 30B-A3B and 32B each looped on one image of 20
(no retry yet); 30B-A3B produced an 8,059-token caption, over the limit. The operator then
preferred Qwen3-VL 32B among local models; the v2 rating reversed that.

## Choice and cost

Claude Opus via in-session sub-agents captioned the full 225-image set (about 3M tokens of
subscription usage, approved by the operator). A local captioner on the final prompt is a later,
cost-driven comparison: run the canary test first.

## History

- 2026-12-07: created from this repo's Ideogram 4 spike (captioner comparisons v1, v2; operator
  ratings 2026-12-06 and 2026-12-07).
