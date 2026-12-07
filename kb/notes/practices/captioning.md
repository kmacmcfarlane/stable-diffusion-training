---
question: How should training captions for a style dataset be written (length, form, what to keep and drop), in tag form and in structured JSON?
run: 2026-12-07-small-dataset-training-sources
date: 2026-12-07
retrieved: 2026-12-07
intensity: standard
shape: kb
confidence: contested
supersedes: []
volatile: false
audience: agents
---
# Captioning

**TL;DR:** for a style set in tag form, caption as **shared style prefix + terse content tags**:
subject, composition and a few concrete motif nouns, about 8-25 tokens after the prefix, in a
consistent order. Drop VLM boilerplate ("The image depicts...", "Overall...") and repeated
adjectives ("intricate", "vibrant"). The operator's best Qwen-Image run used terse captions, but
there was no isolated A/B [observed + advice]. For **structured JSON captions** written by a VLM
(Ideogram 4), the captioning *prompt* is the main risk: its example words get copied into the
captions. Use **no example values**, keep style fields free of depicted things, give the gist of
dense images, keep backgrounds short, and leave out bounding boxes on abstract art [measured in
this repo's Ideogram 4 spike, 2026-12].

## Rules (tag-form captions)

- **The fixed phrase carries the style; per-image text carries content.** Captions that lacked
  shared style words left style in the unconditional path: messy at CFG 1, gone at high CFG.
  [advice; supported by the phrase result in [trigger-words-and-phrases](trigger-words-and-phrases.md)]
- **Terse beats prose for training captions.** Long VLM paragraphs teach a weak, inconsistent
  text-to-image mapping. [advice] The 225-image set was converted from paragraphs to tag lists
  before the good 2e-6 run. [observed, confounded with LR]
- **Batch conversion rules** [advice]: delete leading boilerplate clauses; delete adjective
  filler; keep subject nouns plus 3-6 motif nouns plus main colours; keep the same order.
- **Content tags still matter.** They tie each image's subject to the text, which protects
  CFG 1 health. Don't drop to prefix-only captions. [advice]
- **Removing both slug and phrase** turns the result into a dataset-conditioned finetune: the style
  appears only for prompts near the caption distribution. [advice]

## Structured JSON captions (VLM-written)

From four prompt rounds on a 225-image painted visionary-art set, 20-image comparisons rated by
the operator field by field ([prompt series](../experiments/2026/2026-12-07-ideogram4-caption-prompt-series.md);
schema in [ideogram-4](../models/ideogram-4.md)).

- **Prompt example words and motif lists are copied into captions.** With an `aesthetics`
  example of "mystical, cosmic, intensely ornate" and a motif list in the dataset instructions,
  captions out of 20 containing the term: Qwen3-VL 32B "intensely ornate" 14, "sacred geometry"
  15, "filigree" 15, "concentric rings" 14; Claude Opus 1, 0, 6, 3. One local model returned the
  example verbatim as its aesthetics. Copied words make every caption alike, describe things that
  are not in the picture, and act like an accidental extra trigger. [measured]
- **Use no example values in a captioning prompt.** Describe what each field is for, not sample
  words. After removing them, Claude used 7 of 30 listed terms instead of 23. [measured] Measure
  it: [measuring-prompt-leakage](measuring-prompt-leakage.md).
- **Don't over-correct.** An "avoid genre vocabulary" rule also suppressed true motif names: a
  plainly visible, well-known motif was replaced by a vague circumlocution. Name a motif when it is
  unmistakable. [observed]
- **Style fields must not name depicted things.** `art_style`, `aesthetics` and `lighting`
  describe how the image is made and how light is rendered; content nouns or events there
  (objects named in `art_style`, weather events in `lighting`) were the most rejected style text. Describe lighting by
  frame position ("from upper left"), not by the object it falls on. [observed: operator ratings]
- **On dense images, give the gist, not inventories.** The operator rejected long high-level
  descriptions that listed parts (even correct parts) and kept the short gist. Same for
  backgrounds of busy or abstract regions, which "reach for stuff that reads as hallucination".
  [observed]
- **Short backgrounds:** at most two sentences of zones, colours, gradients and texture; never a
  list of shapes. Median fell from long paragraphs to ~34-37 words, and v3 won the rating. [measured]
- **VLM bounding boxes on abstract art are unreliable.** Every captioner tested boxed swirls,
  pattern fields and full-frame ornament. VLM boxes carry no confidence score (Qwen3-VL fixes it
  at 1.0), no published tool checks that a box is right (only its format), and Ideogram's own
  magic-prompt pipeline strips boxes by default. The operator rated element lists "wildly
  inaccurate". Decision: **no boxes, `elements: []`**. [observed + research; no with/without-box
  LoRA comparison exists]
- **Photo-composites → `painting`.** Choosing `photograph` puts an Ideogram caption on the photo
  branch, which drops `art_style`, the field that carries the trigger phrase. Captioners split
  2/2 on photo-composites until the prompt fixed it. [observed]
- **Captioners read file names: anonymise them.** A file name containing a medium word made the
  captioner claim that medium. Caption from previews renamed to neutral ids (`img-NNN`) with a
  private mapping. [observed]
- **A palette minimum forces invented colours.** A "6 to 16 colours" rule made the captioner pad
  two-colour images with colours that are not there. Use a maximum only. [observed]
- **Medium hedges:** "digital or acrylic painting", "x or y" phrasings and impression words
  ("dreamlike, ethereal") were rejected. Ask for physical vs digital medium only when clear.
  [observed]
- **Loops:** every local VLM looped to the token cap on at least one image. Retry on a cut-off or
  unparseable reply with a higher repeat penalty or temperature, and reject captions over the
  text encoder's limit. [measured]
- **Which captioner:** see [comparing-captioners](comparing-captioners.md) (Claude Opus best).

## Open

- No measured effect of caption length on any model in this KB yet.
- Whether these JSON caption choices (no boxes, short backgrounds) help or hurt a trained LoRA
  is untested until the first Ideogram 4 run reports
  ([r01](../experiments/2026/2026-12-07-ideogram4-lora-r01.md)).
- With `elements: []`, visible text (signs, lettering) is never captioned. Open for a later round.

## History

- 2026-12-07: created ([run](../../runs/2026-12-07-small-dataset-training-sources/findings/chat-transcript.md) §F).
- 2026-12-07: added structured JSON captioning lessons from this repo's Ideogram 4 spike.
