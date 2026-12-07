---
question: How should training captions for a style dataset be written (length, form, what to keep and drop)?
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

**TL;DR:** for a style set, caption as **shared style prefix + terse content tags**: subject,
composition and a few concrete motif nouns, about 8-25 tokens after the prefix, in a consistent
order. Drop VLM boilerplate ("The image depicts...", "Overall...") and repeated adjectives
("intricate", "vibrant"). The operator's best Qwen-Image run used terse captions, but there
was no isolated A/B [observed + advice].

## Rules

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

## Open

- No measured effect of caption length on any model in this KB yet.
- Structured-caption models (JSON schemas) have their own field rules. Record them in the model
  note once a run exists.

## History

- 2026-12-07: created ([run](../../runs/2026-12-07-small-dataset-training-sources/findings/chat-transcript.md) §F).
