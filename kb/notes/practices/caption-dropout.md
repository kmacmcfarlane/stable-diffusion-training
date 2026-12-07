---
question: Does caption dropout help or hurt small-dataset style training, and what rate is safe?
run: 2026-12-07-small-dataset-training-sources
date: 2026-12-07
retrieved: 2026-12-07
intensity: standard
shape: kb
confidence: uncertain
supersedes: []
volatile: false
audience: agents
---
# Caption dropout

**TL;DR:** use **0** while finding the LR band. Use at most **0.05-0.15** later, and only for
a specific reason (e.g. over-reliance on caption tokens). In the operator's Qwen-Image runs,
0.35 dropout coincided with fast CFG 1 damage, and the good runs used 0. The effect was never
isolated from the LR change [observed, confounded]. The mechanism (dropout moves learning into
the unconditional prior) is [advice].

## Detail

- Dropped captions train the model with an empty prompt, so every dropped step trains the
  unconditional prediction on the style. That is the path CFG 1 shows. [advice]
- On small sets (7 images), 0.35 also weakened the slug's association. [advice]
- Dropout is not what makes a slug work alone. Training the slug-only caption form does that
  (see [trigger-words-and-phrases](trigger-words-and-phrases.md)). [advice]
- Models with structured captions: an empty caption may be far from anything the model saw in
  pretraining. Treat dropout there as a separate experiment. [inference]

## History

- 2026-12-07: created ([run](../../runs/2026-12-07-small-dataset-training-sources/01-synthesis.md), A2).
