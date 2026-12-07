---
question: What did the operator's Qwen-Image full finetunes on a 7-image illustration style set find?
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
# Qwen-Image full-finetune series, 7-image illustration set (runs before 2026-12)

**TL;DR:** on 7 images, a Qwen-Image full finetune with a bare slug went "crazy" at CFG 1 and
transferred poorly. Adding a **shared descriptive style phrase** to every caption made outputs
"really good" and CFG behave, but only when the phrase was also in the prompt. The stable
window was short: about 2,800 steps at 2e-5 constant, or ~1,400 steps at 1e-5. Dated 2026-12-07
for filing; the runs predate 2026-12 and are in conversation order.

## Setup

Qwen-Image full finetune, musubi-tuner, Adafactor, batch 1, `full_bf16`, timestep sampling
`qinglong_qwen`. Dataset: 7 images of one illustrator's original work (not named; the slug and
phrase are not reproduced, as they describe a third party's style). Slug as caption prefix.

## Runs

| # | Settings | Result | Conclusion |
|---|---|---|---|
| 1 | const 2e-5, 500 warmup / 2,800 steps (400 ep), dropout 0.35, TE LR 2e-6, 1024 | "Somewhat undertrained"; slug weighting does nothing | Epoch-matched comparison with the large set was misleading; warmup 18% too long |
| 2 | Cosine 2e-5, 2% floor, 75 warmup, 1,400 ep (9,800 steps), 1344, dropout 0, TE frozen | Messy at CFG 1, style lost at high CFG; by ~800 ep "crazy" on one prompt, others barely styled | Past the cliff; style in the unconditional path |
| 3 | const 2e-5, sampled at CFG 1 (run 1's settings, read per checkpoint) | Style at CFG 1 by 400 ep (2,800 steps); degrading at 500; too far at 600 | Window ~2,800 steps at 2e-5 |
| 4 | Cosine sized to match run 3's total LR | Broke down around 400 ep, before the LR decayed | Cosine does not protect against the cliff |
| 5 | Captions rewritten: slug + shared 7-concept style phrase + content | "Really good outputs, but only if I include the common phrase"; "CFG works correctly now" | **Phrase beats bare slug** |
| 6 | 1e-5, ~1,400 steps (200 ep) | "Good results" | Lower LR, short run |
| 7 | + 150 neutral reg images (base model, ComfyUI batch), style x20 repeats | Not reported | `is_reg` rejected by the trainer; reg = second dataset |

Source: [chat findings](../../../runs/2026-12-07-small-dataset-training-sources/findings/chat-transcript.md) §A, §C.

## Informed

[trigger-words-and-phrases](../../practices/trigger-words-and-phrases.md),
[dataset-size-and-regularization](../../practices/dataset-size-and-regularization.md),
[learning-rate-and-schedules](../../practices/learning-rate-and-schedules.md),
[qwen-image](../../models/qwen-image.md).

## History

- 2026-12-07: created from the operator's chatbot conversation.
