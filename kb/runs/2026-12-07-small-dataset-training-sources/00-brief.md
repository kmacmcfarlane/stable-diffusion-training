---
question: What do the operator's own Qwen-Image full-finetune runs and a long chatbot conversation about small-dataset training establish about learning rate, triggers, captions, evaluation, memory and regularization?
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
# 00 — Brief: ingest two private training sources into the KB

## What was ingested

1. **Operator's run log** for a Qwen-Image full finetune with musubi-tuner
   (`qwen_image_train.py`) on a 225-image painted visionary-art style dataset: about 18 runs in
   log order, each with its settings and a short result note. Undated; the runs predate
   2026-12. Two GPUs: a 24 GB consumer card first, then a 96 GB workstation card
   (RTX PRO 6000 class).
2. **A long chatbot conversation** (about 4,400 lines) in which the operator reports what each
   run did and the chatbot suggests the next move. It covers two datasets: a 7-image
   illustration style set and the same 225-image set. It also covers ComfyUI plumbing for
   regularization-image generation and checkpoint comparison.

Neither source is in the repository (see [sources.md](sources.md)).

## Why

The knowledge base had just been set up and held no notes yet. These two sources are the
operator's main record of what worked and what broke on Qwen-Image. The next piece of work
is an Ideogram 4 style LoRA on the same 225-image dataset, so the lessons about trigger
phrases, captions, CFG = 1 evaluation and LR thresholds feed straight into that plan.

## Method

- Both sources were read in full. The run log was taken out of its Evernote export as plain
  text. A placeholder API key in its launch command was dropped.
- Each claim is tagged **[observed]** (the operator saw it in a run), **[advice]** (the chatbot
  suggested it; not verified) or **[measured]** (a number from a run). Where the chatbot's advice
  was later proved wrong by a run, the finding says so.
- Findings: [findings/qwen-image-finetune-log.md](findings/qwen-image-finetune-log.md),
  [findings/chat-transcript.md](findings/chat-transcript.md). Synthesis:
  [01-synthesis.md](01-synthesis.md).

## Scope limits

- All runs are **full finetunes** of Qwen-Image. Neither source has LoRA results, so LR numbers
  do not carry over to LoRAs (see the synthesis).
- Results are the operator's visual judgement of sample grids. There are no metrics, and many
  runs changed more than one setting at once.
- ComfyUI node-pack details from the conversation (prompt iterators, save nodes, XY plots,
  string conversion) are out of scope. One line about them is kept in the findings.
