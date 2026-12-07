---
question: What did the operator observe, and what did a chatbot advise, about small-dataset Qwen-Image training, triggers, captions, CFG-1 evaluation and regularization?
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
# Findings — chatbot conversation on small-dataset training (S2)

TL;DR: the operator's observations here are strong. A **descriptive trigger phrase** beat a bare
slug on a 7-image set. **CFG 1 samples** show prior damage long before CFG 3 does. LR has a sharp
threshold: one step gave no visible movement and a ~3x step damaged the prior, but the "no
movement" reading turned out to be an **evaluation mistake**. musubi's Qwen-Image dataset schema
rejects `is_reg`. The chatbot's advice is useful as a set of hypotheses, but it was wrong on
several concrete trainer facts and contradicted itself on LR more than once.

Tags: **[observed]** the operator reported it from a run; **[measured]** a number from a run;
**[advice]** the chatbot suggested it, unverified; **[advice, refuted]** a later run or error
message showed it wrong. "Small set" = a 7-image illustration style set (named here only
generically). "Large set" = the 225-image painted visionary-art set of S1. All training is
Qwen-Image **full finetune** with musubi-tuner, Adafactor, batch 1, text encoder frozen
unless stated.

## A. Small set (7 images): what happened

- Constant 2e-5, 500 warmup of 2,800 steps (400 epochs), caption dropout 0.35, text-encoder LR
  2e-6: "somewhat undertrained" next to a large-set run of the same epoch count. Weighting the
  slug in the prompt "doesn't move the style much or at all". [observed]
- Cosine 2e-5, 2% floor, 75 warmup, 1,400 epochs at 1344 px, dropout 0, text encoder frozen:
  "messy like crazy" at CFG ~1. Higher CFG makes it "more restrained but less like the style".
  [observed] By ~800 of 1,400 epochs CFG 1 is "getting crazy" on one prompt, while other prompts
  barely show the style even with the slug. [observed]
- Constant 2e-5: at CFG 1 the style appears around 400 epochs (2,800 steps), degrades at 500,
  and is "too far for sure" at 600. [observed] A cosine run aimed at the same total LR "breaks
  down around 400 epochs" before the LR decays enough. [observed]
- Later the operator reports "good results at 1e-5 with 1,400 steps (200 epochs)". [observed]
- **Phrase vs slug:** after every caption was given a shared descriptive style phrase (medium,
  linework, palette, iconography; 7 comma-separated concepts) after the slug, "I can get really
  good outputs ... but only if I include the common phrase", and "CFG works correctly now too".
  The slug alone did not carry the style. [observed]
- Later: "using the descriptive phrase for my tiny dataset worked great". [observed]
- 150 regularization images were generated from the base model with neutral prompts, then
  combined with the 7 style images at 20 repeats. No result of that run is reported. [observed]

## B. Large set (225 images): what happened (overlaps S1 runs 12-18)

- Constant 2e-5, dropout 0.35, 50 epochs: "messy" at CFG 1 by 10 epochs; CFG 2-3 "pulls it back
  together"; the base model at CFG 1 is very good. [observed]
- 1e-5 "unstable when sampling with cfg = 1 pretty much immediately". 1e-6: no visible effect
  after 10 epochs (~2,250 steps). [observed]
- 3e-6: "more under control at cfg = 1 but only at like 1-2 epochs"; "virtually no movement at
  1e-6, but just 3x at 3e-6 can start to move the prior". [observed]
- 2e-6 for 9k steps: "not much movement". The operator then found that this run had been
  **cosine, not constant**. [observed]
- Constant at 3e-6 (the operator's statement; S1 labels this run 2e-6): "serious stress after only
  1,500 steps" at CFG 1. [observed]
- 3e-6 with **200 reg images at 1:1 repeats** (~53% style steps): "improved things a bit", but by
  4,000 steps CFG 1 shows "swirly" output where the human subject should be, while higher-CFG
  samples look "pretty awesome". [observed] Stopped at 4,500. The last checkpoint whose CFG 1
  sample still drew a recognisable subject was 1,000. [observed]
- **Correction:** "2e-6 was not dead-zone, I failed to evaluate it properly and mistook other
  checkpoints for the ones I was evaluating". 2e-6 shows "a great progression of learned style
  across the 9k steps", with the CFG 1 prior "not obliterated" at 9k. [observed]
- Captions: the large set's captions had been long VLM paragraphs ("The image depicts..."). They
  were rewritten into terse tag lists (subject, composition, motifs, colours), and the good 2e-6
  run used them. [observed; no isolated A/B]

## C. musubi-tuner facts settled by runs or errors

- Sample-prompt TOML: `guidance_scale` did not set CFG. The chatbot's next answer, `scale`, was
  also wrong. The key that worked was **`cfg_scale`**. [observed; advice, refuted twice] The
  chatbot's other claim, that CFG is set only with `--l` flags in a text prompt file, is also
  refuted for the TOML form. [advice, refuted]
- `cfg_scale` can be set per `[[prompt.subset]]`, so one prompt file can sample CFG 1, 2 and 3.
  [observed, operator statement]
- Qwen-Image dataset TOML: `is_reg = true` fails with "extra keys not allowed". The chatbot had
  first suggested `regularization = true`, then `is_reg`, and both are unsupported. Regularization
  is therefore just a second `[[datasets]]` entry with neutral captions, balanced with
  `num_repeats`. [observed; advice, refuted]
- Sample prompts are read at start-up. The operator could not change them during a run. [observed]
- Naming: one run labelled cosine was constant, and one labelled constant was cosine. Directory
  names named a text-encoder LR that was really 0. [observed] The chatbot flagged the mismatches. [advice]
- A non-ASCII slug appeared in one config. The chatbot advised ASCII to avoid odd tokenization.
  [advice]

## D. Chatbot advice: learning rate, steps, schedule

- Compare runs by **total steps**, not epochs. Repeats and reg sets change steps per epoch, so set
  `max_train_steps`. [advice; operator adopted it]
- Warmup about 1-5% of total steps (later 1-2%). 500 warmup in a 2,800-step run is too long. [advice]
- If a run goes over the cliff, cut the steps rather than lower the LR. A shorter cosine squeezes
  the whole curve. [advice] Later the opposite: lower the LR 30-50%, not 10x. [advice]
- "Typical right range" for a full finetune on 225 images: 3e-6 to 8e-6; "1e-5-ish is safer".
  [advice, refuted: 1e-5 was unstable at once and 3e-6 damaged the prior early]
- **Dead zone vs cliff:** visible effect is not linear in LR, and a 3x step can look like a phase
  change. [advice, matches observations]
- Discovery with a constant LR and dense checkpoints, then a cosine "polish" (floor 10%) from the
  chosen checkpoint at a lower LR. [advice; operator planned it; not reported run]
- Matching cosine to a constant run by total LR (the sum of LR over steps):
  `S_cos ≈ W + 2(S_const − W_const/2 − W/2)/(1 + r)` for floor ratio r. [advice; arithmetic only]
- Full finetune shifts the base globally. A LoRA contains a style better and suits an intensity
  dial better. [advice]

## E. Chatbot advice: triggers and phrases

- The phrase works because its words already mean something to the text encoder ("pretrained
  steering"). A made-up slug splits into sub-tokens with unrelated meanings and, with the text
  encoder frozen, cannot pick up a meaning of its own. [advice; consistent with A]
- Use 3-6 strong concepts. Don't lock the palette if the set varies. Don't claim a medium unless
  it is true. Keep the phrase short and the same every time. [advice]
- Keep the slug as a tag next to the phrase. [advice]
- To make the slug work alone, do a stage-2 "binding" pass: roughly 70-80% slug + phrase,
  15-25% slug only, 5-10% phrase only, for 2k-6k steps. Optionally a short text-encoder LR
  ≤ 1e-6. [advice; operator put it on the to-do list]
- If the goal is style across unrelated prompts rather than a switch, keep the phrase in 70-85%
  of captions and leave it out of 15-30%. [advice]
- Bare slug only: weak binding, shortcut learning into the unconditional path, and poorer
  transfer, except with very large sets, LoRAs or text-encoder training. [advice]

## F. Chatbot advice: captions and caption dropout

- Use tag-like captions: shared prefix, then 8-25 tokens of subject, composition and key motifs.
  Remove filler ("the image shows", "overall") and repeated adjectives ("intricate", "vibrant").
  Keep the same order across captions. [advice; operator applied it to the large set]
- Put the medium and style terms in every caption so the style lands in the conditional pathway.
  [advice; this is what produced the observed phrase win in A]
- Caption dropout 0.35 is too high for small sets. It weakens conditioning and pushes learning
  into the unconditional prior, so CFG 1 degrades faster. Use 0 while diagnosing, and 0.05-0.15 at
  most later. [advice; the operator moved to 0, never isolated]

## G. Chatbot advice: evaluation

- CFG 1 tests prior health and CFG 2-3 tests conditional control. A good checkpoint: CFG 1
  coherent (the subject class is right) and CFG 2-3 improves the image rather than rescuing it.
  Stop when CFG 1 degrades across several seeds, not on one bad seed. [advice; the operator uses this]
- Sample harness: fixed seeds (2-4 per prompt), no negative prompt while diagnosing, the same
  sampler, steps and resolution. Prompt types: **anchor** (phrase + minimal subject),
  **transfer** (phrase + content not in the set), **trigger ablations** (slug only, phrase only,
  neither). Group the CFG 1/2/3 samples per prompt. [advice; operator built it]
- Keep a fixed base-model sample set for comparison. [advice] Sample at step 0. [observed in S1]
- "Messy at CFG 1, rescued at CFG 3" means the run is past the good window or the conditioning is
  weak. It is not a sign of undertraining. [advice]
- Matching ComfyUI to the trainer: the official Qwen-Image workflow uses euler + simple with an
  AuraFlow-style shift of ~3.1. musubi uses its own timestep sampling (`qwen_shift`, or
  `qinglong_qwen` as used here). [advice, unverified]
- `qwen_shift` instead of `qinglong_qwen` may reduce "texture explosion". [advice, untested]

## H. Chatbot advice: dataset size, resolution, regularization

- Small sets teach a narrow bundle of motifs rather than a style that transfers. Generalising
  needs variation. [advice]
- 1344 vs 1024 on 7 images "mostly burning time" and raises overfit pressure. Use high resolution
  only as a short, low-LR polish after a stable 1024 run. [advice; the operator agreed]
- Reg images: generate them from the **base** model with neutral prompts covering the subject space,
  with no slug and no style words. Caption each with its prompt. Use 100-200 images for a 7-image
  set, at CFG 3-5 (not 1), with fixed seeds per prompt for reproducibility. [advice]
- Never put the trigger or style phrase in reg captions: that teaches "trigger means base look".
  [advice]
- For a 225-image set, reg images are a second-line fix for prior drift, not a default. If used,
  keep them to 10-30% of steps. [advice] Observed in B: at 1:1 they slowed the damage only a
  little. [observed]
- Style steps fall with reg (e.g. 1:1 gives ~53% style steps), so about 1/fraction more total
  steps are needed for the same style strength. [advice; arithmetic]

## I. Out of scope (one line)

ComfyUI plumbing for reg-image batches and checkpoint grids (prompt-iterator nodes, exact-filename
save nodes, directory creation, XY plots, COMBO-to-STRING, local image browsers) took about a
third of the conversation. None of it is training evidence.

## Confidence

- [observed] items: high for what was seen, but every observation is a visual judgement and
  most runs varied more than one setting.
- [advice] items: medium-low. The chatbot was wrong about four concrete trainer facts (CFG key x2,
  reg flag x2), and its LR advice moved with each report (it called 2e-6 a dead zone, then
  accepted the correction).
