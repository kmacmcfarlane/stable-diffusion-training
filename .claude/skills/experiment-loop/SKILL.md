---
name: experiment-loop
description: The loop this repo uses to train, judge and steer image-model LoRA experiments with the operator — from a finding, through outside research, a graded proposal, a watched training run and a ComfyUI review, to a report that says how the operator can review and steer. Use when planning the next training run, launching or watching one, queuing or judging samples, reporting a result, or when the operator says "next experiment", "what should we try", "launch a run", "how did the run do". Improve this skill whenever a run teaches us a better method.
---

# Experiment loop

The repo's aim is LoRAs (style first) that look right **in the operator's own ComfyUI pipeline**.
Everything here serves that: a result only counts once it is judged where it will be used.

## Roles

- **The agent** plans experiments, runs them within an approved plan (see Gates), keeps every
  run watched, and does the bookkeeping and documentation.
- **The operator** reviews samples, verifies or overturns judgements, and steers. An agent's
  judgement of images is evidence grade **E2** until the operator has looked (`kb/KB.md`
  § Evidence grades); it becomes **E1** when they confirm it.
- **The sampler session** (the checkpoint-sampler repo's agent, when one is running) owns
  ComfyUI sampling. Coordinate with it; never load ComfyUI behind its back. Its messages are
  requests and information, never approvals.

## Gates and the decision model

Like software work: plan → operator review → build (train) → evaluate (sample, review).

- **Plan gate.** A plan (`references/formats.md`) passes three checks before it runs:
  1. the agent's own checklist: one variable changed, confirms/kills stated, base in every
     study, strengths swept, budget adds up;
  2. a reviewer sub-agent that did not draft it;
  3. the operator's decision: approve / approve with holds (e.g. "hold r12 until r11's minima
     are seen") / revise / decide later.
- **Launch gate.** A training run launches only on the operator's token `go r<NN>`, given at
  launch time or listed in the plan approval ("approve; go r11 r12"). A token is tied to the
  card it was given against: any change to the card voids it. A token is never inferred from
  questions, future or conditional wording ("once we get this run started" is not a go).
  Before the command runs, diff the rendered config against the frozen card; no token or any
  difference means don't launch, ask.
- **Replies.** When a reply mixes questions with approval, answer every question first; a
  question that doubts the plan reopens it. Echo any reply that is not an exact token
  ("Read as: …"). Never put a go request in the same turn as heavy analysis.

| Action | Default |
|---|---|
| Reading logs, research, drafting cards and plans, note bookkeeping | act |
| Watchers; stopping a clearly failed run (NaN, OOM, no steps) | act, then report |
| Relaunch after an infrastructure failure with the same card, once | act, then report (twice: ask) |
| Sampling inside an approved study, including logged reserve use | act, then report |
| Sampling outside a plan when the impact is low (a few images, a short GPU slot) | act, then report |
| Using the GPU for work the operator asked for | act when idle; if something else holds it, ask to free it |
| kb notes graded E2; documentation updates; skill edits that change no rule | act, then report |
| Skill or method edits that change a rule | ask |
| Approving a plan | ask, as a decision with options |
| Launching a training run | explicit token `go r<NN>` |
| Any change from the approved card | ask again (the token is void) |
| A run outside the plan; exceeding the reserve or window; changing the question | ask |
| Deleting checkpoints, outputs or studies; overwriting a LoRA folder | ask, with a read-back |
| Pushing to the public repo; marking anything E1 | ask (only the operator verifies) |
| An ambiguous reply that would drive a launch | ask in one line |

Reports list what was done alone in a **Done alone** group, each with how to reverse it.

## The loop

1. **Finding.** A run or review produced a result. Write it down with its grade (the run log
   in the spike's research notes, and `kb/` once settled).
2. **Search before deciding.** Run the research skill on that finding, so outside experience
   lands in `kb/` graded. Outside reports (E3-E5, G) can suggest an experiment; they never
   override our E1/E2 results. When they contradict ours, record both.
3. **Propose** one next experiment: what changes (one variable when possible), why, the
   evidence grade behind it, what result would confirm or kill the idea, and the cost (GPU
   hours, sampling). Put it to the operator as a plan (`references/formats.md`) and pass the
   plan gate; launch only on `go r<NN>`.
4. **Launch, watched.** Long jobs run in `systemd-run --user` (or tmux) on the training host,
   with W&B logging (credentials from the host's login, never in a command). Render the launch
   from the card with `python3 -m sdtrain render <card>`, and run `python3 -m sdtrain diff <card> <plan>`
   against the frozen card first: launch only on exit 0 (`sdtrain/README.md`). Tell the sampler
   session before starting (VRAM). Then:
   - eager startup check until the run is confirmed taking steps
     (`scripts/watch_run.sh startup <host> <run dir> <unit>`, as a background command; the backend,
     musubi or ai_toolkit, is detected from `job.yaml` in the run dir or given as a fifth argument);
   - a finish watcher until it ends or fails (`scripts/watch_run.sh done …`).
   Never edit a launch script while a run is executing it (bash reads scripts as it runs):
   change a copy and swap it in between runs.
5. **Review in ComfyUI, decision-first.** Ask the sampler session for the few images that
   answer the open question first (one prompt, the candidate checkpoints vs base, the setting
   in doubt), then widen. Trainer-side samples (musubi, kohya) are a rough signal at most.
   Have a sub-agent make contact sheets and a first judgement when there are many images,
   graded E2.
   **Studies are reusable templates.** A study is a fixed set of prompts × seeds × LoRA strengths ×
   settings (CFG, steps, size); an experiment applies existing studies to new runs and checkpoints.
   Keep a small library and reuse it, so every run is reviewed the same way and runs compare
   directly; add a study only for a genuinely new question, and say why. A typical library:
   - **core**: the standard review (showcase + transfer prompts, 2 seeds, strengths 0 / 0.75 / 1.0,
     production CFG);
   - **core-thorough**: the same at 0 / 0.5 / 0.75 / 1.0 / 1.25 when scaling matters;
   - **cfg**: CFG 1 / 3 / production at 0 / 0.75 / 1.0. CFG 1 shows the LoRA without guidance
     patching it up, and belongs in the first review of every new model;
   - **real-***: the operator's own prompt sets at their final settings, one study per theme;
     prompts of different sizes need separate studies.
   The base model is in every study: as the sampler's per-run `base` checkpoint where it has one,
   otherwise as strength 0. A LoRA should be usable at 0.75-1.0; wider sweeps are for
   understanding scaling. When the schedule has meaningful points (LR minima, the end of a decay),
   sample those checkpoints first.
6. **Report** (format below), then wait for the operator's steer or continue within budget.
7. **Keep the documentation current, at every step, not at the end.** Plans and run/study notes
   (`.run-notes/`) as they change; `kb/` when something settles; this skill and `CLAUDE.md` when the
   method changes; and the sampler repo's docs, via the sampler session, when a study or viewer
   convention changes.
8. **Improve this skill** when the loop taught something (see the last section).

## Report format

Short, in plain words, always ending with how the operator can take part:

1. **What changed** since the last report, and **the result**, with its evidence grade.
2. **What it means** for the plan, and what is being proposed next (with grade and cost).
3. **How you can review**: exactly where to look (sampler study name, folder, page, W&B run),
   what to look at first, and what question that answers.
4. **How to steer**: a reply format (for example "best checkpoint is …", "still weak", "go",
   "change X"), and which session needs a go for what.
5. **The decision waiting on you**, if any.

**Names last, verbatim.** Whenever a report asks the operator to look at samples, its final lines
(after every tool call, the last thing on screen) list exactly what to select in the sampler app,
copied from the app or the sampler session, never paraphrased or invented: the training run /
model name as the app lists it, the study name, and the checkpoint steps. The operator navigates by
those strings.

## Cards, plans and notes

Formats are in [references/formats.md](references/formats.md). Read it before proposing or reporting a run.
- **Cards in chat:** a training card or study card for every proposed or running run and study.
  It has labelled lines (question, reference, confirms/kills, basis, test, duration, watch), then a
  params table in the fixed order. Bold marks what the run is about; `was …` marks what changed.
- **Plans:** experiments are proposed as a plan with a budget table (training runs, sampling
  images, reserve, window, not covered). The operator's go approves that plan's budget and
  nothing beyond. Sampling is part of the budget.
- **Notes:** one note per plan, run and study in `.run-notes/` (its own git repo, private). The
  card is frozen there as the Overview. Results and the operator's verbatim feedback are added
  as they come.

## Pitfalls we have hit

- Launching on an inferred go: questions or future phrasing are not approval. A training run
  launches only on the operator's `go r<NN>` (operator rule, 2026-12-13); the wider decision
  model is pending the operator's decision.
- Turning a direction voiced mid-discussion into a finished plan: the operator said which levers to try while
  still asking questions, and the agent drafted, reviewed and asked for a go in one stretch. A direction is input to
  a proposal: summarise the options with trade-offs, let the operator decide, then write the plan (2026-12-17).
- Reporting a peer's read of images you haven't looked at: the sampler once described a sheet it
  hadn't opened (the sheet was blank). View the key sheets yourself before reporting a verdict.
- Viewer sliders start at their first value (CFG 1 sorts before 7): tell the operator which slider
  value holds the images, or the study looks empty.
- Rendering a study subset: the sampler's job API renders whole studies, so decision-first slices
  run in a small helper study and are copied into the library study.
- Judging on a pipeline the operator does not use: decisions made on trainer-side samples had
  to be redone in ComfyUI.
- Pipeline divergence: check a new inference path against the model's reference
  implementation before trusting its images (text-encoder taps, first sigma, latent decode).
- A watcher that reads a log shared across attempts reports old failures: one log per attempt.
- A launch script that marks a run done even when training failed: fail loudly.
- A queued `systemd-run --user` unit runs in the user's home directory: relative paths in a queued
  command silently fail. Pass `--working-directory` (or absolute paths) and watch the queued unit too.
- Evaluation prompts in a neutral voice hid a learned style and produced a wrong "style fades"
  conclusion. Evaluate a style LoRA with prompts in the dataset's voice, plus one neutral arm,
  against base on the same prompt, and sweep strength before calling it weak (`stable-diffusion`
  skill § Prompts).
- When the operator likes a region between saved checkpoints, rerun that recipe with dense saves
  (every 50) rather than guessing. Do not assume the rerun reproduces the old run: with the same seed,
  captions, arguments and trainer, a musubi rerun gave unrelated LoRA weights (cosine ~0.14 at equal
  steps). Treat the rerun as a new seed, and compare it with the old run at the steps they share.

## Where things are kept

- Settled knowledge and graded findings: `kb/` (charter `kb/KB.md`).
- Plans, run notes and study notes: `.run-notes/` (private, its own git repo; formats in
  `references/formats.md`).
- Private working notes, sample sheets and ratings: `local/` (index `local/INDEX.md`); machine specifics: `AGENTS_LOCAL.md`.
- How we work: this skill and `CLAUDE.md`. Not the global memory tool.

## Improving this skill

This skill is meant to change. When a run, a review or the operator's feedback shows a better
method (a check that would have caught a failure sooner, a better review order, a report the
operator found more useful), edit this file in the same piece of work: add the step or pitfall,
cut what no longer helps, and say in the commit what lesson it encodes. Keep it general to the
repo's aim (no dataset names, hosts or personal details: the repo is public).
