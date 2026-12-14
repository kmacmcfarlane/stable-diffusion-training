---
name: experiment-loop
description: The loop this repo uses to train, judge and steer image-model LoRA experiments with the operator — from a finding, through outside research, a graded proposal, a watched training run and a ComfyUI review, to a report that says how the operator can review and steer. Use when planning the next training run, launching or watching one, queuing or judging samples, reporting a result, or when the operator says "next experiment", "what should we try", "launch a run", "how did the run do". Improve this skill whenever a run teaches us a better method.
---

# Experiment loop

The repo's aim is LoRAs (style first) that look right **in the operator's own ComfyUI pipeline**.
Everything here serves that: a result only counts once it is judged where it will be used.

## Roles

- **The agent** runs experiments on its own within a run budget the operator approved (for
  example "up to 10 runs"), keeps every run watched, and does the bookkeeping.
- **The operator** reviews samples, verifies or overturns judgements, and steers. An agent's
  judgement of images is evidence grade **E2** until the operator has looked (`kb/KB.md`
  § Evidence grades); it becomes **E1** when they confirm it.
- **The sampler session** (the checkpoint-sampler repo's agent, when one is running) owns
  ComfyUI sampling. Coordinate with it; never load ComfyUI behind its back.

## The loop

1. **Finding.** A run or review produced a result. Write it down with its grade (the run log
   in the spike's research notes, and `kb/` once settled).
2. **Search before deciding.** Run the research skill on that finding, so outside experience
   lands in `kb/` graded. Outside reports (E3-E5, G) can suggest an experiment; they never
   override our E1/E2 results. When they contradict ours, record both.
3. **Propose** one next experiment: what changes (one variable when possible), why, the
   evidence grade behind it, what result would confirm or kill the idea, and the cost (GPU
   hours, runs left in the budget). Within an approved budget the agent may launch; outside
   it, or when the operator asked to decide, wait for a go.
4. **Launch, watched.** Long jobs run in `systemd-run --user` (or tmux) on the training host,
   with W&B logging (credentials from the host's login, never in a command). Tell the sampler
   session before starting (VRAM). Then:
   - eager startup check until the run is confirmed taking steps
     (`scripts/watch_run.sh startup <host> <run dir> <unit>`, as a background command);
   - a finish watcher until it ends or fails (`scripts/watch_run.sh done …`).
   Never edit a launch script while a run is executing it (bash reads scripts as it runs):
   change a copy and swap it in between runs.
5. **Review in ComfyUI, decision-first.** Ask the sampler session for the few images that
   answer the open question first (one prompt, the candidate checkpoints vs base, the setting
   in doubt), then widen. Trainer-side samples (musubi, kohya) are a rough signal at most.
   Have a sub-agent make contact sheets and a first judgement when there are many images,
   graded E2.
   **Study design:** one study per experiment question, holding every dimension the question
   needs: checkpoint × LoRA strength × prompt × seed, with the base model as strength 0 in the
   same study. Don't split studies by strength or setting; the operator compares by scrubbing
   axes. Sweep strength widely (0.5 / 0.75 / 1.0 / 1.25 / 1.5) before calling a checkpoint weak or
   overcooked. When the schedule has meaningful points (the LR minima of a cosine-with-restarts
   run, the end of a decay), sample those first. Group prompts by theme (one study per prompt set),
   not one study per prompt; use common seeds across a study's prompts so seeds don't multiply.
6. **Report** (format below), then wait for the operator's steer or continue within budget.
7. **Improve this skill** when the loop taught something (see the last section).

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

## Run and study cards

Show every proposed or running training run and sample study to the operator as a card, in
chat, in this shape, so they can see at a glance what will run, why, and when it lands. One card
per training run (or per pair that differs only by seed) and one per study.

**Training card**

| | |
|---|---|
| Run | name, number in the budget (e.g. 11 of 12), status (proposed / running / done) |
| Question | the one thing it answers |
| Changes vs | the reference run, and the one variable changed |
| Params | captions/recipe, rank/alpha, optimizer, LR and schedule (warmup, cycles), steps, batch, resolution, seed, save cadence |
| Expect | the result that confirms the idea, and the one that kills it; evidence grade behind it |
| Test | the study card that judges it |
| Time | training estimate and wall-clock finish; VRAM; what shares the GPU |
| Watch | W&B run name; watcher status |

**Study card**

| | |
|---|---|
| Study | exact Training run and Study strings |
| Question | what the operator decides from it |
| Axes | checkpoints × strengths × prompts × seeds; settings (CFG, steps, sampler, size) |
| Size | image count (new vs reused), ETA and wall-clock finish |
| Look first | the one comparison that answers the question |

Give times as durations plus a clock time in the training host's zone. Update the card, not
prose, when something changes.

## Pitfalls we have hit

- Judging on a pipeline the operator does not use: decisions made on trainer-side samples had
  to be redone in ComfyUI.
- Pipeline divergence: check a new inference path against the model's reference
  implementation before trusting its images (text-encoder taps, first sigma, latent decode).
- A watcher that reads a log shared across attempts reports old failures: one log per attempt.
- A launch script that marks a run done even when training failed: fail loudly.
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
- Working notes, run logs, sample sheets and ratings (touch the dataset, so private): the
  sidecar `.claude-sandbox/research/<spike>/`.
- How we work: this skill and `CLAUDE.md`. Not the global memory tool.

## Improving this skill

This skill is meant to change. When a run, a review or the operator's feedback shows a better
method (a check that would have caught a failure sooner, a better review order, a report the
operator found more useful), edit this file in the same piece of work: add the step or pitfall,
cut what no longer helps, and say in the commit what lesson it encodes. Keep it general to the
repo's aim (no dataset names, hosts or personal details: the repo is public).
