# Formats: cards, plans and notes

How experiments are shown to the operator in chat (cards), agreed (plans), and recorded (notes).
Free prose is always allowed: before tables, in Notes cells, after tables. The formats carry the
minimum; insight and context go around them.

## The store

Notes live in `.run-notes/` at the main checkout (`$CLAUDE_SANDBOX_PROJECT_DIR/.run-notes`, not a
worktree path). It is git-ignored by this public repo and is **its own git repo**: commit there
after each change (`git -C .run-notes add -A && git -C .run-notes commit -m "..."`). It may describe
private data, so nothing in it is copied into checked-in files; generalisable lessons go to `kb/`.

```
.run-notes/
  INDEX.md                    generated from front matter (scripts/run_notes_index.py)
  plans/<YYYY-MM-DD>-<slug>.md
  <model>/
    NOTES.md                  cross-cutting facts (pipeline, prompt files, viewer names)
    runs/<run>.md
    studies/<study>.md
```

## Shared vocabulary

- **Status** (plans, runs, studies): `proposed → approved → running → trained → sampled → reviewed`,
  or `failed` / `abandoned` at any point. Studies use `running` for rendering and `sampled` for
  viewable. A run is `sampled` when all its listed studies are viewable, and `reviewed` once the
  operator has looked. A plan is `reviewed` when all of its runs are.
- **Grade:** `E2` = agent's or sampler session's judgement; `E1` = verified by the operator
  (`kb/KB.md` § Evidence grades).
- **Basis:** on a card, what the proposal rests on (our runs, the operator's practice, outside
  reports, theory). Not the same thing as a grade.
- **Config:** a named training config: every training setting except the dataset and the seed,
  so it can be reused on another dataset. Example: `phrase-cos4-2e-4`. Runs with the same config
  and dataset that differ only by seed are **replicates**. Under a constant LR, total steps and save
  cadence don't change the trajectory, so constant-LR runs that differ only in length or saves
  share a config; with any decaying schedule, length is part of the config.
- **Fixed param order, training:** LR (peak) → schedule (cycles, min LR) → warm-up → steps / epochs →
  captions → timestep sampling → caption dropout → resolution → batch (effective) → optimizer →
  rank / alpha → seed → save cadence → footer.
- **Fixed param order, studies:** runs → checkpoints → strength → prompts → seeds →
  template / preset → CFG → size.
- **Focus:** bold the param names the run or study is about. Notes on a changed row start
  `was <old>`. The order never changes per run.
- **Footer:** one line, "Unchanged from <ref>: …", for settings equal to the reference and
  rarely changed (target modules, precision, grad clip, model file, trainer commit). A footer
  setting the run is about moves into the table.

## Training card (chat; frozen as a run note's Overview)

Replicates (same config, different seed) share one card in chat (`Seed | 7 / 42 | r11 / r12`); each gets its own note.

```markdown
**Training card — `r11-phrase1-cos4-lr2e-4-seed7` (+ `r12-…-seed42`) · runs 1-2 of 2 in plan `2026-12-13-cosine-minima` · proposed**

- **Question:** do checkpoints at the LR minima of a 4-cycle cosine land the target on purpose rather than by luck?
- **Reference:** `r09-phrase1-lr2e-4-seed7` (best light checkpoint, step 400)
- **Confirms:** minima strengthen steadily; r11 ≈ r12 at each minimum. **Kills:** minima plain, or seeds differ as before.
- **Basis:** the operator's past practice + general theory; nothing style-specific published.
- **Test:** study `i4-e6-cosine-minima`; look first: showcase at 1.0, r11 vs r12 at each minimum.
- **Duration (alone):** ~50 min each; ~25 GB VRAM. Timeline in the plan.
- **Watch:** W&B `<project>/<run>`; startup + finish watchers.

| Param | Value | Notes |
|---|---|---|
| LR (peak) | 2e-4 | averages 1e-4 over a cycle |
| **Schedule** | cosine with restarts, 4 cycles, min 0 | was constant |
| **Warm-up** | 50 steps | was 0 |
| Steps / epochs | 1600 / 7.1 | was 1500; LR minima 400/800/1200/1600 |
| Captions | phrase, v3.2, 225 img | |
| Timestep sampling | trainer default | |
| Caption dropout | 0 | |
| Resolution | 1024 | |
| Batch (effective) | 1 | |
| Optimizer | AdamW 8-bit | |
| Rank / alpha | 32 / 32 | |
| **Seed** | 7 / 42 | r11 / r12; reruns don't reproduce |
| Save cadence | every 50 | |

Unchanged from r09: all linear targets, bf16, grad clip 1.0, model file, trainer commit.
```

## Study card

```markdown
**Study card — `i4-e6-cosine-minima` · plan `2026-12-13-cosine-minima` · proposed**

- **Question:** which minimum is nearest the target, and do the seeds agree?
- **Look first:** showcase at strength 1.0, r11 vs r12 at each minimum.
- **Stages:** 1 canary (showcase + portrait @1.0, seed 420, each minimum as it lands; 8 images, part of the grid);
  2 full grid after training; 3 reserve (extra checkpoints or strengths if stage 2 is unclear).
- **Size:** 2 runs × 4 checkpoints × 4 strengths × 4 prompts × 2 seeds = 256 new + 8 base (reused) → ~1 h 45 at ~150/h.

| Param | Value | Notes |
|---|---|---|
| **Runs** | r11 / r12 | exact viewer strings in the study note |
| **Checkpoints** | 400 / 800 / 1200 / 1600 | LR minima |
| **LoRA strength** | 0 / 0.5 / 0.75 / 1.0 / 1.25 | 0 = base |
| Prompts | showcase + 3 voice | prompt file in the study note |
| Seeds | 420 / 42069 | |
| Template / preset | default, 20 steps, euler | |
| CFG | 7 → 3 from 70% | |
| Size | 1456² | |
```

## Plan (`plans/<date>-<slug>.md`); the operator's go approves its budget

```markdown
---
plan: 2026-12-13-cosine-minima
status: proposed
approved: null            # "2026-12-13: <operator's words, verbatim>"
go: {}                    # per-run launch tokens, verbatim: {r11: "2026-12-14 09:10 'go r11'"}
runs: [r11-phrase1-cos4-lr2e-4-seed7, r12-phrase1-cos4-lr2e-4-seed42]
studies: [i4-e6-cosine-minima]
---
# Plan: <title>

**Goal.** (prose)

**Where we are.** (prose; links to run and study notes)

**Experiments.** (training cards, study cards)

**Timeline.** train r11 22:15-23:05 → train r12 23:05-23:55 → study 23:55-01:40 → reviewable ~01:40 (host time).

**Budget**

| Item | Approved | Spent |
|---|---|---|
| Training runs | 2 (~1 h 40 GPU) | 0 |
| Sampling, fixed | 264 images (~1 h 45) | 0 |
| Sampling, reserve | 100 images (~40 min) | 0 |
| Window | ends ~02:30 host time | |
| Not covered | <what needs a new ask> | |

Re-ask when: exceeding the reserve, adding a training run, changing the question, or overrunning
the window. Reserve use is logged in the study note.

**Decision points.** if X → Y; if Z → stop and ask.

**Out of scope.** …
```

## Run note (`<model>/runs/<run>.md`)

Add each body section only when it has content. Front-matter keys follow the fixed param order.

```markdown
---
run: r11-phrase1-cos4-lr2e-4-seed7     # immutable id = W&B name = LoRA folder
model: ideogram4
plan: 2026-12-13-cosine-minima
status: proposed
ref: r09-phrase1-lr2e-4-seed7
config: phrase-cos4-2e-4
changes: {sched: "constant -> cosine 4 cycles", warmup: "0 -> 50", steps: "1500 -> 1600"}
lr: "2e-4"
sched: cosine_with_restarts
cycles: 4
min_lr: 0
warmup: 50
steps: 1600
captions: phrase-v3.2
timesteps: default
cap_drop: 0
res: 1024
batch: 1
optimizer: adamw8bit
rank: "32/32"
seed: 7
save_every: 50
studies: [i4-e6-cosine-minima]
best: []              # [{step: 1200, strength: 0.75}]
verdict: null         # operator's one line
grade: null           # E2 | E1
verdict_date: null
planned: 2026-12-13
started: null
ended: null
wandb: <project>/<run>
launched_on: null      # the token, verbatim, and the card version it was given against
---
# r11-phrase1-cos4-lr2e-4-seed7

**TLDR**
- **Changing:** …
- **Why:** …
- **Expect:** …
- **Result:** (when known)

## Conclusions and verdict
## Operator feedback        (dated, verbatim, E1)
## Overview                 (training card as approved; frozen; "Corrected, see Log <date>" if the run deviated)
## Config and log           (exact command, trainer commit, start/end, s/it, peak VRAM, incidents)
## Results                  (per study: link + this run's one-line outcome; measurements)
## Todo
```

## Study note (`<model>/studies/<study>.md`)

```markdown
---
study: i4-e6-cosine-minima
plan: 2026-12-13-cosine-minima
status: proposed
runs: [r11-phrase1-cos4-lr2e-4-seed7, r12-phrase1-cos4-lr2e-4-seed42]
viewer_runs: ["ideogram4_<run>_<run>", …]     # exact strings from the sampler
prompts: <prompt file>
template: <template>
images: {planned: 264, new: 0, reused: 0, reserve_used: 0}
verdict: null
grade: null
verdict_date: null
---
# i4-e6-cosine-minima
**TLDR** (looking at / why / expect / result)
## Findings                 (cross-run comparisons)
## Operator feedback
## Overview                 (study card as approved)
## Log                      (queue order, reserve use, failures)
```

## LoRA card (`lora-card/1`): one per shipped checkpoint

A Markdown file next to each shipped `.safetensors`, with the same stem. Front matter is for tools
and agents; the body opens with what the operator needs, and detail moves lower. Bump the card version
when the format changes.

```yaml
---
card: lora-card/1
name: <lora line>                 # e.g. <trigger>-<model>
version: 0.3.0                    # semver of the LoRA line
status: current                   # current | superseded | experimental | withdrawn
released: YYYY-MM-DD
supersedes: 0.2.0                 # superseded_by: on older cards
file: <file>.safetensors
sha256: <hash>
size_mb: <n>
base: {model: <family>, files: [<base weights>], apply_to: <e.g. conditional-dit>}
use: {strength: {default: 0.75, range: [0.75, 1.0]}, cfg: "<schedule>", steps: "<sweeps / finals>",
      sampler: "<sampler, scheduler>", resolution: <WxH>, trigger: <required | optional>}
dataset: {id: <generic name>, version: "<images version>+<captions version>+<recipe>", images: <n>,
          manifest: <path>, manifest_sha256: <prefix>}
training: {run: <run id>, step: <n>, trainer: <name@commit>, config: <config label>}
verdict: {grade: E1, quote: "<operator, verbatim>", date: YYYY-MM-DD}
license: <base-model licence>
---
```

Body, in this order:
1. Title line with the version and status.
2. **In one line**: what it does, the best strength, and what it replaces.
3. **Quick start**: a settings table; how to prompt so the style shows.
4. **Verdict**: the operator's words.
5. **Examples (click)**: `file:///A:/…` links to study folders.
6. **Known limits**.
7. **What changed** since the previous version.
8. `---` then **For agents**: full training config, note and study links, hashes, telemetry, changelog.

## Dataset versions and manifests

Version a training set as `<images version>+<captions version>+<recipe>`, e.g. `v0.3+ideogram4-cap-v3.2+phrase`.
Image versions follow the operator's own dataset tags. Write a manifest per version under
`<dataset>/manifests/` (JSON: every image and caption file with its sha256, plus a manifest hash), and cite it on
every run note and LoRA card. A change to images, captions or recipe is a new version.

**Run and output names carry the dataset version** (operator rule, 2026-12-15): end every new run name, and so its
LoRA folder, checkpoint files and W&B run, with `-ds-<images version>`, e.g. `r16-phrase1-cos4f-lr1.2e-4-seed42-1456-ds-v0.3`.
Shipped LoRA file names carry it too (`…-ds-v0.3.safetensors`). Earlier runs (r01-r15) are all `ds-v0.3`.
