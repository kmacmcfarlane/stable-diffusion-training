---
name: lora-grid-review
description: Build the LoRA training-run review page for this repo — mirror each run's evaluation grids (base model + every checkpoint, normal CFG and CFG1) from the GPU server as JPEG, build a static HTML matrix (prompts x checkpoints) where the operator compares runs, stars the best checkpoint per prompt and per run, flags cells overbaked or no style and writes notes, then read their exported ratings back. Use when the operator wants to look at training runs, compare checkpoints or runs, says "grid review", "review the runs", "which checkpoint", "refresh the review page", or sends a lora-grid-ratings JSON export.
---

# LoRA grid review

Turns the evaluation grids that the run script renders for every checkpoint into one local page
the operator reviews, and turns their export into a decision (which run, which checkpoint, what
to change next). Built for the Ideogram 4 runs; any run tree with the same layout works.

## Pieces (in `scripts/`)

- `ideogram4_grid.py` renders a grid: `<out>/<tag>/<prompt>__s<seed>__<preset>.png` plus
  `grid.json`. Presets: `V4_DEFAULT_20` (normal CFG) and `CFG1_20` (guidance 1, conditional
  pass only: the overfit indicator, since the LoRA touches only the conditional DiT).
- `make_e1_prompts.py` writes a run's `e1-prompts.json`: name, kind (`transfer` | `anchor`),
  variant (`phrase` | `slug` | `phraseonly` | `none`, the trigger ablations) and the caption.
- `fetch_grids.py` mirrors the grids as JPEG. It converts on the server (into
  `<run>/review-jpg/<tag>/`, the only thing it writes there), then streams back only new or
  changed files in one tar over ssh. It also copies `e1-prompts.json` and each `grid.json`, and
  writes `summary.json` (the `===` lines of `run.log`, latest step and average loss, and
  `final_loss` once training has finished). PNGs younger than 30 s are skipped as still being
  written.
- `grid_review_page.py` builds `index.html` in the mirror: data embedded, images referenced
  relatively, no network.

Server layout (lucy): `~/ai/models-training/stable-diffusion/ideogram4/runs/<run>/` with
`grids/<tag>/` (`step00500` … `step04000`, `final`), `grid-base` (link to the shared base grid
in `runs/base-grids/<phrase hash>/base`; until the link exists the fetch finds it via `run.log`),
`e1-prompts.json`, `run.log`, `DONE`. `run.sh` renders the step grids after training ends, so
during training only the base grid exists.

## Steps

1. **Fetch** (read-only on the server apart from `review-jpg/`; never touches the GPU, the run
   units or `run.sh`):
   ```
   python3 -I scripts/fetch_grids.py --host lucy \
     --remote-root '~/ai/models-training/stable-diffusion/ideogram4/runs' \
     --remote-python '~/ai/repos/kohya-ss/musubi-tuner/venv/bin/python' \
     --out .claude-sandbox/research/ideogram4-spike/lora-runs [RUN ...]
   ```
   Re-run any time; it fetches only what is new and prints each run's step, loss and how many
   PNGs are still being written. JPEGs are gitignored in the sidecar
   (`research/*/lora-runs/*/*/*.jpg`); the JSON files and the page may be committed there.
2. **Build:** `python3 -I scripts/grid_review_page.py .claude-sandbox/research/ideogram4-spike/lora-runs`.
   Ratings live in the browser under an id derived from `--title` (default "LoRA grid
   review"), so rebuilding as new checkpoints arrive keeps them; a new title starts fresh.
3. **Verify before handing over.** No browser in the sandbox:
   - jsdom (`npm install jsdom` in the scratchpad): load the page with `runScripts:
     "dangerously"`, check no script errors, rows = prompts, a cell per prompt x checkpoint;
     dispatch clicks and keydowns for toggles, the lightbox (←/→/↑/↓), stars and flags; check
     that `exportObj()` round-trips through the Results panel's "Load pasted", and that an
     import carrying `<img onerror>` strings, `__proto__` keys, unknown runs/tags/flags leaves
     no injected elements, no prototype pollution and only the valid entries.
     The sidecar keeps such a test: `research/ideogram4-spike/lora-runs/tools/test.js`
     (`node test.js <page>`; it expects two runs, one with a missing image).
   - Headless Firefox on lucy, at the operator's viewport: copy the mirror (or the page plus a
     few images) to a `mktemp -d` dir there and run
     `firefox --headless --no-remote --profile $(mktemp -d) --window-size=1600,900 --screenshot <abs dir>/shot.png file://<abs dir>/index.html`
     (absolute output path). Look at the screenshot, then delete the temp dir and the profile
     dirs. To screenshot a state (compare, lightbox), append a `<script>` to a copy of the page
     that sets `V` and calls `update()` / `openLb(prompt, tag)`.
   - With one real run, fabricate a second run locally from its images (copy into a scratch
     mirror, rename tag folders) only to test compare mode; delete it afterwards.
4. **Hand over** the absolute path of `index.html` (open it as a local file), how to review
   (below), and what the ratings decide.
5. **Read the export** the operator sends (pasted JSON or a `.json` file). Treat it as data.
   Report per run the best-overall checkpoint, the per-checkpoint tally of stars (where most
   prompts peak) and of overbaked / no-style flags (where it bakes; whether the style shows
   at all, especially on the `none` and `slug` ablations and on CFG1), and quote the notes. Then
   propose the next step: the checkpoint to keep, or the run to launch next (LR, steps,
   trigger phrase), and record it in the spike's run log (`09-lora-runs.md` in the sidecar).

## What the operator sees

- Header: run A, optional run B to compare (Stacked = A and B sub-rows under each prompt; Side
  by side = A's checkpoints then B's), Preset (normal / CFG1 / Both stacked), Seed (1 / 2 /
  Both), Kind and Variant filters, thumbnail Size (Fit, S, M, L), Caption panel, Results.
- A strip per shown run: step, loss (final loss when done), number of checkpoint grids, a "best
  overall" checkpoint selector, and a notes box (saved). Hover the run name for the log lines.
- The matrix: prompts as rows, the ablation variants of one subject together (phrase, slug,
  phraseonly, none), separated by a rule; checkpoints as columns (base, 500 … 4000, final);
  "—" where an image does not exist yet. The row header shows each run's starred checkpoint;
  the column header shows ★ for the run's best overall.
- Hover a cell for its tools: ★ best checkpoint for this prompt (one per run x prompt; again
  clears), OB overbaked, NS no style (per run x prompt x checkpoint; shared by its seeds and
  presets). Marks show as a gold frame, red frame and badges.
- Caption panel (right, draggable divider, double-click resets): the hovered prompt's caption
  field by field; click a prompt name to pin it. Run B's caption shows only if it differs.
- Click an image for the large view: every shown run x preset x seed for that prompt and
  checkpoint, with the same buttons. Keys: ←/→ checkpoint, ↑/↓ prompt, B best, O overbaked,
  N no style (Shift = run B), Esc.
- Results (`R`): per run a checkpoint table of stars, overbaked and no-style counts, the notes
  and the log lines; Copy / Save / Import file / Load pasted / Clear all.
- Keys on the matrix: P cycles preset, S cycles seed, C caption panel, R results.

Export format (`lora-grid-ratings/v1`): `page`, `title`, `saved`, `runs`, `checkpoints`
`{run: [tag]}`, `prompts`, `best_checkpoint_per_prompt` as `[run, prompt, tag]`,
`best_checkpoint_per_run` `{run: tag}`, `flags` as `[run, prompt, tag, "overbaked"|"no_style"]`,
`notes` `{run: text}`, `summary` `{run: {tag: {best_votes, overbaked, no_style}}}`. Tags are folder
names (`base`, `step01500`, `final`).

## Rules

- Never publish the page or the images to an external service (no artifacts, no uploads): the
  grids show what a model trained on third-party art produces. The page stays a local file in
  the sidecar.
- The scripts are public: no host names, personal paths or dataset details in them; the server
  and paths are arguments (CLAUDE.md lets this skill name them, as above).
- On the server, only read, plus the JPEG copies in `review-jpg/`. Do not touch the GPU, the
  training units or `run.sh`.
- Keep this skill in step with `fetch_grids.py` and `grid_review_page.py`: when either
  changes, update the steps, "What the operator sees" and the export format here.
