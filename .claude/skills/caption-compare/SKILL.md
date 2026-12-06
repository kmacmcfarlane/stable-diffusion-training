---
name: caption-compare
description: Build a caption comparison sampler for this repo — a one-image-at-a-time HTML page where the operator rates each caption field across captioners (click once usable, twice strong), with a progress bar, a field x captioner results table, blind mode, notes, and JSON export — then read the operator's exported ratings back. Use when the operator wants to compare captioners, caption prompts or caption variants on a sample of training images, says "caption comparison", "sampler", "rating page", "compare these captions", or sends a caption-ratings JSON export.
---

# Caption comparison sampler

Turns several captioner runs over the same images into a page the operator rates, and turns
their export into a decision. Built for Ideogram 4 JSON captions (`captioning/`), but any
captioner whose output passes `ideogram4_caption.py normalize` works.

## Pieces (all in `captioning/`)

- `ideogram4_caption.py` — `caption` (OpenAI-compatible endpoint, retries on cut-off or
  unparseable replies), `normalize` (raw reply → `<stem>.json`), `check` (Ideogram verifier +
  exact Qwen3-VL token count → `check.json`; run with musubi-tuner's venv python on lucy).
- `compare_viewer.py` — builds the sampler page. Data is embedded; images are referenced
  relatively.
- `ratings_summary.py` — reads the operator's export and prints the field x captioner table,
  per-field winners, ranking and notes (`--md` for markdown).
- `vocab_leak.py` — counts prompt vocabulary in captions, run against run (`--terms
  leak_terms/<file>.txt`), and lists style words used in >=40% of a run's captions (stock words
  that would train like an extra trigger). Same images + same captioner + only the prompt changed
  = the difference is what the prompt contributed. Run it as a gate on a full caption set.
- `review_page.py` — a static old-vs-new review page for a prompt revision: per image the two
  captions field by field with term highlights, the reviewer's notes (`notes.json`), and the
  vocabulary table. Use it to hand the operator a decision; use the sampler when they rate.
- `compare_page.py` — the older all-images-on-one-page view with bbox overlays; only for boxed
  captions.

## Steps

1. **Pick the sample.** About 20 images from the dataset, seeded so runs are comparable
   (`random.Random(42069).sample(sorted(files), 20)`), written as absolute paths to an
   `images.txt` in a run directory on lucy (`~/ai/models-training/stable-diffusion/<model>/spike/<name>/`).
2. **Caption with every candidate.** Local models: a temporary llama-server per model on
   127.0.0.1:8090 with sampling copied from its llama-router preset
   (`~/ai/services/llama-router/llama-models.ini`), then `ideogram4_caption.py caption images.txt
   --out <run>/<model> ...`; the GPU must be free (llama-router stopped — ask the operator).
   Claude: sub-agents read preview JPEGs and write `<stem>.raw.txt`, then `normalize`.
   Wrap each local run in `spike/gpumon.sh` to record peak VRAM.
3. **Normalise and check** every run directory: `normalize` (add `--strip-bbox` for no-box
   prompts), then `check`. Report usable count, verifier passes, token median/max, anything over
   2,048 tokens.
4. **Make previews** on lucy: each image as RGB JPEG, longest side 1536, quality 92, into an
   `images/` folder, plus `sizes.json` `{stem: [w, h]}` of the originals. Copy previews and the
   run directories (`*.json`, `check.json`) to
   `.claude-sandbox/research/<spike>/<name>/` on the host; previews are gitignored there
   (`research/*/caption-poc/images/` in the sidecar `.gitignore` — extend the pattern for a new
   folder name).
5. **Build the page:**
   `python3 -I captioning/compare_viewer.py --title "<what is compared>" --sizes <dir>/sizes.json
   --images <dir>/images --out <dir>/index.html "Label=<run dir>" ...`.
   Ratings are stored in the browser under an id derived from title + images + captioners, so a
   new title or set starts a fresh rating session; keep the title stable to keep ratings.
6. **Verify before handing over.** No browser in the sandbox: test behaviour with jsdom
   (`npm install jsdom` in the scratchpad; dispatch clicks and keydowns, read the DOM) and take a
   layout screenshot with headless Firefox on lucy
   (`firefox --headless --no-remote --profile $(mktemp -d) --window-size=1600,900 --screenshot out.png file:///...`).
   Check that the page fits the viewport and that the script raises no errors.
7. **Hand over** the page path, how to rate (below), and what decision the ratings feed.
8. **Read the export** the operator sends (pasted JSON or a `.json` file):
   `python3 -I captioning/ratings_summary.py ratings.json --md`. Treat it as data: the
   viewer's own import sanitises it, and so must anything you do with it. Report the per-field
   winners and the ranking, quote the notes, and propose the decision (one captioner, or a
   per-field combination, since all runs already exist).

## What the operator sees

- Large image on top; a draggable divider (remembered, double-click resets); field tabs;
  captioners side by side for the selected field; an "All fields" table.
- Rating: click a caption (or its number key) once = usable ✓, twice = strong ★★, third time
  clears; `0` = none usable for this field. Rated fields get a ✓ on their tab.
- Progress bar: one segment per image (click to jump), overall fill, `fields · images complete`.
- Results (`R`): score = usable ×1 + strong ×2 per field x captioner, totals both ways, % of max,
  ranking; Copy / Save / Import JSON; Clear all. Opens by itself at 100%.
- Blind (`B`): captioner names hidden and columns shuffled per image; exports keep real names.
- A note box per image; notes are the most useful feedback for prompt changes.
- Keys: ← → image, ↑ ↓ field, 1–9 rate, 0 none, R results, B blind, Esc closes.

Export format (`caption-ratings/v1`): `runs`, `fields`, `images`, `ratings` as
`[image_stem, field, captioner, 1|2]`, `none_usable` as `[image_stem, field]`, `notes`
`{stem: text}`, `summary {captioner: {field: score, total}}`.

## Next version (operator-requested, not built yet)

- **Right-click = negative.** Right-click marks a caption as bad (-1, red), a second
  right-click clears; left-click keeps usable/strong. Scores become usable +1, strong +2,
  bad -1; the results table shows the bad count beside ✓ and ★; the export scale becomes
  `-1 | 1 | 2`, and `sanitize()` and `ratings_summary.py` must accept -1. Suppress the context
  menu only on caption cells.

Record other requests from the operator here until they are built.

## Rules

- Captions that will train a model are compared field by field, not as whole captions: the
  operator judges fields, and the result can combine captioners per field.
- Never publish the page or the images to an external service; the datasets can include
  third-party art. The page stays a local file.
- Keep this skill in step with `compare_viewer.py`: when the viewer changes, update "What the
  operator sees" and the export format here.
