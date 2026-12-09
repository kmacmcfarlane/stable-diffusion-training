---
lane: w3-published-loras
run: 2026-12-08-ideogram4-lora-community-findings
date: 2026-12-08
sources: 24
confidence: uncertain
---
# Published Ideogram 4 LoRAs: training settings and outcomes

## TL;DR
- **The public evidence base is thin.** Out of roughly 25 Ideogram 4 LoRA-like HF repos and a 35-LoRA mirror, only 2 style LoRAs state a full recipe (rank, LR, steps, optimiser, dataset size) on their card. Most cards give nothing. Confidence: well-supported as a statement about absence in what I could reach (E4 at best for every number).
- **Safetensors headers were NOT read.** WebFetch cannot send a Range header and a plain resolve fetch of the one file I tried returned 404. So no `__metadata__` was obtained for any LoRA. Every number below is README or config text, never header metadata, so none reaches E3 for the settings.
- **The only complete style recipe** is block-mission-2004: ai-toolkit, rank 32/32, LR 1e-4, 2500 steps, AdamW 8-bit, 66 images (about 38 steps per image), JSON captions not described, no trigger (E4). A second repo by the same author gives rank 32/32, 1.5e-5, 2500 steps, 65 images, but it is excluded (franchise), so cite only as a count. Relation to E2: **agrees** on rank 32 and AdamW8bit, and 1e-4 is our weak-style LR. No result notes beyond "experimental", so it does not show 1e-4 was good.
- **The two published recipes both use a LR at or below ours (1e-4 or lower).** The only higher LR is a 2e-4 demo command (rank 16/alpha 8, 500 steps, 512 px) in an unofficial repo with no result metrics (E4). Nothing public supports 4e-4. This is **new** (absence), and gives r07's 4e-4 no outside support or contradiction.
- **Trigger placement in published LoRAs is inside the JSON style fields** (`art_style`, aesthetics slot), not as a bare prefix: Ektachrome trigger in `art_style`, zjourney trained "in the aesthetics slot", author D `dvr_arch_tv` in `art_style` (E4/E5). **Agrees** with our phrase-in-style-fields and with the repo rule against bare prefixes. One repo card (the cartoon author cartoon) shows a `custom_subject {json}` prefix in sample prompts only, and the card does not say it is a trigger. Several LoRAs ship with no trigger at all (tarot, block-mission, vintage anime), which are style-always-on LoRAs.
- **No published LoRA trains the unconditional DiT.** Every trainer path found (diffusers example, starter-trainer repo, ai-toolkit users) adds the LoRA to the conditional transformer only (E3 for the diffusers script text; E4 elsewhere). The one unconditional LoRA (ostris) is a memory-saving stand-in for the unconditional DiT, not a style tool. **New**: no outside A/B of uncond-DiT training exists in what I reached.
- **Overtraining reports exist but are inference-side or about a distillation LoRA**: an "Overtraining" thread on the ostris turbotime repo was resolved by the reporter as a ComfyUI setup error (CFG 1 and bypassing the unconditional model), not by training changes (E5). A style-LoRA guide says the style sweet spot is often before the final save, 1000-1750 of 2500 steps (E4/E5, w4's territory). Mild **agreement** with our "isolated good checkpoint" observation, not a match: they say early beats late; we saw one spike.
- **Nobody publicly reports our failure mode** (weak style on transfer subjects at constant 1e-4/2e-4, or trigger-word non-binding). Absence of reports is not evidence the problem is absent (E5 at most).

## Findings

### Method and reach
- HF API search for `ideogram4`, `ideogram-4`, `ideogram_4` returned about 100 repos each, of which LoRA-like: author D, author A (1 multi + 3 single), the tarot author tarot, another author (3), ostris (2) + a re-uploader copies, the yarn-art author yarn-art (fp8/bf16), the inpaint author and another author inpaint, the refiner author zjourney, the cartoon author cartoon, another author, another author, the panorama author panorama (not in search output; opened from the brief), plus the mirror loras-ideogram-4. Source: https://huggingface.co/api/models?search=ideogram4&limit=100 and `?search=ideogram&filter=lora&limit=100` (primary, retrieved 2026-12-08).
- Mirror of 35 LoRAs (mostly Civitai): each folder has `info.txt` and `metadata.json`, but the two I read (delicate-whimsy, outlined-vibrant-illustration) hold no training fields (no ss_*, rank, LR, steps, dataset) and the author gave none. The mirror's REFERENCE.txt states "No learning rate, step count, rank, or overtraining guidance" (third-party summary, secondary). https://huggingface.co/Alex995647/loras-ideogram-4 and `/raw/main/delicate-whimsy/metadata.json`, `/raw/main/REFERENCE.txt` (retrieved 2026-12-08).
- Civitai API was reachable (`/api/v1/models?query=ideogram 4&types=LORA`); first 100k chars scanned: no listing gave rank, LR or steps. Only dataset hints: zjourney 44 film stills (+6 generated for v2), an enhancer LoRA trained at 2048x2048 (not a style LoRA, not cited further). Second page (chars 100000+) not read. Primary, 2026-12-08.
- Exclusions: 5 HF repos (3 named for a franchise or studio-derived character, 2 for a named artist/illustrator, incl. one in that author's set), about 12 mirror entries (studio/franchise/artist/brand names), 1 artist-trained style, all NSFW LoRAs and NSFW-flagged repos (about 6 HF repos plus Civitai NSFW-flagged ones). None cited. Several mirrored Civitai LoRAs carry an NSFW flag on Civitai (including style LoRAs I otherwise might have used); I skipped them.

### Deliverable 1: table

Grades: E3 = published model with its own config/metadata reproducible; E4 = README settings with nothing to check. No row reaches E3 for settings (no header read, no config file in repo), except where noted. "-" = not stated; the "Missing" column names the gaps.

| # | Repo (URL) | Type | Rank/alpha | LR | Steps | Optimiser / scheduler | Res / batch | Dataset | Captions | Trigger (where) | Trainer | Author result notes | Source of fields | Missing |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | https://huggingface.co/jmanhype/block-mission-2004-LoRA-v1-Ideogram-v4 | LoRA | 32/32 | 1e-4 | 2500 | AdamW 8-bit / - | - / - | 66 imgs (17 prompts x 4, generated) | not described; sample prompts descriptive | none ("style-only"); widget prompts start with a name string, card inconsistent | ai-toolkit (flowmatch) | "quite new, still experimental"; recommends strength 0.8-0.9, CFG 7 w/ override 3 | README (E4) | scheduler, res, batch, caption style, outcome metrics |
| 2 | https://huggingface.co/jmanhype/Ideogram-4.0-LoRAs (Ektachrome section) | LoRA | - | - | - | - | - | - | - | `ektachrome` in `style_description.art_style` | - | needs trigger, samples shown | README (E4) | everything but trigger |
| 3 | https://huggingface.co/multimodalart/tarot-ideogram-4 | LoRA | - | - | - | - | - | public tarot deck set; 78 train files seen on dataset repo (a public-domain tarot dataset linked from the model card) | JSON ("trained with json captions") | none | fal.ai Ideogram v4 trainer (hosted) | one sample only | README + dataset tree (E4; dataset itself inspectable, E3 for dataset) | rank, LR, steps, optimiser, res, batch |
| 4 | https://github.com/3xela/ideogram-lora | LoRA | 16/8 | 2e-4 | 500 (also shows 1000) | - / - | 512 / - | example folder (penguin style) | JSON, schema in examples | - | own `ilora train`, nf4 base, `attention_mlp` target preset over 34 layers | base-vs-LoRA grid by checkpoint, no metrics; "unofficial, experimental"; >512 res not validated | README command (E4; the command is reproducible but the outcome is unchecked, so E4) | optimiser, scheduler, batch, trigger, dataset size |
| 5 | https://huggingface.co/linoyts/ideogram4-yarn-art-fp8 (+ -bf16) | LoRA (DreamBooth) | not on card; the diffusers example command uses 16 | not on card; example 1e-4 | repo holds checkpoints 250/500/750/1000 | example: adamw, constant LR, 0 warmup | example: 1024, batch 1 x grad-accum 4 | `Yarn-art-style`: 18 images (HF API) | JSON recommended by card | `yarn art style` (instance prompt) | diffusers `train_dreambooth_lora_ideogram4.py` | none; card is a template with TODO placeholders and empty gallery | card + repo tree (E4); example flags from README_ideogram4 (G for this repo, not confirmed it used them) | actual rank, LR, steps; outcome |
| 6 | https://huggingface.co/tsolful/zjourney-Ideogram4-Krea2-Fantasy-Realism-Refiner | LoRA | - | - | - | - | - | v1 44 curated images, v2 44 film stills + 6 generated | JSON, "aesthetics slot" | `zjourney` (aesthetics slot of JSON; also works without) | - | strength 0.4-0.7 (v1), 0.55 (v2); weak on distant faces; base ambiguous (Ideogram 4 or Krea 2) | README (E4) | all numeric settings, trainer |
| 7 | https://huggingface.co/DeverStyle/Ideogram-4.0-Loras | LoRA set | - | - | - | - | - | - | JSON (per mirror REFERENCE, secondhand) | style trigger `dvr_arch_tv`, in `style_description.art_style` | points to an external video; not stated | sample strength 0.6 model-only; style trigger "experimental and optional" | README (E4) | all settings |
| 8 | https://huggingface.co/Googolplex130/ideogram-cartoon-lora (code: GitHub Ideogram-Cartoon-Lora) | LoRA | - | - | - | - | - | "synthetic source sketches" | JSON-style sample prompts | `custom_subject` prefix in samples only (not stated as trigger) | - | clean game-asset cartoon style; no metrics | README; GitHub README has only `config/*.example.yaml` mentioned, content unseen | all settings |
| 9 | https://huggingface.co/BitPoet/Ideogram4-Inpaint-LoRA | edit/concept LoRA | - (link to an example ai-toolkit job JSON, not opened) | - | best V3 checkpoint at step 6400 | - | - | 1000 image pairs (add/remove/replace) | bbox JSON | none | modified ai-toolkit fork (reference-image tokens) | "most stable so far", V3; earlier small-dataset runs superseded | README (E4) | rank, LR, optimiser; config JSON not read |
| 10 | https://huggingface.co/kayte0342/ideogram4_panorama_lora | LoRA | - | - | - | - | - | ~600 panoramas | - | - | - | 4 samples, no notes | README (E4) | all |
| 11 | https://huggingface.co/ostris/ideogram_4_unconditional_lora | LoRA, not a style | - | - | - | - | - | real-data student-teacher | - | none | ai-toolkit | stand-in for the unconditional DiT; "full unconditional model will likely yield better results" | README (E4) | rank, LR, steps |
| 12 | https://huggingface.co/ostris/ideogram_4_turbotime_lora | LoRA, step-distillation | - | - | possibly about 21500 (inferred from sample filenames, not stated) | - | - | - | - | none | ai-toolkit samples | "good quality in as little as 2 steps with no CFG and no unconditional model"; method unpublished | README (E4) | everything numeric |

Raw source URLs for rows (all primary, retrieved 2026-12-08): READMEs at `https://huggingface.co/<repo>/raw/main/README.md`; repo trees at `https://huggingface.co/api/models/<repo>/tree/main`; https://github.com/3xela/ideogram-lora; https://huggingface.co/api/datasets/Norod78/Yarn-art-style.

Style/concept rows with at least some settings: 1, 4, 5(partial). Eight-row minimum is met only by counting rows with trigger/dataset-only data; I could not raise the number of rows with real recipes.

### Reference recipe (not a published LoRA)
- diffusers `README_ideogram4.md` example: rank 16, adamw, LR 1e-4, constant, warmup 0, 500 steps, 1024 px, batch 1 with grad-accum 4, bf16 with `--disable_training_autocast`; LoRA is added to the conditional `transformer` only; bf16 autocast gives gray or noisy output and fp16 NaN. No overfitting or weak-style warning. https://raw.githubusercontent.com/huggingface/diffusers/main/examples/dreambooth/README_ideogram4.md (primary, retrieved 2026-12-08, commit not pinned; trainer defaults belong to w1).
- A style-LoRA guide on ai-toolkit gives: rank/alpha 16/16 (32/32 for complex styles), LR 1e-4, 2500 steps, adamw8bit, flowmatch linear timestep, 1024, batch 1, 30-60 images, JSON captions, caption dropout 0.05, EMA 0.99, trigger injected by config and "don't bake the trigger word into the caption", save every 250. https://estylon.substack.com/p/training-an-ideogram-4-style-lora (secondary, 2026-12-08; w4 owns the write-up; cited here only because it matches rows 1 and 5). Its outcomes are estimates, not measured.
- fal Ideogram v4 trainer page (tarot's trainer): the llms.txt exposes inference only, no training parameters; a search snippet says default 1000 steps, range 100-40000 (secondhand: search result summary, not opened). w1 covers hosted trainers.

### Deliverable 2: patterns vs our E2

| Dimension | Published evidence | Relation to E2 |
|---|---|---|
| LR band | 1e-4 (block-mission, diffusers example, ai-toolkit guide); 1.5e-5 (one excluded repo, count only); 2e-4 (starter-trainer demo, 500 steps, 512 px). Nothing at 4e-4. (E4) | New for 4e-4 (no support or contradiction). Agrees our 1e-4/2e-4 sits in the published band. Ours were weak, theirs have no outcomes to compare, so the band gives no evidence it works. |
| Steps per image | block-mission 2500/66 = about 38; guide 2500 for 30-60 imgs = about 40-80; diffusers example 500 steps x batch 4 = 2000 samples; yarn-art 18 imgs, 250-step checkpoints up to 1000 (about 55 steps/img at 1000). Ours: 3000/225 = about 13 at r07, 1000/225 = about 4.4 for our spike (E4) | New: published recipes use 3-6x more steps per image than r07 on tiny sets (63-80 images), but our set is 3x larger; per-step count (2500-3000) is similar. Suggests r07's 3000 steps is in range, our 1000-step checkpoints were short by these recipes. |
| Rank | 32/32 (block-mission), 16/16 (guide, diffusers 16), 16/alpha 8 (starter-trainer) (E4) | Agrees with rank 32; alpha-equal-to-rank convention in two sources, we have not stated ours. |
| Optimiser / scheduler | AdamW 8-bit (block-mission, guide); AdamW constant (diffusers example). No cosine anywhere (E4) | Agrees with constant LR and AdamW8bit; no outside evidence about cosine settling to plain output. |
| LoKr vs LoRA | The only LoKr repos I found are excluded (franchise/artist). Public style LoRAs are plain LoRAs | New/no evidence: cannot compare. Count only: LoKr repos exist (3 tagged), all excluded. |
| Unconditional DiT trained | None. Diffusers script and ai-toolkit users train the conditional DiT only; ComfyUI guidance says a LoRA applied to the uncond branch perturbs the negative branch (secondhand via mirror REFERENCE) | New: no outside test; our untested option stays untested. |
| Trigger placement | Inside JSON style fields (Ektachrome, zjourney, author D); several none; guide warns against baking it into captions and injects via config (E4/E5) | Agrees with phrase-in-style-fields and with the bare-word-carries-nothing result. Note the guide's config-injection differs from our per-caption placement. |
| Caption style | JSON for all with a stated format; full vs terse not discussed by any card | New: no outside data on terse-vs-full; our terse-binds, full-leaks finding has no outside counterpart. |
| Dataset size | 18 (yarn-art), 44-50 (zjourney), 65-66 (author A), 78 (tarot), about 600 (panorama), 1000 pairs (inpaint) | Our 225 is mid-range; no outside style LoRA of that size has published settings. |
| Resolution | 1024 (guide, diffusers), 512 (starter-trainer demo) | Agrees (1024). |

### Deliverable 3: failures, overtraining, non-binding
- ostris turbotime discussion "Overtraining" (5 posts): a user finds outputs overcooked even at lower LoRA weight; another user replies that setting CFG 1 and bypassing the unconditional model in the ComfyUI workflow fixed the overbaked images. Distillation LoRA, resolved as inference configuration. https://huggingface.co/api/models/ostris/ideogram_4_turbotime_lora/discussions/3 (primary data; comment content is community, E5; retrieved 2026-12-08). Relation: **new**; hints at the CFG/unconditional pairing mattering (cf. our CFG 1 breaks subjects in both pipelines: partly contradicts, because there CFG 1 was the fix for a CFG-1-distilled LoRA).
- Same repo discussion 4: turbotime "can't work with other loras" (stacking with another LoRA breaks it). https://huggingface.co/api/models/ostris/ideogram_4_turbotime_lora/discussions/4 (E5). Not about style binding.
- zjourney card: weak spot is faces at a distance; author fixes via a v3 dataset (E4). New, and unrelated to our failure.
- Mirror-aggregated third-party notes (secondary; derived from Civitai listings): style LoRAs typically need strength 0.5-0.9; "silent degradation" when LoRA keys or targeting are wrong; patching only one shared model object for both guider inputs "does nothing". The notes say no public A/B of cond-only vs uncond application was found. https://huggingface.co/Alex995647/loras-ideogram-4/raw/main/REFERENCE.txt (E5/G; LLM-written summary, treat as a pointer).
- Civitai Vintage Anime listing: v3 "fixed broken training data" and v3 downloads 549 vs v1 118 (E5; description only).
- Author caveat "experimental" appears on all author A cards. No card reports trigger non-binding or fading style by name. **Absence**: I did not find a card reporting our failure; the base rate of cards with any training data is too low to treat absence as evidence.

## Implications
1. **Do not expect outside confirmation for r08.** No published LoRA states a recipe plus an outcome. r08 should be chosen on E2 evidence, with outside data only as bounds. Wrong if: the Civitai page 2 or mirror `info.txt` files not read hold recipes (I read 2 of 35).
2. **LR 4e-4 (r07) has no outside precedent**; published recipes cluster at 1e-4, with one demo at 2e-4. If r07 trains well, it is new information; if it burns, the guide's advice (earlier checkpoint, 1000-1750 of 2500 steps) is the outside fallback. Wrong if: private recipes at higher LR exist.
3. **Steps per image**: outside recipes run about 38+ steps/img on 18-80 images at 1e-4 and 2500 steps total. Consider that the 1000-step checkpoints (about 4 steps/img) were short, and the one spike at step 1000 may be noise. Needs: r07's 3000 steps (about 13/img) outcome.
4. **Keep the trigger inside JSON style fields** (agrees with outside and our E2); a config-injected trigger (ai-toolkit style) is an untested variant. Wrong if: the guide's config injection differs in tokenisation from per-caption placement.
5. **Unconditional-DiT training stays an open idea** with no outside data; do not cite as a known fix.
6. **Recheck by reading real headers.** To lift any row to E3, read safetensors metadata with a Range request (not possible with this lane's tools). Likely `ss_*`/ai-toolkit fields exist in the author A and ostris files.

## Could not verify
- Safetensors header `__metadata__` for any LoRA: WebFetch cannot send Range headers; one resolve fetch gave 404 (wrong path guess for a file in a subfolder; the right file path was not retried with a corrected URL). No poppler use applies. Costs: all 12 table rows lack E3 grade.
- The the inpaint author `ai-toolkit_example_job_config.json` (linked from its README) was not opened; likely holds rank, LR, optimiser.
- The Ektachrome and the single-repo author A checkpoint files; the author D training video; GitHub the cartoon author example YAML contents.
- Civitai results beyond the first 100,000 characters of one query; only one Civitai query run, so many Ideogram 4 LoRAs there are unseen.
- Whether `ideogram4-yarn-art` used the README_ideogram4 example flags (its tensorboard logs in `logs/` were not opened; they could hold the args).
- The fal trainer default of 1000 steps and 100-40000 range: from a search-result summary only.
- The `.safetensors` of the the panorama author panorama LoRA and the HF discussions on repos other than ostris turbotime (author D has 0; others not checked).
- Exact count of NSFW or excluded Civitai entries.

## Open questions
- Do the ai-toolkit-exported safetensors carry `ss_*`-style metadata? A Range read on `.../*.safetensors` and `ostris/*` would answer (needs curl, outside this lane's tool allowance).
- Do the yarn-art `logs/` events show the loss curve or args? Open the repo's `logs/` directory.
- Civitai pages 2+ and each mirror folder's `info.txt` for recipes (a bounded sweep, 35 files).
- A cond-vs-uncond LoRA A/B: ask in the w4 forum sweep.
- Sibling pointers: trainer defaults and trainer-repo issues belong to w1-trainer-code; ComfyUI merge-vs-bypass differences to w2; guides, Reddit and forum reports to w4.

## Sources
- https://huggingface.co/api/models?search=ideogram4&limit=100 · primary · 2026-12-08 · repo discovery
- https://huggingface.co/api/models?search=ideogram-4&limit=100 · primary · 2026-12-08 · repo discovery
- https://huggingface.co/api/models?search=ideogram_4&limit=100 · primary · 2026-12-08 · repo discovery
- https://huggingface.co/api/models?search=ideogram&filter=lora&limit=100 · primary · 2026-12-08 · LoRA list and dates
- https://huggingface.co/linoyts/ideogram4-yarn-art-fp8 (README, tree) · primary · 2026-12-08 · row 5
- https://huggingface.co/api/datasets/Norod78/Yarn-art-style · primary · 2026-12-08 · 18 rows
- https://raw.githubusercontent.com/huggingface/diffusers/main/examples/dreambooth/README_ideogram4.md · primary · 2026-12-08 · reference command
- https://huggingface.co/multimodalart/tarot-ideogram-4 · primary · 2026-12-08 · row 3
- the HF API tree of the tarot dataset linked from the model card · primary · 2026-12-08 · dataset tree
- https://huggingface.co/jmanhype/Ideogram-4.0-LoRAs · primary · 2026-12-08 · rows 1, 2
- https://huggingface.co/jmanhype/block-mission-2004-LoRA-v1-Ideogram-v4 · primary · 2026-12-08 · row 1
- https://huggingface.co/jmanhype/Ektachrome-LoRA-v1-Ideogram-v4 · primary · 2026-12-08 · row 2
- https://huggingface.co/DeverStyle/Ideogram-4.0-Loras · primary · 2026-12-08 · row 7
- https://huggingface.co/Googolplex130/ideogram-cartoon-lora · primary · 2026-12-08 · row 8
- https://github.com/ChaseC-130/Ideogram-Cartoon-Lora · primary · 2026-12-08 · row 8
- https://github.com/3xela/ideogram-lora · primary · 2026-12-08 · row 4
- https://huggingface.co/BitPoet/Ideogram4-Inpaint-LoRA · primary · 2026-12-08 · row 9
- https://huggingface.co/kayte0342/ideogram4_panorama_lora · primary · 2026-12-08 · row 10
- https://huggingface.co/tsolful/zjourney-Ideogram4-Krea2-Fantasy-Realism-Refiner · primary · 2026-12-08 · row 6
- https://huggingface.co/ostris/ideogram_4_unconditional_lora · primary · 2026-12-08 · row 11
- https://huggingface.co/ostris/ideogram_4_turbotime_lora (README, discussions 3 and 4) · primary/community · 2026-12-08 · row 12, failure reports
- https://huggingface.co/Alex995647/loras-ideogram-4 (README, CATALOG.md, REFERENCE.txt, delicate-whimsy and outlined-vibrant-illustration metadata) · secondary · 2026-12-08 · mirror contents, third-party notes
- https://civitai.com/api/v1/models?query=ideogram%204&types=LORA&limit=50&sort=Most%20Downloaded · primary · 2026-12-08 · listings
- https://estylon.substack.com/p/training-an-ideogram-4-style-lora · secondary · 2026-12-08 · guide config (w4 territory)
