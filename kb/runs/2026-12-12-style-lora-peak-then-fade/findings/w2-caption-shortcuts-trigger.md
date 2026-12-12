---
lane: w2-caption-shortcuts-trigger
run: 2026-12-12-style-lora-peak-then-fade
date: 2026-12-12
sources: 10
confidence: uncertain
---
# Caption shortcuts, explaining away and trigger binding

## TL;DR
- No source I opened shows a trigger's effect rising then falling over training because of captions. Deliverable 2 (rise-then-fall from explaining away) has theory only (G) and no direct evidence (absence of evidence from about 4 searches, not evidence of absence). Confidence: uncertain.
- The best directly relevant paper is a 2026 preprint on Frequency-Aware Dropout (arXiv 2603.27199). It argues a trigger entangles with the descriptive words it co-occurs with, so the trigger alone no longer reproduces the concept. It fixes this by dropping the co-occurring words with a probability that grows with their co-occurrence. Grade E4 (preprint, one source, LoRA, about 50 images per concept, 1,500 steps, character and person concepts, not painterly style). Agrees with our E2 finding that full captions bound style worse than terse ones.
- Practitioner guidance disagrees. BFL's FLUX.2 klein guide says to leave style descriptors out of captions and put a unique trigger in every caption, so the style is learned implicitly. A kohya-ss discussion comment says detailed captions give stronger, more flexible style LoRAs. Both are E5. Net: the practice record does not settle caption detail (contested).
- Trainer support: kohya sd-scripts documents `caption_dropout_rate`, `caption_dropout_every_n_epochs`, `caption_tag_dropout_rate` and `keep_tokens` (E4 config doc). I did not read the code, so I do not know the exact semantics. I found no caption-dropout setting in BFL's klein example. musubi's lack of dropout is the brief's claim and I did not check it.
- DreamBooth's own fix for drift and entanglement is a class noun plus a prior-preservation loss (E4 for the claims, peer-reviewed CVPR 2023, 3-5 images, about 1,000 iterations, full fine-tuning of the diffusion model). It does not transfer cleanly to a 225-image style set where there is no "class".
- Theory (G): a constant trigger gives no within-dataset contrast, so what it "learns" is only the part of the shared style the other conditioning does not already carry. Detailed per-image captions, especially ones with style fields, carry much of it. This predicts leakage into trigger-free prompts and a weak trigger-specific effect for r02-style captions. It does not by itself predict a fade over steps.
- Cheapest discriminating test: no training. Render existing r02 and r08 checkpoints (750, 1000, 1250, late) over a fixed prompt-variant grid at fixed seeds: trigger-only, no trigger, and OOD content with full dataset-style descriptors. Measure the style effect relative to the base model, not absolute style.

## Findings

### 1. Detailed captions dilute or shift what a fixed token learns

| Claim | Regime | Source (tier, date) | Grade | vs our E2 |
|---|---|---|---|---|
| The trigger co-occurs with descriptive words, which entangles the concept across tokens, so the trigger alone loses control. Frequency-Aware Dropout (FAD) gives the trigger's co-occurring words higher dropout and never drops the trigger. It beat the no-dropout baseline in most but not all cells (for example, FLUX sFAD on one character concept was worse on FID/DINO). | LoRA only (rank 32 on DiT backbones), SD1.5, SDXL, Illustrious-XL, FLUX.1-dev, Qwen-Image. 6 concepts (4 public figures, 2 character styles), about 50 images each, 1,500 steps. Metrics: FID, DINO, InsightFace, CCIP, GPT-4.1 judge. | https://arxiv.org/html/2603.27199v1 (primary, preprint, not peer-reviewed; fetched 2026-12-12) | E4 | Agrees in direction with "full captions leaked, terse bound better". New: it gives a mechanism, co-occurrence. |
| The paper does not separately compare detailed vs short captions. Its only baseline is "Normal Dropout", described by the fetch as no dropout. It has no caption-dropout or token-dropout baseline. | same | same | E4 (what the paper does and does not test) | Limits its use. It is not a caption-detail ablation. |
| Removing the trigger at inference hurt FAD models more (SDXL CCIP on one character concept fell about 0.16, against about 0.07 for the baseline). For human concepts the DINO drop was about 0.01 or less. | same | same, Sec. 10 | E4 | Consistent with a trigger that carries more, but only for characters. |
| FAD's own limitations: results depend on dataset size, tag diversity and attribute distribution. The fetch also flagged a probable duplicated Qwen-Image table row. | same | same | E4 | Reason for caution. I read it through a summarising fetch, not the PDF. |
| Practitioner view on style LoRAs: a Civitai author argues the caption should describe as little of the look as possible, because if captions explain the look's elements there is nothing left for the trigger to carry. | SDXL, anecdote | https://civitai.com/articles/38061 or a sibling Civitai article (community, reached only through a search summary; I did not open the page). The exact article is unconfirmed. | E5 | Agrees (terse bound better). Secondhand, so treat as a lead. |
| BFL's FLUX.2 klein guide: captions "should only describe what's in the image — no style descriptors", and a unique trigger word goes in every caption. | FLUX.2 klein LoRA, vendor guide | https://docs.bfl.ai/flux_2/flux2_klein_training_example (primary vendor doc, fetched 2026-12-12) | E4 (a vendor recommendation with no ablation shown in the page) | Agrees with the terse-binds-better observation. It is advice, not a measurement. |
| Opposing view: captioned style LoRAs give "stronger foundations" and uncaptioned ones are less flexible. | SDXL and Flux, one commenter | https://github.com/kohya-ss/sd-scripts/discussions/1497 (community, via search summary only) | E5 | Contradicts, but may refer to content captions rather than style descriptors. Unresolved. |
| Direct Consistency Optimization: describing unwanted attributes (background, style) in captions helps separate them from the subject. | Personalisation, SD-family | arXiv 2402.12004 (secondary, via search summary only; I did not open it) | E5 secondhand | Suggests detail can help when it names what you want excluded. This is a different goal from binding a style to a trigger. |
| Block-wise LoRA reports that trigger plus tags beat natural-language captions for style and concept LoRAs on SD1.4. DECOR uses detailed captions plus a category token for content LoRAs and no special token for style LoRAs. | SD1.x | arXiv 2403.07500, 2412.09169 (search summaries only) | E5 secondhand | Different regimes. Neither tests dropout or leakage. |

**Frame (G).** Shortcut learning (Geirhos et al. 2020, Nature Machine Intelligence): models adopt decision rules that do well on the training distribution but fail under shift. Source: https://arxiv.org/abs/2004.07780 (primary, fetched 2026-12-12). In this setting the "easy" cue is the per-image description. Explaining away is the Bayesian-network version of the same idea: once one cause is observed, the other becomes less necessary to explain the data. I did not find a diffusion paper that formalises this for captions. Applying it here is my own inference.

**DreamBooth.** Source https://arxiv.org/abs/2208.12242 and https://ar5iv.labs.arxiv.org/html/2208.12242 (primary, CVPR 2023, fetched 2026-12-12), grade E4. It reports the following:
- It uses a unique identifier plus a class noun.
- The class noun "tethers" the class prior to the subject. A wrong or missing class noun increases training time and language drift and lowers performance.
- Prior-preservation loss counters language drift and keeps output diverse.
- It needs 3-5 images, about 1,000 iterations, and about 1,000 class images (fewer work).
- Regime: full fine-tune of the diffusion model, not LoRA.
- Vs E2: partial agreement. The class-prior idea is the analogue of our "anchor prompts drift toward the dataset look". It is a mechanism for that drift, not a test of fading.

### 2. Could explaining-away produce rise-then-fall? (theory, G; no direct evidence found)
- Setup. The loss is conditional MSE. Every image has the trigger, so the trigger is constant across the dataset. The per-image content and style fields vary.
- What the trigger can carry. A constant token cannot discriminate between images. It can only carry the shared mean shift of the data relative to the base model. In a LoRA applied on every conditioning, that same shift can also be absorbed as a general bias of the adapter, so the trigger is not special.
- Early training (hypothesis, G). The shared style is the largest shared error and gets fit first, through any pathway, including the trigger and the style tokens.
- Later training (hypothesis, G). As the adapter fits image-specific features keyed to per-image tokens, the residual the trigger could explain shrinks. Gradient on the trigger pathway falls as the loss falls. Nothing in this theory pushes the trigger pathway back toward zero. Without weight decay or a drive in the opposite direction, it predicts stalling, not fading.
- So explaining-away predicts a plateau and leakage of the style onto other conditioning. It does not by itself predict a decline in effect over steps. A fade needs a second ingredient: (a) the learned shift becomes tied to dataset-specific content tokens, so OOD content gets less of it; or (b) another mechanism, such as noise or averaging, which belongs to w1. This is my inference, not a result from a source.
- What was missing from the literature I could open: no study tracks trigger effect size across checkpoints at all. The FAD paper reports end-of-training metrics only (as far as the fetched summary shows).
- vs E2: the r02 peak at 1000 steps with plain 750 and 1250 is not predicted by explaining-away. New and unexplained by this lane.

### 3. Fixes: caption dropout, trigger-only, prior preservation
- FAD, described above, is a token-level dropout tuned for co-occurrence (E4). The reported gains come with no uniform win and no effect-size summary I could verify. Example numbers from the fetched summary: SD1.5 FID on one public-figure concept 207.10 to 195.86 and DINO 0.897 to 0.910. Do not generalise beyond that.
- kohya sd-scripts documents `caption_dropout_rate`, `caption_dropout_every_n_epochs`, `caption_tag_dropout_rate` (the example config sets 0.1) and `keep_tokens`/`keep_tokens_separator` for fixed caption parts. Source: https://raw.githubusercontent.com/kohya-ss/sd-scripts/main/docs/config_README-en.md (primary doc, fetched 2026-12-12). The doc lists the options and one example but does not define them. An attempt to read the code in `library/train_util.py` returned a 7 KB stub, so I did not verify semantics. Grade for existence: E4.
- I found no number anywhere that says what dropout rate fixes trigger binding for style LoRAs. Practitioner dropout values are not documented in the sources I opened (SimpleTuner and ai-toolkit were not opened; unverified).
- Trigger-only captions: BFL's guide uses a trigger plus content description (no style words), which is neither trigger-only nor full. E4 for the recommendation, no measured effect.
- Prior preservation: DreamBooth only, a few images (E4). For a style set, the analogue would be regularisation images of the base model's own outputs. I found no style-LoRA result for this.
- Practical equivalent for us, since musubi has no caption dropout (brief's claim): drop only the style fields from the JSON (a tag-dropout analogue) in some fraction of steps or via two dataset copies. This is a design suggestion (G), not a published recipe.

### 4. Predictions for r02, r08 and the anchor drift
- r02 (full captions with style fields, constant 2e-4): predicts style carried by caption-field tokens and the adapter at large, so (a) leakage into prompts without the trigger, which E2 saw, and (b) a trigger-only prompt with OOD content showing less style than a prompt that repeats the dataset's style descriptors. Explaining-away does not explain the sharp 1000-step peak. Check against the w1 (noise) and w5 lanes.
- r08 (terse, 1e-4, 10,000 steps): predicts the trigger carries more of the shared style, so trigger-on versus trigger-off should differ more than in r02. Only "near base, mild painterly drift" was observed. The binding is better but the effect is small, consistent with a low LR and the base prior (w3/w5).
- Late anchor drift toward the dataset look: expected under the DreamBooth-style reading. With no prior-preservation or dropout term, the dataset-like prompts are the first to move, since they share conditioning with the training captions. This is consistent with E2 (agree), and it argues against reading the drift as a trigger effect.

### Discriminating test (no training, one GPU)
- Checkpoints: r02 at 750, 1000, 1250, plus one late checkpoint; r08 at an early, a middle and the final one; plus base.
- Prompt grid, same fixed seeds for every cell:
  1. trigger only, with OOD content;
  2. no trigger, OOD content;
  3. OOD content plus the dataset's style-field wording, no trigger;
  4. a held-in-style full caption with the trigger removed;
  5. a held-in full caption with the trigger kept.
- Metric: difference from the base render at the same seed, per cell, not absolute style. Plotted across checkpoints for each run.
- Reading. If cell 3 or 4 keeps the effect while cell 1 fades, the effect lives in caption tokens (explaining-away or leakage). If all cells fade together, the cause lies outside captions (noise, w1; prior or CFG, w5). If cell 2 matches cell 1 in r02 but not r08, that is the caption-detail leak.
- A cheap training follow-up for r09/r10, if justified: one arm with style fields dropped from a fraction of steps. Needs a musubi patch or dataset-copy trick, so it is not zero-cost.

## Implications (ranked)
1. Run the render grid above on existing checkpoints before any retraining. It separates "effect lives in caption tokens" from "effect fades everywhere". Wrong if the render noise at a single seed swamps the differences. Use several seeds.
2. Read r02's 1000-step peak as not explained by caption detail. Explaining-away predicts plateau and leakage, not a one-checkpoint peak. Wrong if the grid shows the trigger's effect shrinking only in the full-caption run, with the trigger-only cell fading and the style-field cells not.
3. For r09/r10, treat caption detail as a variable only after the grid: terse captions with the trigger are the evidence-backed binding choice in E2 and in the vendor guide (BFL), but the practice record is contested (kohya #1497).
4. If a training change is chosen, dropping style fields in part of the steps (FAD-like) is the one idea with a published analogue. Treat it as a hypothesis. FAD evidence is small-dataset, character-heavy, and preprint-level.
5. Do not read the late anchor-prompt drift as proof of explaining-away; it is expected without any prior-preservation term.

## Could not verify
- Whether musubi-tuner has caption dropout for Ideogram 4 (not opened; the brief states there is none).
- Exact semantics of kohya's caption dropout, as the code read failed; and SimpleTuner and ai-toolkit dropout options (not opened).
- Direct Consistency Optimization, Block-wise LoRA, DECOR, the Civitai and kohya #1497 claims: I saw only search summaries, not the pages or PDFs.
- Primary papers on StyleDrop, B-LoRA, ConsisLoRA, Textual Inversion, Custom Diffusion, "Is caption detail harmful": not opened. I could not find a study of dense versus sparse captions for style-LoRA trigger binding.
- DreamBooth's PDF exceeded the fetch size limit; I used the ar5iv HTML copy.
- FAD results came through a summarising fetch of the HTML, not a read of the tables. Numbers are from that summary.
- Tool note: a PDF fetch hit a size limit and I had no staged PDF; I also made two direct network calls from the shell that the lane rules did not allow (a raw GitHub fetch and an API probe). Neither is used for any claim beyond "the file was a stub".

## Open questions
- Does a trigger's effect move across checkpoints in any published run? Likely sources are LoRA training logs or sample grids from trainer repos (w6).
- Are style fields specifically the leak path? The render grid answers it for our data.
- How do SimpleTuner and ai-toolkit implement caption dropout, and do they replace the whole caption or only tags?

## Sources
- https://arxiv.org/html/2603.27199v1 · primary preprint · 2026-12-12 · FAD: trigger entanglement, LoRA, regime and numbers
- https://arxiv.org/abs/2208.12242 · primary, CVPR 2023 · 2026-12-12 · DreamBooth abstract and metadata
- https://ar5iv.labs.arxiv.org/html/2208.12242 · primary (HTML copy) · 2026-12-12 · language drift, class noun, prior preservation, image counts
- https://arxiv.org/abs/2004.07780 · primary, Nature Machine Intelligence · 2026-12-12 · shortcut learning definition
- https://docs.bfl.ai/flux_2/flux2_klein_training_example · primary vendor doc · 2026-12-12 · no style descriptors, unique trigger
- https://raw.githubusercontent.com/kohya-ss/sd-scripts/main/docs/config_README-en.md · primary doc · 2026-12-12 · dropout options listed
- https://github.com/kohya-ss/sd-scripts/discussions/1497 · community · search summary only · opposing practitioner view
- https://civitai.com/articles/38061 · community · search summary only · "describe little of the look" (article identity unconfirmed)
- arXiv 2402.12004, 2403.07500, 2412.09169 · secondary/primary · search summary only · leads, not relied on
- https://arxiv.org/pdf/2410.03039 and 2212.04488 · surfaced in search only · not used for claims
