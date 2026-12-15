---
lane: w2-style-metrics
run: 2026-12-15-sample-telemetry
date: 2026-12-15
sources: 12
confidence: contested
---
# Style and personalisation metrics: human-agreement evidence and style / damage / copy separation

## TL;DR
- No metric reviewed has a published human correlation for the case in question: "style LoRA checkpoint strength, with overbaked / unusable separated from best". Every number below comes from neighbouring tasks (artist retrieval, style transfer, personalisation, photo quality). The metric is therefore a hypothesis to calibrate against operator verdicts, not a validated instrument. (well-supported; absence of evidence, not evidence of absence)
- CSD (Somepalli 2024) is the only metric built for style as distinct from content. Its evidence is artist-retrieval on WikiArt (mAP@1 64.6 ViT-L vs CLIP 59.4) plus a ~30-person survey. It is not a human-rating correlation on generated images. Peer-reviewed at ECCV 2024 (secondhand; the ECVA link appeared in search results, I did not open it). (well-supported, single paper)
- CSD's own calibration is shaky. A 2026 preprint finds that on 89 public-domain artists the "own works closer to each other than to any other artist" condition fails for 20, and that raw-cosine absolute thresholds (the CSD paper's 0.5 / 0.8 reading) are unvalidated. Fixes: relative readouts, a reference pool chosen to avoid technique confounds, and CSLS. (single preprint, not peer reviewed; verified from the PDF)
- DINO / CLIP image-image similarity rewards copied content. RB-Modulation (appendix B.5) shows images with leaked reference objects scoring higher on DINO and CLIP-I even when stylistically further. (single paper, E4)
- Gram-matrix style loss showed essentially no correlation with human style-transfer ratings (r = 0.041, n = 878 pairs, 12 styles), per the StyleJudge preprint. CLIP image similarity r = 0.168. LPIPS r = -0.404. (single preprint; abstract page only)
- CMMD is validated on one human study (Muse, 3 raters per pair, PartiPrompts, 92.5% vs 6.9%) against photo-like COCO references. It is a distribution distance and cannot separate style from damage by itself. It is cheap at small n (compared with FID, which needs more than 20k images). (well-supported; domain is photo/general)
- LAION aesthetic predictor is a weak proxy for human preference: 56.8% pairwise accuracy on the Pick-a-Pic test set (human experts 68.0%, PickScore 70.5%), and it is biased across visual subcultures. It is not a style-strength metric. (well-supported)
- Best candidate for "style strength relative to base" is a CSD-centroid delta, calibrated per prompt: mean CSD cosine of the LoRA render to the dataset-style centroid, minus the same for the base render at the same seed and prompt. Pair it with a content-preservation check (DINO or CLIP-I against the base render) so a rise from content change shows up. Treat thresholds as unknown until correlated with verdicts. (reasoned from sources; not itself validated, grade G)
- Metrics rise with style strength but none is shown to turn over at "overbaked". Expect saturation, then a content or aesthetic collapse that the style score does not penalise. A separate damage axis is required (w3 owns low-level stats and IQA; w4 owns copy and diversity).

## Findings

### Per-metric table

| Metric | Measures | Human-agreement evidence | Domain | Style vs content / copy separation | Open code and licence | Cost |
|---|---|---|---|---|---|---|
| **CSD** (ViT-L, trained on LAION-Styles) | Style embedding; cosine to reference | Artist retrieval mAP@1: WikiArt 64.56 (CSD-L) vs CLIP-L 59.4, DINO and others lower; DomainNet 78.3 vs 74.0. A survey of ~30 untrained people (4-way pick the matching artist, chance 25%): humans scored below most extractors, CSD above humans. Exact human accuracy not seen. No correlation with graded ratings of generated images in the original paper. | Art (artists, WikiArt) plus web images | Designed to cut content: the SSL branch avoids colour augmentation and the tag loss is on style tags. Content-constrained prompts give scores correlated with general style scores. Not copy-proof: it is a similarity score, so near-copies score high. Style neighbours in one tradition overlap. | github.com/learn2phoenix/CSD, MIT. Weights `tomg-group-umd/CSD-ViT-L` on HF. Maintainers flag an unresolved discrepancy with the paper's numbers. No ready single-score script. | One ViT-L forward per image (seconds for 200 images; not measured) |
| **CSD+ / CSLS readout** (Frochte 2026) | CSD with CSLS hubness correction and optional larger input | Pair-verification AUC 0.891 to 0.911; in the generation test the intended artist is ranked first in 88/95 images with positive gap and 1/92 with negative gap (4 models). | Art (public-domain artists) | Diagnoses when absolute scores are unreliable. Cannot remove the overlap between artists of one tradition. | github.com/hsbo-ai-ml-dm/csd-plus, MIT | Same as CSD, plus kNN |
| **CLIP / SigLIP image-image (CLIP-I)** | Semantic plus some appearance similarity | DreamBench++: Pearson vs human 0.409 for concept preservation, 61% of the human-human level (7 annotators, ≥2 per item). StyleJudge: r = 0.168 with human style-transfer ratings. | Photo and objects (DreamBench++); art (StyleJudge) | Poor. Rewards semantic content: RB-Modulation shows content-leaking images scoring higher. | OpenCLIP (MIT) / transformers SigLIP (Apache-2.0); licences not opened this lane | Cheap |
| **CLIP-T (text-image)** | Prompt agreement | DreamBench++ prompt following: Pearson ≈0.324, 61% of the human-human level. | Photo and objects | Not a style metric. Measures prompt content. Useful as a w4-style prior-damage proxy (see w4). | as above | Cheap |
| **DINO / DINOv2 image-image** | Object and layout similarity | DreamBench++ concept preservation: Pearson ≈0.345 (51% of human-human). Table 1 of DiffSim (secondhand percentages): DINOv2 85.2% on NIGHTS and 72.3% on DreamBench++, 87.2% on Sref bench, 86.1% on InstantStyle bench. | Photo (DreamBench++), mixed | Content / structure oriented. Useful as the copy/content-preservation axis (excess over base), not the style axis. RB-Modulation: not suited to style under leakage. | facebookresearch/dinov2 (Apache-2.0 for code per my prior knowledge; not opened) | Cheap |
| **DiffSim** | Diffusion-UNet attention features | Human consistency benchmarks: NIGHTS 86.5%, DreamBench++ 71.5% (below DINOv2 72.3%). Style benchmark Sref 97.4%, InstantStyle 99.05% (these are authors' own benchmarks). | General, authors' style benchmarks | Claims better style and appearance consistency. Not independently validated here. | github.com/showlab/DiffSim (licence not stated on page read) | A diffusion forward pass per image, heavier |
| **Gram-matrix / VGG style loss** | Texture second-order statistics | StyleJudge: r = 0.041 with human ratings (n=878 pairs, 12 styles). Cheng et al. CVPR 2021 argue the loss does not reflect human scores (secondhand, search snippet). | Art style transfer | Texture only, sensitive to content and colour. Not recommended. | trivial to implement | Cheap |
| **LPIPS** | Perceptual distance to a reference | StyleJudge: r = -0.404, i.e. it measures closeness to the source, not style. | Art | Measures change, not style. Fits w4's diversity role only. | richzhang/PerceptualSimilarity (BSD, prior knowledge) | Cheap |
| **FID / KID** | Distribution distance in Inception space | CMMD paper: FID contradicted raters (Muse A vs B: FID 21.40 vs 18.42 favoured the worse model; humans 92.5% vs 6.9% for the better). Needs more than 20k images for a stable estimate. | Photo (COCO) | Not usable at 100-200 images per checkpoint. | pytorch-fid, torchmetrics (not opened) | Moderate; unstable at n≈200 |
| **CMMD** (CLIP ViT-L/14@336 + MMD) | Distribution distance, unbiased | Human study: 3 raters per pair, 1633 PartiPrompts, Muse full vs early-stopped, CMMD 0.721 vs 0.951 agreed with the raters (92.5% preference). A single model pair. | Photo / general, WebLI | A distance to a reference set. Measures "closer to the style dataset" but cannot distinguish style from overfit copy or from loss of diversity. It also rises with latent noise (the paper's Fig. 7). | google-research/google-research/cmmd, licence not displayed on page; JAX + Scenic dependency | MMD 71 ms vs Fréchet 7 s (their Table 4); stable at small n |
| **LAION aesthetic predictor v2** | CLIP-L embedding → MLP, mean human liking | Pick-a-Pic test pairwise accuracy 56.8% (PickScore 70.5%, HPS 66.7%, human experts 68.0%). A 2026 audit (SubCulture-2.6K, ~2.6k SD images, 4 predictors) finds LAION-Aesthetics V2 systematically disprefers some subcultures (Y2K) and that predictors are not interchangeable. | Mixed web, AVA photos | None. Rewards a generic taste, penalises niche styles. Not a style-strength metric. Possibly useful as a coarse damage alarm (w3 owns it). | christophschuhmann/improved-aesthetic-predictor, Apache-2.0 | Cheap |

(Source detail and verification status are in the Sources section.)

### CSD in detail
- Training uses a multi-label contrastive loss on 3,840 style tags (about 512K de-duplicated LAION-Aesthetics images) plus self-supervised contrastive loss (λ=0.2). ViT-B and ViT-L are initialised from CLIP. WikiArt (80K images, 1,119 artists) and DomainNet are zero-shot sets. (primary: arxiv.org/html/2404.01292 via fetch summariser; retrieved 2026-12-15)
- The paper itself says its style definition is artist attribution only, and that WikiArt top-1 is capped near 65% because same-movement artists are confused. (same source)
- The original paper reads a score below 0.5 as absence and above 0.8 as presence of an artist's style. The Frochte preprint states this is not validated by the CSD paper (it validates retrieval, not absolute scores) and shows failure rates of 19%-28% of artists across three corpora at ten works per artist. (primary: arxiv.org/pdf/2605.09030, read via pdftotext p.1-3; preprint, not peer reviewed)
- Frochte's LoRA test (FLUX.1-dev LoRAs on both artists of three pairs): under raw cosine, at least 85% of images for the negative-gap artist are still closer to the competitor's pool. That is the only evidence in this lane on LoRA-trained styles under CSD, and it is negative for the use of absolute CSD cosines. It does not test relative-to-base deltas. (same source)
- The preprint also says a technique-bound reference pool inflates scores, so anchor images should be chosen to avoid binding style to a technique. For one dataset (225 images of one tradition) this applies directly. (same source)
- Contrary evidence: a World Editing preprint reportedly has CSD at AUC 0.54 against majority human judgement on texture style match (TPIPS 0.66). I only saw this in a search snippet (arXiv 2610.02331); not opened. (secondhand, community-grade until read)

### Content leakage and prompt dependence
- RB-Modulation appendix B.5 (read via pdftotext): images with high semantic correlation with the reference score higher on DINO and CLIP-I irrespective of style. In one example a lighthouse render that leaked the reference subject outscored renders that matched the isometric style better. They state high DINO and CLIP-I do not mean better human preference. (primary, E4)
- StyleShot / StyleBench (490 images, 73 styles) uses human preference plus CLIP; later papers add leakage-specific scores (SafeStyle, CLeaR, TRACE using grayscale DINO). I only saw these in search snippets. (secondhand)
- Implication for LoRA sampling: if prompts repeat dataset subjects, CLIP/DINO/CSD all rise from subject overlap alone. Base renders at the same prompt and seed are the control; a delta over base removes the shared content term only if the LoRA does not also change content.

### Disagreement
- DreamBench++ (DINOv2 72.3% beats DiffSim 71.5%) vs DiffSim's own claim of leading on style benchmarks it built: DiffSim is best on its authors' benchmarks and only comparable on the third-party one. I believe DINOv2 as the safer baseline for structure; I do not trust DiffSim for style until independently tested.
- CSD: strong retrieval numbers (CSD paper) vs weak absolute-score validity (Frochte) vs AUC 0.54 vs humans (unopened World Editing snippet). I believe all three can hold: CSD ranks nearest neighbours but its absolute value and cross-artist comparisons are unreliable. The delta-to-base design uses ordering within one prompt and seed, which is the strongest use.

## Deliverable 2: style strength relative to base
Recommended procedure (design reasoning, grade G; not validated):
1. Compute CSD (ViT-L) embeddings for the training set and take the centroid c (also keep per-image embeddings). Choose a style anchor that is not a technique confound: for one dataset use all images, not a subset, and check the discrimination-gap idea by comparing dataset-to-base-render separation.
2. For each LoRA render r(ckpt, strength, cfg, prompt, seed) and its base render b(prompt, seed), compute s(r) = cos(CSD(r), c) and s(b). Report Δ = s(r) − s(b), and also the mean cosine of r to its k nearest dataset images vs b's (CSLS-style relative readout; Frochte).
3. Report separately a content axis, DINOv2 cosine(r, b), and CLIP-T. A big Δ with low DINOv2(r, b) means composition changed (could be style or damage); a big Δ with high DINOv2(r, b) is closest to "same picture, more style".
4. Per-checkpoint summary: mean and spread of Δ across prompts and seeds; paired differences (same prompt and seed) rather than absolute values.
5. Calibrate against the operator's best / overbaked / unusable verdicts (Phase 2). Do not use the CSD paper's 0.5 / 0.8 thresholds.
Caveats: CSD is trained on artist-tagged web art and a psychedelic/visionary tradition may sit in an overlapping region (overlap within a tradition remained on all four encoders tested by Frochte); resolution: CSD takes 224px or the CSD+ interpolated 336px; a 1456² render is downscaled, so fine texture (what overbaking changes) is mostly lost, hence overcooking should be read from w3's low-level stats.

## Deliverable 3: known ways these metrics mislead
- Content leakage: CLIP-I, DINO and, to a lesser degree, CSD reward matching subjects (RB-Modulation B.5; CSD paper says CLIP matches content more than CSD does).
- Saturation: no source measured style score against LoRA strength. Expect plateau (a ceiling set by dataset-internal similarity, since in Frochte's data authentic works of artists with a negative gap do not reach rank 1 either). Untested; an open question.
- Prompt dependence: CSD style score varies by prompt complexity; the CSD paper is internally inconsistent on whether copying rises or falls with prompt complexity (reported by the fetch summariser; see Could not verify). Use paired same-prompt deltas.
- Absolute thresholds fail (Frochte). Averaging cosines across artists or prompts hides negative-gap cases.
- Distribution metrics (CMMD, FID/KID): sensitive to the reference set and to image count, and move with any distribution shift (noise, blur), not only style.
- Aesthetic predictors prefer a generic taste, penalising some subcultures (SubCulture-2.6K audit), so a falling aesthetic score on psychedelic art may reflect the predictor, not damage.
- Gram loss and LPIPS do not track human style ratings (StyleJudge).
- Human-agreement numbers in the sources use different tasks (retrieval, pairwise preference, Pearson, accuracy), so they cannot be compared across rows.

## Implications (ranked)
1. Add a paired CSD-centroid Δ-vs-base plus DINOv2(render, base) content axis as the style-strength pair, labelled "uncalibrated" until Phase 2. Would be wrong if CSD embeddings of this dataset's tradition collapse with base-model outputs (check: base renders already near the centroid, small dynamic range).
2. Run a validity check before trusting it: Frochte's discrimination-gap style test adapted to the dataset (are dataset images closer to the centroid than base renders and than unrelated art?). Cheap, needs only embeddings.
3. Do not use FID/KID at ~200 images; CMMD is possible but gives one number per checkpoint set and no style/damage split, so rank it below per-image deltas.
4. Do not use LAION aesthetic score, Gram loss or LPIPS as the style-strength metric. The aesthetic score may be kept as a secondary alarm only after w3's findings.
5. Threshold only via ROC / rank correlation against operator verdicts (best / overbaked / unusable), on paired deltas, per prompt class.

## Could not verify
- Exact human accuracy figure in the CSD survey (fetch summariser did not report it); the CSD paper's PDF exceeded the fetch size limit, so details came from the arXiv HTML via the summariser (secondhand-grade).
- Whether CSD paper section 7 and the conclusion contradict each other on prompt complexity (the summariser said so; not seen in text).
- World Editing (arXiv 2610.02331) CSD AUC 0.54: only a search snippet.
- DreamBooth's original claim that DINO is better than CLIP-I for subject distinction, and StyleDrop / StyleAligned / InstantStyle / B-LoRA / ZipLoRA metric definitions and any human-vs-metric correlations: not opened. StyleShot's evaluation was seen only in snippets.
- Licences for CLIP/SigLIP, DINOv2, LPIPS, pytorch-fid; the CMMD and DiffSim code licences (not shown on pages read).
- DreamBench++ Table 4 mean values are the summariser's calculations from per-model values.
- Cheng 2021, Yeh 2020, ArtFID statements were snippet-level only.
- No paper found reporting metric vs strength curves for LoRAs, or metric turning points at overbaking.
- Per-image cost numbers for any metric on a modern GPU: not reported in sources.

## Open questions
- Does CSD delta-to-base rise monotonically with LoRA strength, and where does it saturate relative to the operator's overbaked verdicts? Answerable in Phase 2 on runs r11-r15.
- Does CSD at 224 px see overbaking at all? Test crops and a 336 px variant.
- Is a dataset-trained probe (logistic regression on CSD or DINOv2 embeddings, dataset vs base renders) better calibrated than a centroid cosine? Not found in the literature read.
- Sibling pointers: w4 owns copy detection (SSCD, NN thresholds), diversity, prompt adherence; w3 owns IQA and low-level stats; w1 owns practitioner practice and dashboards; w5 owns costs.

## Sources
- https://arxiv.org/html/2404.01292 · primary (preprint, ECCV 2024 per search result) · 2026-12-15 · CSD data, training, retrieval numbers, survey; read through the fetch summariser, not the PDF
- https://github.com/learn2phoenix/CSD · primary · 2026-12-15 · MIT, weights, discrepancy note
- https://arxiv.org/pdf/2605.09030 · primary (preprint, v3) · 2026-12-15 · read via pdftotext; discrimination gap, CSD+, LoRA test
- https://arxiv.org/pdf/2401.09603 · primary · 2026-12-15 · CMMD human study (Table 3), sample-size, timing; read via pdftotext
- https://github.com/google-research/google-research/tree/master/cmmd · primary · 2026-12-15 · usage, CLIP ViT-L/14@336, deps
- https://arxiv.org/pdf/2405.17401 · primary · 2026-12-15 · RB-Modulation appendix B.5 on DINO/CLIP-I leakage; read via pdftotext
- https://arxiv.org/html/2406.16855 · primary · 2026-12-15 · DreamBench++ human alignment (summariser figures)
- https://arxiv.org/html/2412.14580v1 · primary (preprint) · 2026-12-15 · DiffSim benchmark table
- https://arxiv.org/abs/2611.19475 · primary (preprint) · 2026-12-15 · StyleJudge Gram/CLIP/LPIPS correlations (abstract page)
- https://arxiv.org/html/2305.01569v2 · primary · 2026-12-15 · Pick-a-Pic aesthetic-predictor accuracy
- https://neurips.cc/virtual/2026/poster/139303 · secondary (poster abstract) · 2026-12-15 · aesthetic predictor subculture bias
- https://github.com/christophschuhmann/improved-aesthetic-predictor · primary · 2026-12-15 · Apache-2.0, training data
- Search-result snippets only (not opened): arxiv.org/pdf/2610.02331 (World Editing), arxiv.org/pdf/2407.01414 (StyleShot), Cheng CVPR 2021, Yeh WACV 2020
