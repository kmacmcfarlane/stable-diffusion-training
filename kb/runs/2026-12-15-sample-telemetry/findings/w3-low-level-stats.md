---
lane: w3-low-level-stats
run: 2026-12-15-sample-telemetry
date: 2026-12-15
sources: 12
confidence: uncertain
---
# Low-level statistics and no-reference IQA as overcooking / quality telemetry

## TL;DR
- No source found validates any simple statistic (Laplacian variance, spectral slope, entropy, compression ratio, clipping) as an overcooking detector for diffusion or LoRA output. This is absence of evidence from this search (about 12 searches), not evidence of absence. Treat them as cheap, unvalidated deltas to be calibrated against the operator's E1 verdicts (Phase 2). Confidence: well-supported that evidence is missing.
- The one directly relevant measurement precedent is CFG over-saturation work. APG (ICLR 2025) measures saturation as the mean of the HSV S channel per image, averaged over images. It rises with guidance scale (SDXL w=15: 0.28 CFG vs 0.18 APG; SD2.1 w=10: 0.36 vs 0.27; EDM2-S w=4: 0.46 vs 0.33). Primary, single source. This supports logging mean HSV saturation as a delta against the base render.
- Classical NR-IQA transfers badly to AI images. On AGIQA-3K (2,982 images, 21 raters) NIQE has SRCC 0.562 / PLCC 0.517. On AIGIQA-20K (20,000 images) zero-shot NIQE gets SRCC 0.19, BRISQUE 0.28 and MUSIQ 0.51 on the default-CFG subset, and CLIP-IQA gets 0.33 on the full set. Primary papers. Do not log NIQE or BRISQUE.
- The pyiqa deep models (MUSIQ, CLIP-IQA(+), TOPIQ, MANIQA, LIQE) are KonIQ-photo-trained. Only fine-tuned versions score well on AIGC data (CLIP-IQA fine-tuned 0.79-0.84 SRCC). No zero-shot evidence shows they separate "ornate" from "overcooked". A LoRA-evaluation paper dropped LIQE and MANIQA as unreliable on artwork (style bias toward anime, MANIQA scoring artefact-laden generated images higher). Treat the pyiqa scores as weak, secondary telemetry.
- Q-Align is the strongest zero-shot IQA candidate in the evidence (0.746 SRCC on AIGIQA-20K full set, from that paper's own baseline row). It uses 15.4 GB peak VRAM and about 0.12 s/image on an RTX 3090 (pyiqa benchmark, 1080x800 inputs). Cheap enough for a 200-image study. It is still untested on stylised art.
- Preference models: HPSv3 reports the best human-preference accuracy (HPDv2 85.4%, HPDv3 76.9%, Spearman 0.94 with human model rankings), but all of this is the HPSv3 authors' own table. HPSv3's authors note that an open aesthetic model "strongly prefers oil painting", and say a single score gives no insight into artistic style. Pairwise accuracy is not per-image agreement on an ornate saturated style.
- Licence problem: pyiqa is PolyForm Noncommercial 1.0.0, and HPSv3 weights and data are CC BY-NC-SA. This is fine for private use but affects "public repo" scripts. The repo should call these as optional dependencies rather than vendoring them.
- Main recommendation: log a small set of cheap statistics as deltas against the base render at the same prompt and seed (mean HSV saturation, clipping fractions, RMS contrast, Hasler-Süsstrunk colourfulness, spectral slope, PNG bytes per pixel). Add at most one learned score (Q-Align, or HPSv3 as a preference signal). Calibrate by Phase 2 correlation on r11-r15 before any threshold. Confidence: uncertain (a reasoned design, not a validated one).

## Findings

### 1. Table per statistic / model (deliverable 1)

Cost figures for pyiqa models are from `tests/Efficiency_benchmark.csv` in the pyiqa repo (retrieved 2026-12-15, primary). The CSV gives no units. I read the numbers as seconds per image on 1080x800 input, based on the repo README's mention of that size. Treat that as inferred. Cost for the simple statistics is my estimate (numpy/OpenCV on CPU, milliseconds to tens of ms at 1456²). It is not from a source.

Human-MOS agreement for simple statistics: **none found on AI-generated or artistic images**, so those rows read "no human-agreement evidence found".

| Statistic / model | Measures | Human agreement (SRCC/PLCC, dataset, n) | Known failure on stylised art / AI images | Code, licence | Cost |
|---|---|---|---|---|---|
| Laplacian variance, Tenengrad | Edge energy ("sharpness") | None found | Not a quality measure. Rises with noise, crowding, repeated fine texture, and also with ornate detail, so it cannot separate a good maximal image from an overcooked one. By reasoning, not sourced. | OpenCV (Apache-2.0, not opened) | ms |
| HF energy, radial power-spectrum slope | Spectral balance | None found | Same ambiguity. Slope shifts for crowded detail and for smooth washes alike. Useful only as a delta against the base render at the same seed. | numpy | ms |
| Entropy, PNG/JPEG bytes per pixel | Complexity | None found | Complexity and crowding are indistinguishable from legitimate ornate density. Delta against base is the only usable reading. | stdlib | ms |
| Colourfulness (Hasler-Süsstrunk 2003, rg/yb opponent stats) | Colourfulness | Original: psychophysical category scaling, 7 categories, reported correlation "over 90%" with metric (EPFL abstract). The figure 84 images / 20 observers is only from a secondary blog. Photos only. | Saturates for already vivid psychedelic art, and ignores hue. The paper says hue was ignored. | Reimplementation is about 10 lines | ms |
| HSV mean saturation | CFG over-saturation | Used as the saturation score in APG (ICLR 2025). That is a measurement, not human-correlated. | Base is already saturated, so look at the delta, not the value | numpy | ms |
| RMS contrast, clipping fraction (share of pixels at 0 or 255 per channel) | Burned contrast | None found | Intended designs with pure black or white backgrounds will clip legitimately. Use only as delta against the base render. | numpy | ms |
| NIQE | NSS naturalness (opinion-unaware) | AGIQA-3K (2,982 imgs, 21 raters): SRCC 0.562, PLCC 0.517. AIGIQA-20K default-CFG subset zero-shot: SRCC 0.190, PLCC 0.312. | Fitted to pristine natural-photo statistics, so unreliable for stylised art. | pyiqa (PolyForm NC 1.0.0) | 0.035 s, 0.13 GB (RTX 3090) |
| BRISQUE | Spatial NSS | AIGIQA-20K default-CFG subset zero-shot: SRCC 0.276, PLCC 0.293. A secondhand snippet (Dog-IQA table, read by a search summariser) gave about 0.49 on AGIQA-3K. Not verified. | Same as NIQE | pyiqa | 0.019 s, 0.11 GB |
| MUSIQ (KonIQ default) | Multi-scale transformer IQA | AIGIQA-20K default-CFG subset zero-shot: SRCC 0.511, PLCC 0.585 | KonIQ photo-trained. No art evidence. | pyiqa | 0.035 s, 0.40 GB |
| CLIP-IQA / CLIP-IQA+ | CLIP prompt-pair quality | AIGIQA-20K full set: zero-shot SRCC 0.331 / PLCC 0.483, fine-tuned 0.786 / 0.712. AGIQA-3K, trained on it: SRCC 0.843. A snippet (secondhand) lists zero-shot AGIQA-3K at 0.658. | Prompt-pair ("good photo / bad photo") framing. The zero-shot number is poor on the 20K set. | pyiqa | 0.04 s, 0.63 GB |
| TOPIQ-NR | Top-down transformer IQA (KonIQ default) | No AIGC number found | KonIQ-trained | pyiqa | 0.05 s, 0.74 GB |
| MANIQA | Multi-dimension attention | Not evaluated in AIGIQA-20K. No clean zero-shot AIGC number found. | In a LoRA-evaluation paper (LyCORIS, App. H.2) it favoured anime-style images and often rated generated images higher "even with noticeable artifacts", so the authors dropped it. | pyiqa | 0.41 s, 2.7 GB |
| LIQE | CLIP, multitask scene/distortion | No clean AIGC number found | Same LyCORIS finding (style-biased, trained only on natural images) | pyiqa | 0.024 s, 0.96 GB |
| Q-Align (`qalign`, quality or aesthetic) | MLLM scoring | AIGIQA-20K full set, zero-shot: SRCC 0.746, KRCC 0.551, PLCC 0.742 (20,000 imgs, 420,000 ratings, 21 raters). | Not tested on stylised art. The AIGIQA-20K paper's own baseline row. | pyiqa | 0.12 s, 15.4 GB |
| NIMA-AVA (aesthetic) | Aesthetic distribution | pyiqa says "only applicable to AVA dataset now". No AIGC number found. | AVA is photographic. | pyiqa | not retrieved |
| FID / IS / KID as per-image scores | Not per-image | AGIQA-3K: FID 0.173, IS 0.093, KID 0.102 SRCC | Useless as per-image quality. (FID/KID as dataset-level distance is w2's territory.) | n/a | n/a |

Why the AGIQA-3K and AIGIQA-20K numbers differ: AGIQA-3K handcrafted/DL rows are in-dataset results from the dataset paper, and the DL rows were trained on its split (100 epochs, 10 repeats). The paper does not say whether NIQE was fitted. AIGIQA-20K's NIQE/BRISQUE/MUSIQ numbers are zero-shot on one CFG sub-database. These are different protocols and datasets, so the rows cannot be compared directly.

pyiqa notes (README fetched 2026-12-15, primary): the repo lists NIQE, BRISQUE, MUSIQ, TOPIQ, NIMA, DBCNN, PI and Q-Align/Q-ReAlign. Per `docs/ModelCard.md`, CLIP-IQA(+), LIQE, MANIQA, TOPIQ and MUSIQ are all listed with model-name variants. MUSIQ, MANIQA and TOPIQ default to KonIQ. NIQE and BRISQUE are lower-is-better, the rest higher. Q-ReAlign has mini (0.8B), lite (4B) and pro (9B) sizes and requires `transformers>=5.0`. Licence: PolyForm Noncommercial 1.0.0 (LICENSE file opened). The README also mentions NTU S-Lab licence for components, which I did not resolve.

### 2. Which numbers to log as deltas, which mislead (deliverable 2)

All of this is reasoned from the evidence above and the operator's description. None is validated on overcooked LoRA samples. The Phase 2 correlation on r11-r15 is the test.

Worth logging as `value - value_of_base_render(same prompt, seed)`:
1. **Mean HSV saturation (and its 95th percentile).** Only statistic with a published precedent for CFG-driven over-saturation (APG Table 1; SDXL at w=15 reads 0.28 against 0.18 for APG). Caveat: the paper reports means over a dataset with no formal equation, and the base is already saturated, so a delta is the only informative form.
2. **Clipping fraction** (share of pixels with any channel at 0 or 255, plus the bottom/top 1% luminance mass). Tracks "burned contrast". No evidence base. Intended pure-black backgrounds make absolute values misleading.
3. **RMS contrast** (luminance std). Same reasoning.
4. **Hasler-Süsstrunk colourfulness.** Cheap and standardised. Redundant with saturation for this operator, so one of the two is enough.
5. **Complexity pair:** PNG bytes per pixel and radial spectrum slope. Compression ratio can rise with crowding and repetition and fall with loss of subject, so a delta in either direction is a "look here" flag. It cannot say which failure it is.
6. **One learned score,** Q-Align (quality) or HPSv3. Both are heavy but fit the budget. The ranking within a prompt-and-seed group is the useful quantity, not the absolute score.

Mislead:
- **Laplacian variance and Tenengrad.** They increase with noise, crowding and repetitive micro-texture, and with legitimate ornate detail. Higher "sharpness" would be read as better when it is overcooking. If logged at all, read them together with the compression ratio, not alone.
- **NIQE, BRISQUE.** Near-zero zero-shot agreement on AIGC (0.19-0.28 on AIGIQA-20K) and tuned to photo statistics. Omit.
- **KonIQ-trained deep scores (MUSIQ, TOPIQ, MANIQA, LIQE, CLIP-IQA).** Style bias documented for LIQE and MANIQA, and photo-domain training. Treat as noise unless Phase 2 shows correlation with the operator's verdicts.
- **Absolute values of any statistic across styles or prompts.** Comparisons are valid within a prompt-and-seed group (base vs checkpoint vs strength vs CFG), not across prompts.

### 3. Human-preference models as quality telemetry (deliverable 3)

Pairwise-preference accuracy (%), from the HPSv3 paper Table 4 (preprint/ICCV 2025; retrieved 2026-12-15; the authors' own evaluation, not independent):

| Model | ImageReward test | PickScore test | HPDv2 test | HPDv3 test |
|---|---|---|---|---|
| CLIP ViT-H/14 | 57.1 | 60.8 | 65.1 | 48.6 |
| LAION aesthetic predictor | 57.4 | 56.8 | 76.8 | 59.9 |
| ImageReward | 65.1 | 61.1 | 74.0 | 58.6 |
| PickScore | 61.6 | 70.5 | 79.8 | 65.6 |
| HPSv2 | 65.7 | 63.8 | 83.3 | 65.3 |
| MPS | 67.5 | 63.1 | 83.5 | 64.3 |
| HPSv3 | 66.8 | 72.8 | 85.4 | 76.9 |

- Each model is best on its own test set (PickScore 70.5 on PickScore test; HPSv2 and MPS strong on HPDv2). Cross-dataset drop is the signal: from HPDv2 to HPDv3 PickScore falls 14.2 points and MPS 19.1, while HPSv3 falls 8.5 (HPSv3 paper). Ceiling is about 85% on its own test set, so these models are wrong on roughly 1 pair in 6-7 even in-distribution.
- HPSv3 reports Spearman 0.94 / Kendall 0.82 against human ranking of generators (Table 3), CLIP lowest at 0.30. This is agreement at model level, not image level. It says nothing about ranking checkpoints of one LoRA.
- Style bias: the HPSv3 supplement says an open-source community aesthetic dataset "strongly favors oil painting", which motivated their category balancing. The limitations section says a single score gives no insight into "artistic style". Neither shows a bias against saturated psychedelic art specifically. No source on that was found.
- Licence: HPDv3 dataset and models are CC BY-NC-SA (noncommercial). Code and licence for ImageReward, HPSv2, PickScore and MPS were not opened in this lane (could not verify).
- Cost: not reported in anything opened.
- Style versus damage: a preference model trained on mostly photographic and mainstream-AI images may penalise legitimately dense or saturated output or reward polish and smoothness. This is a hypothesis. The evidence available shows only that preference scores are style-dependent. Use as a relative within-group signal, never as an absolute threshold. (LAION aesthetic as a style signal is w2's.)

### 4. Datasets with human MOS (deliverable 1, benchmarks)

| Dataset | Size / raters | Domain note |
|---|---|---|
| AGIQA-3K (arXiv 2306.04717) | 2,982 AI images, 21 raters, 125,244 ratings; perception and alignment MOS | Text-to-image outputs; not artistic by design |
| AIGIQA-20K (arXiv 2404.03407) | 20,000 images, 420,000 ratings, 21 raters (the paper also uses N=40 in one formula; unreconciled) | 16 mainstream quality models benchmarked; sub-databases by CFG |
| AGIQA-1K / AIGCIQA2023 | 1,080 images (AGIQA-1K, per a search summary) | Not opened in detail (see Could not verify) |
| APDD (IJCAI 2024, arXiv 2405.02982) | 4,985 paintings/drawings, 24 categories, 10 attributes, >31,100 annotation records; 51 professional annotators reported (abstract says 28 artists, appendix 15 experts; unreconciled) | Human, not AI, art. The paper's own model AANSPS reaches SROCC 0.609 on total score. Baselines MTCNN 0.056 and DCNN -0.131 are the paper's comparisons, not pyiqa models. No generic NR-IQA result reported. |
| APDDv2 (arXiv 2411.08545) | 10,023 images | Opened only via search snippet |
| BAID | 60,337 artistic images, overall score only from Boldbrush user votes | Via APDD's related work, secondhand |

Takeaway: published human-MOS evidence is on text-to-image outputs, not on LoRA overcooking, and the art datasets are human-made art with aesthetic (not damage) labels. Nobody has measured these metrics on "overcooked vs good" LoRA checkpoints.

### 5. CFG over-saturation literature (supports deliverable 2)
- APG (Sadat, Hilliges, Weber, ICLR 2025, arXiv 2410.02416, primary): decomposes CFG update into parallel and orthogonal parts. The parallel part drives over-saturation. Evaluated with FID, recall and a saturation score defined as per-image mean HSV S, averaged. Table 1 values above. A figure plots saturation against guidance scale for ImageNet, rising for CFG and flat for APG. I read the text through character 100,000 of about 108,000.
- LF-CFG (Song and Lai, arXiv 2506.21452, June 2025): attributes over-saturation to accumulation in low-frequency signals. I saw only the search summary, not the paper's metric.
- Consequence: over-saturation caused by CFG is documented and measurable with HSV saturation. Over-saturation from an overbaked LoRA may behave differently (weights, not guidance). Log CFG and strength next to the delta so the two can be separated by the study grid, which already varies both.

## Implications (ranked)
1. **Add a cheap statistics pass with deltas against the matching base render** (HSV saturation mean and p95, clipping fractions, RMS contrast, colourfulness, bytes per pixel, spectral slope). It costs milliseconds per image, needs no GPU, and the only published precedent (APG) supports the saturation one. Wrong if: Phase 2 correlation against r11-r15 verdicts shows these deltas do not separate "overbaked" from "best" checkpoints.
2. **Do not gate on any absolute value or any pyiqa classical metric.** NIQE and BRISQUE are near-chance zero-shot on AI images, and KonIQ-trained deep models have documented style bias. Wrong if: a local check shows MUSIQ or TOPIQ deltas track operator verdicts, which is cheap to test since pyiqa is one pip install.
3. **Trial one learned quality score as optional, not default.** Q-Align has the best zero-shot AIGC evidence found (0.746 SRCC on the 20K set) at 15 GB and about 0.12 s/image. HPSv3 is the preference alternative. Compare ranking within each prompt-and-seed group. Wrong if: it prefers smooth and washed-out base renders over the ornate maximal target, which is exactly the failure to test for first.
4. **Read sharpness and complexity together, as "look here" flags only.** They rise under crowding and also under good ornate detail. A joint reading (bytes per pixel up plus spectral slope flatter plus subject similarity down) could mean crowding, but this is untested.
5. **Licence handling:** pyiqa (PolyForm Noncommercial) and HPSv3 (CC BY-NC-SA) are fine for private research use but not for vendoring into the public repo. Reference them as optional external installs.

## Could not verify
- Any human-MOS result for simple statistics (Laplacian, spectral slope, entropy, compression) on AI or artistic images. Two searches found none. Absence of evidence in this search only.
- AGIQA-1K and AIGCIQA2023 benchmark tables: the PDF fetch returned binary (saved locally); `pdftotext` failed because `<staging>/pdf/` did not exist in this run, so the PDF was not read. Not opened: the AGHI-QA (2504.21308) tables, and Dog-IQA (2410.02505, too large to fetch). Their numbers appear here only as secondhand search-summary figures (flagged).
- Zero-shot MUSIQ, MANIQA, TOPIQ and LIQE numbers on AGIQA-3K or AIGIQA-20K full set: not found.
- Hasler-Süsstrunk exact correlation (0.95) and 84-image set: only the EPFL abstract ("over 90%") and a blog were seen; the paper PDF was not opened.
- Per-metric licences for ImageReward, HPSv2, PickScore, MPS, Q-Align and the individual pyiqa weights; and the NTU S-Lab licence scope in pyiqa.
- Independent (non-HPSv3-author) replication of the preference-model accuracy table, and any evidence of preference-model bias against saturated or psychedelic art.
- LF-CFG's own saturation metric (summary only).
- APDD and BAID results for generic NR-IQA (pyiqa) models: none found.
- Whether efficiency CSV times are seconds: units not stated; inferred.
- Sibling note: w1 owns dashboards/practice; w2 owns CSD/CLIP/DINO/FID/CMMD/LAION aesthetic as style signal; w4 owns face-ID, OCR, copying, diversity, adherence; w5 owns training-side telemetry and measured toolkit cost.

## Open questions
- Do the proposed deltas separate r11-r15 "best" from "overbaked" checkpoints? Source: Phase 2 correlation on the operator's E1 verdicts.
- Does Q-Align or HPSv3 rank ornate, saturated base renders above or below overcooked checkpoints? Source: a quick local trial with pyiqa on existing r11-r15 grids.
- Does LoRA-weight overbaking affect HSV saturation the way CFG does? Source: the studies' strength x CFG grid.
- Is a hue-aware or gamut-aware saturation statistic better for psychedelic palettes than HSV S? No source found.

## Sources
- https://github.com/chaofengc/IQA-PyTorch · primary · 2026-12-15 · metric list, licence note, Q-ReAlign sizes
- https://github.com/chaofengc/IQA-PyTorch/blob/main/docs/ModelCard.md · primary · 2026-12-15 · model-name variants, default training sets
- https://raw.githubusercontent.com/chaofengc/IQA-PyTorch/main/tests/Efficiency_benchmark.csv · primary · 2026-12-15 · time and memory per metric
- https://raw.githubusercontent.com/chaofengc/IQA-PyTorch/main/LICENSE · primary · 2026-12-15 · PolyForm Noncommercial 1.0.0
- https://ar5iv.labs.arxiv.org/html/2306.04717 · primary (preprint) · 2026-12-15 · AGIQA-3K table II
- https://arxiv.org/html/2404.03407v1 · primary (preprint) · 2026-12-15 · AIGIQA-20K zero-shot and fine-tuned results
- https://arxiv.org/html/2508.03789v2 · primary (HPSv3, ICCV 2025) · 2026-12-15 · preference accuracy table, Spearman, style-bias note, licence
- https://openaccess.thecvf.com/content/ICCV2025/supplemental/Ma_HPSv3_Towards_Wide-Spectrum_ICCV_2025_supplemental.pdf · primary · 2026-12-15 · oil-painting bias (via search snippet, secondhand)
- https://arxiv.org/html/2410.02416 · primary (ICLR 2025) · 2026-12-15 · APG saturation definition and Table 1
- https://arxiv.org/html/2309.14859 · primary (preprint, LyCORIS) · 2026-12-15 · App. H.2 on LIQE / MANIQA style bias
- https://arxiv.org/html/2405.02982v1 · primary (IJCAI 2024) · 2026-12-15 · APDD size, AANSPS results
- https://infoscience.epfl.ch/record/33994?ln=fr · primary abstract via search result · 2026-12-15 · Hasler-Süsstrunk abstract (secondary blog for 84 images)
- Search results only (not opened): arxiv.org/abs/2506.21452 (LF-CFG), arxiv.org/html/2602.03558, arxiv.org/pdf/2410.02505, arxiv.org/pdf/2504.21308
