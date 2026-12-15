---
lane: w4-failure-detectors
run: 2026-12-15-sample-telemetry
date: 2026-12-15
sources: 17
confidence: uncertain
---
# Failure detectors for style-LoRA renders: face identity, text damage, copying, diversity, prompt adherence

Scope note: w1 owns practice/dashboards; w2 owns style similarity (CSD, CLIP/DINO style, FID/CMMD); w3 owns low-level stats and
no-reference IQA; w5 measures toolkit cost (this file only names tools). This lane had about 12 search/fetch
budget slots; several items the brief asks for are in *Could not verify*. Evidence grades follow kb/KB.md (E4 = reported by a paper
or doc, G = general knowledge, no E3 here: nothing was reproduced).

## TL;DR

- **Copying (strongest published basis).** Somepalli et al. use SSCD similarity > 0.5 to select "significant copying" cases
  (not a formal definition; 1.88% of random SD generations hit it) and say DINO and SSCD often flag the same images, with DINO
  finding more diverse, lower-pixel-similarity matches. Their threshold is a selection cut on LAION/SD, not a calibrated one for
  our 225-image set. Keep DINOv2 + SigLIP2 NN, add SSCD as a second, content-copy-oriented column. (E4, well-supported)
- **SSCD's own README gives a different number:** cosine > 0.75 means copies with about 90% precision, for `sscd_disc_mixup`
  on DISC pairs only; no other model or dataset is given a threshold. So "0.5" and "0.75" are not interchangeable. (E4, one source)
- **Diversity: DreamSim has the best human-agreement evidence** (96.2% 2AFC on NIGHTS test vs LPIPS-Alex 70.7%, DINO 90.1%). Caveat:
  NIGHTS pairs are SD-v1.4 renders of "An image of a <category>", so it validates object/layout similarity, not painterly
  similarity. Vendi score is a diversity-over-a-set measure whose meaning depends wholly on the kernel chosen; no human agreement
  is claimed by its paper. Use DreamSim (or DINOv2) pairwise distance + Vendi over the same embeddings. (E4)
- **Prompt adherence: VQAScore beats CLIPScore on every benchmark reported** (GenAI-Bench-527 image pairwise acc 63.3 vs 52.2;
  TIFA160 70.1 vs 54.1 for CLIPScore-L14). Absolute levels are modest (60s), so use it as a paired delta vs base, not an absolute. Photo/
  caption-style prompts; no stylised-art validation. (E4)
- **Face identity: no validated "same person" threshold for ArcFace cosine was found, and no source on painted/stylised faces.**
  Only a vendor-style blog band (0.30-0.50 likely different, 0.50-0.65 possible match). Use a paired delta against the base render
  at the same seed and report detection rate as its own metric. Treat any threshold as Phase-2 calibration. (uncertain)
- **Face detection on art is a documented weak spot** (domain shift for recognition on paintings; detectors drop on stylised
  faces), but no RetinaFace/SCRFD failure rate on paintings was found. Count "no face / low det score" as a separate flag, never as
  similarity 0. (E4 for the qualitative claim, none for rates)
- **OCR: the field scores text with exact-match sentence accuracy and NED against known target strings** (AnyText: Sen.Acc +
  NED, OCR model DuGuangOCR; TextDiffuser: Microsoft Read API, word-level accuracy/precision/recall/F). Our title study has a known
  intended string, so CER/NED against it fits directly. No evidence on ornate lettering; PaddleOCR (Apache-2.0) is the open default.
  (E4 for protocol, none for ornate-type accuracy)
- **Licence trap:** InsightFace code is MIT but its pretrained models (buffalo_l, antelopev2) are non-commercial research only
  and the README (2025-11-24 update) says the buffalo_l package needs a licence contact. Fine for private evaluation; relevant
  if this ever ships in a product. AdaFace weights are non-commercial too. (E4)
- **Overall:** an automatic pass is justified for copying, text (CER on known strings), and paired face-detect/ID delta; diversity
  and adherence are supporting signals. None of the thresholds transfer; calibrate on r11-r15 verdicts.

## Findings

### 1. Face identity drift

| Item | Evidence |
|---|---|
| Detector/embedder | insightface (MIT code; models non-commercial). InstantID names "antelopev2" for detecting and extracting face ID embeddings: https://arxiv.org/html/2401.07519 (primary, 2026-12-15). buffalo_l and antelopev2 are model packs from the same project. |
| AdaFace | Quality-adaptive margin; claims better IJB-B/C/S and TinyFace; weights "free for non-commercial research"; preprocessing needs MTCNN and errors out if MTCNN finds no face; input BGR 112x112 (insightface models expect RGB): https://github.com/mk-minchul/AdaFace (primary, 2026-12-15). Its low-quality claim is mostly in-domain photo benchmarks plus a qualitative demo. |
| Threshold | No validated figure found. Search returned only a non-peer-reviewed eKYC blog (0.50-0.65 "possible match", 0.30-0.50 "likely different person": https://nivratti.github.io/ekyc-encyclopedia/02-biometrics-face/face-matching-thresholds, community, not opened) and noted thresholds are dataset-dependent (ceur-ws.org/Vol-4164/short3.pdf, not opened). |
| Evaluation use | InstantID's paper reports no identity score at all, only qualitative figures (opened). I could not open PhotoMaker or IP-Adapter-FaceID eval sections, so how those papers define "ID similarity" is unverified. |
| Stylised faces | Recognition on artworks "struggles due to domain shift and high intra-class variation" (ArtFace, 2025, search-result summary of arXiv 2504.00558v2, not opened: secondhand). A 2021 SCITEPRESS study found Faster R-CNN detection AP on tenebrism paintings between 44.19% and 83.94% depending on backbone (search summary of https://www.scitepress.org/Papers/2021/102437, secondhand). No SCRFD/RetinaFace-on-art number found. |

Reading for our case. The operator's observed drift (smoother, different ethnicity) is a change of identity attributes the ArcFace embedding
is trained to encode, so a drop in cosine to the base render is plausible, but no source shows ArcFace tracks this on stylised faces. Confidence
that the detector works on a painterly portrait: low until measured on our own base renders (base renders are the control: if
the detector fails on the base render, the pair is dropped).

### 2. Title-text damage (OCR)

- **Scoring protocols in the literature.** AnyText: each generated line is cropped at its target box, read by an OCR model, Sen.Acc requires exact match, NED is the soft score, FID is reported alongside; evaluation OCR (DuGuangOCR) differs from the OCR used in training (PP-OCRv3) to avoid circularity. English: AnyText-v1.1 Sen.Acc 0.7239, NED 0.8760; ControlNet 0.5837/0.8015; GlyphControl 0.3710-0.5262. https://arxiv.org/html/2311.03054 (primary, preprint/ICLR 2024, 2026-12-15).
- TextDiffuser MARIO-Eval: Microsoft Read API (not open) does detect+recognise; metrics are exact-match word accuracy, precision, recall, F-measure plus CLIPScore and FID. SD 0.0003 accuracy vs TextDiffuser 0.5609. https://arxiv.org/html/2305.10855 (primary, 2026-12-15). Not reproducible locally with the Read API; AnyText's NED is the portable form.
- **Open OCR engines.** PaddleOCR is Apache-2.0, latest numbered release 3.7.0 (2026.06.11), PP-OCRv5 multilingual; the page makes no accuracy claim for stylised or handwritten text (only PaddleOCR-VL is described for handwriting). https://github.com/PaddlePaddle/PaddleOCR (primary, 2026-12-15). docTR, Tesseract, EasyOCR, Florence-2, Qwen2.5-VL: not opened (see Could not verify).
- **Our setup suits it.** The title study has a known intended string. Compute CER = edit distance/len(target) (or 1 - NED) per render, and report the paired delta to the base render at the same seed. A common failure: OCR returns nothing on ornate or damaged lettering, so report "empty read" as its own flag rather than CER 1.0 only.
- **Separating OCR miss from real damage.** Because base renders exist at the same prompt and seed, "base reads, LoRA does not" is a stronger flag than absolute CER. If the base itself is unreadable by OCR (stylised lettering), the metric carries no signal for that prompt.

### 3. Copying of training images

- **Somepalli et al. 2022/2023** (arXiv 2212.03860v3, peer-reviewed CVPR 2023; opened via the HTML text, 2026-12-15, primary):
  - "Above this 0.5 threshold, we observe a significant amount of copying." SSCD > 0.5 selects cases; this is an observation, not a calibrated definition.
  - Stable Diffusion: 9,000 sampled captions searched against the 12M LAION Aesthetics v2 6+ subset (< 0.6% of SD's training data); about 170 had top-1 similarity > 0.5; 1.88% of generations >= 0.5. ImageNet LDM scores "never cross 0.65" and no exact copies were found.
  - SSCD > 0.95 treated as a duplicate inside training data. Close matches were duplicated 34.1 times on average vs 3.1 for typical matches.
  - Benchmark Table 1: SSCD average rank 4.2, DINO (split-product) 4.1. SSCD best on synthetic datasets (99.91 vs 98.92 mAP on IN-Dif-Diagonal), DINO better under IN-Cutmix (93.53 vs 89.78). On SD, the two "often flag the same generated images" but DINO finds more diverse matches with lower pixel similarity.
  - Style vs content: artist-name prompts reproduce known paintings with varying accuracy; "content copying is reduced, however, style copying is still prevalent." Their detection definition is not about style.
- **SSCD model** (arXiv 2202.10261, Meta; MIT code). Trained for copy detection on DISC21 (SimCLR variant, GeM pooling, entropy regulariser, mixup/CutMix InfoNCE). Recommended default `sscd_disc_mixup` (ResNet50, 512-d), `sscd_disc_large` more accurate. Score normalisation (centre then L2) is advised when the target distribution is available. Only stated threshold: cosine > 0.75 for `sscd_disc_mixup` on DISC pairs, about 90% precision. Preprocessing: short edge 288 or square 320, ImageNet norm. https://github.com/facebookresearch/sscd-copy-detection; https://arxiv.org/abs/2202.10261 (opened PDF text; primary, 2026-12-15).
- **Carlini et al. 2023** (arXiv 2301.13188, USENIX Security): defines (l,delta)-extraction with l2 tile distance; delta = 0.15 for extraction, 0.1 for eidetic; 94 SD images met it (109 with manual review) out of about 175 million generations. They explicitly do not cover style copying. https://arxiv.org/html/2301.13188 (primary, 2026-12-15; first 100k characters read). A pixel-tile l2 threshold of this kind is the right test for near-exact replication of one of our 225 images, not for "looks like one artist".
- **For style copies vs content copies** (the operator's "resemblance to one dataset artist"): neither SSCD nor a DINO NN threshold was validated for style resemblance. SSCD is built for edited/near-duplicate copies (blur, crops, overlays), so it is a content-copy detector. DINO-type embeddings catch looser layout/subject matches. Style resemblance is w2's territory (CSD); no cross-reference needed beyond: use SSCD for "this render reproduces a specific training image", NN-DINO for "composition is borrowed", CSD for "manner is borrowed".
- Our existing metric (DINOv2 + SigLIP2 NN, excess over base) already follows the paired design. SigLIP2 is a semantic embedding, so it will rate same-subject images high even when pixels differ; SSCD complements that.

### 4. Diversity across seeds

- **DreamSim** (Fu et al., NeurIPS 2023, arXiv 2306.09344; MIT code, `pip install dreamsim`, 2026-12-15, repo https://github.com/ssundaram21/dreamsim primary; numbers from the paper HTML https://arxiv.org/html/2306.09344v3, first 100k characters). 2AFC human agreement on NIGHTS test: LPIPS(Alex) 70.7, DISTS 86.0, CLIP B/32 83.1, DINO B/16 90.1, OpenCLIP B/32 87.6, concatenated ensemble 90.8, DreamSim 96.2 (the repo shows 96.2% test, 96.9% val for the ensemble). Dataset: 20,019 triplets (15,941/1,958/2,120); images are SD v1.4 renders of "An image of a <category>"; unanimous judgments kept after 10 voting rounds. The ensemble is CLIP+OpenCLIP+DINO ViT-B/16; single-branch variants give about 3x speedup (repo).
  - Limit: human agreement is on object-category photo-realistic-ish SD images, not on painterly style; low-level colour is weighted less than semantic content (abstract). For "crowded/repetitive compositions", this is a feature (layout/semantic similarity), but it may under-react to palette/brushwork collapse.
- **LPIPS** is weaker on human agreement (70.7%) and is dominated by low-level texture, so across seeds it mostly measures texture noise; not recommended as the lead diversity metric. (E4, one benchmark.)
- **Vendi score** (Friedman and Dieng, arXiv 2210.02410): exp(entropy of eigenvalues of a similarity matrix), interpretable as the effective number of distinct items; kernel is the user's choice and decides what diversity means; the paper's images use Inception cosine and a 32x32 pixel kernel, and the two variants can disagree. The paper reports no human-agreement study in what I read. Licence of github.com/vertaix/Vendi-Score not stated on the page. https://arxiv.org/html/2210.02410 (primary, 2026-12-15, first 100k chars).
- **Intra-prompt pairwise distance** is the simplest estimator: for each prompt x strength x CFG cell with N seeds, mean pairwise (1 - cosine) over DINOv2/DreamSim embeddings. Vendi over the same embeddings gives one number per cell and is length-invariant to the pair count. Both need N >= 4 seeds to be stable (G, no source).
- Disagreement/nuance: sets of seeds are compared at fixed prompt; "loss of diversity" is measured relative to the base cell, so the paired design applies at the cell level (see section 6).

### 5. Prompt adherence as prior-damage proxy

- **VQAScore** (Lin et al., ECCV 2024, arXiv 2404.01291; opened the PDF text, primary): P("Yes") of a VQA model to "Does this figure show '{text}'?". Pairwise accuracy (ties calibrated, after Deutsch et al.):
  | Benchmark | CLIPScore | ImageReward | PickScore | VQAScore (CLIP-FlanT5) |
  |---|---|---|---|---|
  | GenAI-Bench-527 image | 52.2 | 58.7 | 57.7 | 63.3 (InstructBLIP 62.4, LLaVA-1.5 62.1) |
  | TIFA160 (pairwise) | 54.1 | 67.3 | 59.4 | see Table 4 (InstructBLIP 70.1) |
  | DrawBench AUROC | 49.1 | 70.4 | 72.3 | InstructBLIP 82.6 |
  | StanfordT23D pairwise | 61.0 | 66.3 | 60.1 | 68.6 |
  Inter-annotator agreement on GenAI-Bench is reported near 0.72 (images, kappa-type measure per paper text). VQAScore ratings were collected from over 15,000 human ratings (abstract page). Open models: CLIP-FlanT5 (authors), InstructBLIP, LLaVA-1.5. Licence of the code/weights not opened.
  - All numbers are on photo-like or general T2I prompts. No stylised-art study in what I read. Absolute VQAScore on a style LoRA is therefore not interpretable; the delta to the base render at the same prompt and seed is the reading that makes sense.
- **CLIPScore** is the weakest metric in every table above (52.2 on GenAI-Bench; 49.1 on DrawBench, about chance). The abstract attributes this to the text encoder acting as a bag of words. Do not rely on it as a prior-damage detector. (E4)
- **GenEval** (Ghosh et al., arXiv 2310.11513, opened): binary pass per image using Mask2Former (COCO, threshold 0.3; counting 0.9) plus CLIP ViT-L/14 colour classification; 553 prompts, four images each; agreement with humans 83% vs CLIPScore-thresholded 80% and inter-annotator 88%. It needs object-level prompts (counting, position, colour) and so is a fixed prompt battery, not something to run on style-study prompts. Licence not stated on the page.
- **TIFA / DSG**: described only secondhand in the VQAScore tables (TIFA with PaLI-17B 73.4/67.8/72.0 on DrawBench/EditBench/COCO-T2I; Davidsonian with ChatGPT + LLaVA 78.8/69.0/76.2); these need an LLM to generate questions. Not opened as primaries.
- Prior damage in our setting is better framed as "does the LoRA still render the prompt's non-style content as the base does", so use the paired VQAScore delta with a fixed non-style prompt set, not absolute adherence on style prompts.

### 6. Computation design: paired vs absolute (deliverable 2)

| Failure | Paired against base render, same prompt + seed | Absolute |
|---|---|---|
| Face identity | cos(ArcFace(LoRA face), ArcFace(base face)); face-detected-in-both flag; low value = drift. The base render is the reference identity. | Not meaningful: nothing to compare to, and no calibrated threshold. |
| Title text | CER(LoRA read, target) minus CER(base read, target); flag "base read OK, LoRA not". | CER vs target is absolute-valid since the intended text is known; report both. |
| Copying | excess over base = NN-sim(LoRA render, train set) minus NN-sim(base render, train set), per SSCD and DINOv2/SigLIP2. | Somepalli's 0.5 SSCD cut and Carlini-style near-exact tests are absolute; the base subtraction removes a prompt's inherent resemblance to the dataset. |
| Diversity | per-cell Vendi / mean pairwise distance ratio to the base cell (LoRA / base). | Absolute diversity depends on prompt and kernel; report only as the ratio. |
| Prompt adherence | VQAScore(LoRA) minus VQAScore(base) on same prompt + seed. | Absolute values cannot be read against the 60-70% agreement band. |

Caveat on pairing: with the same seed and a LoRA of nonzero strength, the LoRA render is not a counterfactual of the base on "the same image" except in composition-level terms. Face/identity comparison assumes a face exists in the same place; if composition changes (which "crowded compositions" implies), the paired comparison conflates composition change with identity drift. (G reasoning, no source.)

### 7. Pitfalls (deliverable 3)

1. **Face detector misses on painted faces.** Document both the detection score and a detected/not flag per image; count face-detect failure rate per checkpoint as a metric; AdaFace's MTCNN preprocessing errors out when no face is found (repo README), so wrap and record. (E4 for AdaFace behaviour)
2. **Detect-then-embed coupling.** Recognition models assume aligned 112x112 crops; a detector landmark error on stylised faces degrades embeddings silently (G). Verify alignment by saving crops for a sample.
3. **Colour channel order.** AdaFace expects BGR, insightface RGB (AdaFace README). A swap changes embeddings without raising an error.
4. **OCR on ornate lettering**: no engine evidence found; expect false misses. Use paired CER against base, check an empty-read count, and consider two engines (PaddleOCR + one VLM) so a flag needs agreement. 2000x768 renders: crop to the title region.
5. **SSCD vs DINO for style copies.** SSCD is trained for edited-copy detection; DINO and SigLIP2 respond to semantic similarity; neither detects "same artist's manner" (Somepalli: content copying drops, "style copying is still prevalent"). A high NN score from SigLIP2 can be same-subject, not copy.
6. **Thresholds do not transfer.** SSCD 0.5 (Somepalli, SD vs LAION) and 0.75 (SSCD README, DISC) differ; SSCD scores depend on the model checkpoint and on normalisation; Carlini's l2 0.15 is on a different distance entirely. With a 225-image reference set the NN distribution is also different from a 12M-image search.
7. **Dataset size effect.** Somepalli report ImageNet LDM correlation 0.6 between intra-class self-similarity and max generation similarity; a small, coherent dataset (ours) has high self-similarity so NN scores will run high for every render; base subtraction is essential.
8. **Vendi kernel sensitivity.** Kernel choice can make every set look diverse or homogeneous (paper's limitations). Fix one kernel and never compare across kernels.
9. **VQAScore/CLIPScore on style prompts.** Not validated on art; CLIPScore is near chance on DrawBench (49.1).
10. **Licences.** InsightFace models non-commercial; AdaFace weights non-commercial; DreamSim MIT; SSCD MIT; PaddleOCR Apache-2.0. Vendi, GenEval, VQAScore licences unverified.

## Implications (ranked)

1. **Add the copy pass first (SSCD column beside the DINOv2/SigLIP2 NN column, all as excess over base).** Best-supported and cheapest of the five, uses the 225 images already available. Wrong if: SSCD excess over base is near zero for the failing checkpoints (the operator's "one artist resemblance" is a style effect SSCD cannot see), which Phase 2 on r11-r15 will show.
2. **Add OCR CER/NED on the title study only, with the known target string, paired with base.** The protocol is standard (AnyText, TextDiffuser) and the target is known. Wrong if: OCR cannot read the base title (ornate type); then use a VLM read or skip.
3. **Add face detect-rate and paired ID cosine as exploratory columns, no threshold.** The mechanism is plausible but no validated threshold or stylised-face evidence exists. Wrong if: the detector fails on a large share of base renders (then the column is empty and costs only compute).
4. **Add diversity per cell as DreamSim (or DINOv2) mean pairwise distance and Vendi, as a ratio to the base cell.** Needs enough seeds per cell. Wrong if: cells have fewer than about 4 seeds.
5. **Prompt adherence: VQAScore delta on a fixed non-style prompt set, run only at checkpoint level.** Best human-agreement of the adherence options; leave CLIPScore out. Wrong if: VQAScore delta shows no ordering across r11-r15 that matches the operator's prior-damage verdicts.
6. **Thresholds: none from literature carry over. Set them from the r11-r15 verdicts (ROC per metric), as the brief already says.** The only published numbers (SSCD 0.5, 0.75; Carlini l2 0.15; DreamSim 96.2% agreement) are for different datasets and tasks.

## Could not verify

- A validated ArcFace/insightface cosine threshold for "same person" and its behaviour on stylised faces; PhotoMaker / IP-Adapter-FaceID evaluation protocols. Tried: one search and the InstantID paper (no identity score reported). buffalo_l vs antelopev2 recognition backbones and their LFW/IJB numbers not retrieved.
- Face-detector failure rates (SCRFD/RetinaFace) on paintings or generated art; only qualitative domain-shift statements via search summaries (ArtFace 2504.00558, SCITEPRESS 2021) which were not opened.
- OCR comparison on stylised/ornate text (docTR, Tesseract, EasyOCR, Florence-2, Qwen2.5-VL as OCR); GlyphControl and Ideogram/Flux text-eval protocols; any CER thresholds for "damaged".
- VQAScore, Vendi and GenEval code licences; TIFA and DSG primary papers (only seen as rows in the VQAScore tables).
- Which SSCD checkpoint/normalisation Somepalli used for the 0.5 cut; whether 0.5 is comparable to the README's 0.75.
- LPIPS human-agreement on stylised images; DreamSim behaviour on paintings (only SD-v1.4 object-prompt validation seen). DreamSim paper text past the first 100k characters not read.
- Carlini et al. text past 100k characters not read.

## Open questions

- Run SCRFD (buffalo_l/antelopev2) on the existing base renders to measure the detect rate on our painterly portraits before building the face column (a local one-hour check; w5 can price it).
- Does SSCD excess over base separate the operator's "overbaked/copy" checkpoints from "best" in r11-r15? Phase 2 answers it.
- Is OCR CER monotone in strength for the title study (the operator saw damage above about 0.75)? A quick check on existing title-study renders.
- Which embedding best reflects "crowded/repetitive composition": DreamSim, DINOv2 patch features, or a VLM object count? Needs a sample hand-labelled by the operator.
- Style resemblance to a single artist: owned by w2 (CSD); w4 offers only the NN copy columns.

## Sources

- https://arxiv.org/abs/2212.03860 and https://arxiv.org/html/2212.03860v3 · primary (peer-reviewed, CVPR 2023) · 2026-12-15 · copy thresholds, SSCD vs DINO, style vs content
- https://arxiv.org/abs/2202.10261 (PDF text) · primary · 2026-12-15 · what SSCD is trained for
- https://github.com/facebookresearch/sscd-copy-detection · primary · 2026-12-15 · MIT, checkpoints, 0.75 threshold, normalisation
- https://arxiv.org/html/2301.13188 · primary (USENIX Security 2023) · 2026-12-15 · extraction definition, l2 0.15
- https://arxiv.org/abs/2404.01291 (PDF text, saved locally and read via pdftotext) · primary (ECCV 2024) · 2026-12-15 · VQAScore human agreement tables
- https://arxiv.org/html/2310.11513 · primary · 2026-12-15 · GenEval scoring and 83% agreement
- https://arxiv.org/abs/2306.09344, https://arxiv.org/html/2306.09344v3 · primary (NeurIPS 2023) · 2026-12-15 · DreamSim 2AFC table, dataset
- https://github.com/ssundaram21/dreamsim · primary · 2026-12-15 · MIT, variants, NIGHTS val/test
- https://arxiv.org/html/2210.02410 · primary · 2026-12-15 · Vendi definition and kernel dependence
- https://arxiv.org/html/2311.03054 · primary (preprint/ICLR 2024) · 2026-12-15 · AnyText Sen.Acc/NED protocol, numbers
- https://arxiv.org/html/2305.10855 · primary (NeurIPS 2023) · 2026-12-15 · MARIO-Eval OCR metrics, Read API
- https://github.com/PaddlePaddle/PaddleOCR · primary · 2026-12-15 · Apache-2.0, v3.7.0, no stylised-text claim
- https://github.com/deepinsight/insightface · primary · 2026-12-15 · MIT code, non-commercial models, buffalo_l licensing note
- https://github.com/mk-minchul/AdaFace · primary · 2026-12-15 · weights licence, MTCNN dependency, BGR input
- https://arxiv.org/html/2401.07519 · primary · 2026-12-15 · antelopev2 usage, no identity score reported
- WebSearch result summaries (not opened pages): https://nivratti.github.io/ekyc-encyclopedia/02-biometrics-face/face-matching-thresholds (community); https://www.scitepress.org/Papers/2021/102437 and https://arxiv.org/html/2504.00558v2 (secondary) · 2026-12-15 · qualitative face-on-art caveats, marked secondhand
- Not used: arxiv 2311.16965 was fetched by mistake and is unrelated.
