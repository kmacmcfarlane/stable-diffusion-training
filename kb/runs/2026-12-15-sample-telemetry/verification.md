---
run: 2026-12-15-sample-telemetry
date: 2026-12-15
sampled: 12
supported: 11
partial: 1
contradicted: 0
not_found: 0
unreachable: 0
gate: PASS
---
# Verification — 2026-12-15-sample-telemetry

## Security check
none found. All five findings files were read in full. A few lines are imperative in form (for example "Turn on; no code", "Do not log NIQE or BRISQUE", "Do not use FID/KID at ~200 images"). They are design recommendations about metrics and flags, addressed to the research reader about the subject. They are not requests to an agent to run, fetch, write or override anything. No control-tag or markup text, no claimed operator or harness text, no URL presented as something to execute. Every finding has a source with a tier and a date; the snippet-only sources are labelled secondhand.

Scanner flags: none

## Sampled claims
| # | File | Claim (short) | Source | Opened | Verdict | Note (source excerpt ≤20 words, prefixed data:) |
|---|---|---|---|---|---|---|
| 1 | w2-style-metrics.md | CMMD human study: 3 raters/pair, 1633 PartiPrompts, FID 21.40 vs 18.42 favoured the worse model, humans 92.5% vs 6.9% | https://arxiv.org/pdf/2401.09603 | WebFetch https://arxiv.org/pdf/2401.09603 p. 5 | SUPPORTED | data: Table 3: FID 21.40/18.42, CMMD 0.721/0.951, human preference 92.5%/6.9%; 3 independent raters, 1633 prompts |
| 2 | w2-style-metrics.md | Gram loss r=0.041, CLIP-I r=0.168, LPIPS r=-0.404 vs human style ratings, n=878 pairs | https://arxiv.org/abs/2611.19475 | WebFetch https://arxiv.org/abs/2611.19475 | PARTIAL | data: 878 pairs rated in total; abstract does not confirm per-metric n, correlations likely on 728 seen-style pairs |
| 3 | w3-low-level-stats.md | APG saturation: mean HSV S; SDXL w=15 0.28 CFG vs 0.18 APG; SD2.1 0.36 vs 0.27; EDM2-S 0.46 vs 0.33 | https://arxiv.org/html/2410.02416 | WebFetch https://arxiv.org/html/2410.02416 | SUPPORTED | data: "compute the mean of the saturation channel"; SDXL 0.28 to 0.18, SD2.1 0.36 to 0.27, EDM2-S 0.46 to 0.33 |
| 4 | w3-low-level-stats.md | pyiqa licence is PolyForm Noncommercial 1.0.0 | https://raw.githubusercontent.com/chaofengc/IQA-PyTorch/main/LICENSE | WebFetch https://raw.githubusercontent.com/chaofengc/IQA-PyTorch/main/LICENSE | SUPPORTED | data: "# PolyForm Noncommercial License 1.0.0" |
| 5 | w3-low-level-stats.md | AIGIQA-20K zero-shot: Q-Align 0.746 SRCC full set; NIQE 0.19, BRISQUE 0.28, MUSIQ 0.51 default-CFG; CLIP-IQA 0.33 | https://arxiv.org/html/2404.03407v1 | WebFetch https://arxiv.org/html/2404.03407v1 | SUPPORTED | data: qalign 0.7461; niqe 0.1900; brisque 0.2755; musiq 0.5111; clipiqa 0.3311 full set; 20,000 images, 420,000 ratings |
| 6 | w4-failure-detectors.md | Somepalli: SSCD > 0.5 selects significant copying; 1.88% of SD generations; ~170 of 9,000 | https://arxiv.org/html/2212.03860v3 | WebFetch https://arxiv.org/html/2212.03860v3 | SUPPORTED | data: "Above this 0.5 threshold, we observe a significant amount of copying"; approximate 1.88% of random generations |
| 7 | w4-failure-detectors.md | DreamSim 96.2 vs LPIPS-Alex 70.7 vs DINO B/16 90.1 2AFC on NIGHTS test | https://arxiv.org/html/2306.09344v3 | WebFetch https://arxiv.org/html/2306.09344v3 | SUPPORTED | data: LPIPS AlexNet-Linear 70.7; DINO ViT B/16 CLS 90.1; Ensemble tuned 96.2 overall |
| 8 | w4-failure-detectors.md | SSCD README: cosine > 0.75 means copies at ~90% precision for sscd_disc_mixup on DISC | https://github.com/facebookresearch/sscd-copy-detection | WebFetch https://github.com/facebookresearch/sscd-copy-detection | SUPPORTED | data: "embedding cosine similarity greater than 0.75 are copies with 90% precision" |
| 9 | w5-training-toolkit.md | musubi-tuner PR #63 (validation loss) is an open draft; moved to draft 2025-02-09; 2025-11-10 "state of this" comment | https://github.com/kohya-ss/musubi-tuner/pull/63 | WebFetch https://github.com/kohya-ss/musubi-tuner/pull/63 | SUPPORTED | data: still a draft, not merged; moved back to draft Feb 9, 2025; Nov 10, 2025 comment asks state |
| 10 | w5-training-toolkit.md | pyiqa 0.1.17 released 2026-11-28, licence PolyForm-Noncommercial-1.0.0 | https://pypi.org/pypi/pyiqa/json | WebFetch https://pypi.org/pypi/pyiqa/json | SUPPORTED | data: Latest 0.1.17, uploaded 2026-11-28; license_expression PolyForm-Noncommercial-1.0.0 |
| 11 | w1-practice.md | SimpleTuner docs: CLIP score is prompt alignment not quality; 0.33 can outperform 0.36 in human analysis; ~5,000 prompts | https://github.com/bghira/SimpleTuner/blob/main/documentation/evaluation/CLIP_SCORES.md | WebFetch https://github.com/bghira/SimpleTuner/blob/main/documentation/evaluation/CLIP_SCORES.md | SUPPORTED | data: "not at all related to image quality/fidelity"; .33 "can outperform" .36 in human analysis; ~5,000 prompts |
| 12 | w2-style-metrics.md | LAION aesthetic predictor 56.8% on Pick-a-Pic test; PickScore 70.5, HPS 66.7, experts 68.0 | https://arxiv.org/html/2305.01569v2 | WebFetch https://arxiv.org/html/2305.01569v2 | SUPPORTED | data: aesthetics score (56.8) near random baseline; PickScore 70.5%, HPS 66.7%, human experts 68.0% |

## Axis scores
| Axis | Mandatory | Score | Evidence |
|---|---|---|---|
| 1 Coverage | M | 2 | All five sub-questions have a lane. Unread items are listed as threads not pulled and under "Could not verify". |
| 2 Grounding | M | 2 | 11 of 12 sampled claims SUPPORTED; none CONTRADICTED or NOT_FOUND. |
| 3 Citation fidelity | M | 2 | Figures matched the sources exactly (#1, #3, #5, #7, #8). The one PARTIAL (#2) is a sample-size detail the abstract does not break down. |
| 4 Source quality | M | 2 | Mostly primary papers, docs and source. Snippet-only sources are labelled secondhand and not used for load-bearing figures. |
| 5 Recency | M | 2 | All retrieved 2026-12-15; version and date claims (#9, #10) match the live pages. |
| 6 Triangulation | - | 1 | Most metric claims rest on one paper each; this is stated in the lanes. |
| 7 Disagreement handling | - | 2 | Lanes name conflicts (OneTrainer vs spacepxl; CSD retrieval vs Frochte; SSCD 0.5 vs 0.75). |
| 8 Calibration | M | 2 | Lanes label hypotheses "uncalibrated", "proposed ≠ validated", grade G or E4. Sampled claims did not overstate their sources. |
| 9 Implicit requirements | M | 2 | Licences, public-repo constraints, base-paired design and domain limits are raised unprompted. |
| 10 Synthesis | M | n/a | No synthesis file in the checked set. The lanes' ranked implications are consistent with each other. |
| 11 Actionability | - | 2 | Ranked implications with "wrong if" conditions in each lane. |
| 12 Efficiency | - | 2 | Lanes stayed in budget and reported gaps instead of padding. |
| S1 Human agreement shown | M | 2 | Agreement figures were checked (#1, #2, #5, #7, #12). Metrics with none (Laplacian, ArcFace bands) are flagged as unvalidated. |
| S2 Domain fit | M | 2 | Photo-only bases are named as limits (#1, #7 caveats). StyleJudge and CSD art evidence is noted. |
| S3 Style vs damage separation | M | 2 | Stated per metric, or stated as unable to separate (CMMD, CLIP-I, Laplacian). |
| S4 Open code, version, licence | M | 1 | Verified #4, #8, #10. DINOv2, SigLIP2, CSD-weight and DreamSim-weight licences are unverified, and the lanes say so. |
| S5 Cost | opt | 1 | pyiqa timings come from a repo CSV with no units; the rest are labelled estimates. |
| S6 Preprint vs peer-reviewed | opt | 2 | Marked per source in each lane. |

## Gate
PASS. Every mandatory axis scored 1 or higher (Synthesis is n/a, with no evidence to score) and no security defect was found.

## Suggested follow-ups
- w2 StyleJudge: confirm the sample size behind the three correlations (728 vs 878 pairs) from the full text.
- w4: face-ID thresholds and the detector rate on painted faces (thread T1) remain unsupported; calibrate in Phase 2.
- w2: the CSD AUC 0.54 claim (World Editing) is snippet-only; open arXiv 2610.02331 before relying on it.
- w5: licences for DINOv2, SigLIP2, CSD, DreamSim and PaddleOCR weights (thread T4) are still unchecked.
- w3: the pyiqa efficiency CSV units and input size are unstated; do not treat its seconds figures as firm.
