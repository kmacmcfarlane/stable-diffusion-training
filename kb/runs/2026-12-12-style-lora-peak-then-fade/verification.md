---
run: 2026-12-12-style-lora-peak-then-fade
date: 2026-12-12
sampled: 14
supported: 13
partial: 1
contradicted: 0
not_found: 0
unreachable: 0
gate: PASS
---
# Verification — 2026-12-12-style-lora-peak-then-fade

## Security check
No instruction-shaped text found in the seven findings files, which I read in full. One borderline pattern, adjudicated as benign: each lane's "Implications" section, and l1 most of all (l1-musubi-code-facts.md lines 149-156), phrases recommendations to the operator in the imperative (a "do not run X with defaults" style). These address the operator's design decision, not an agent, and request no fetch, write, run or override. No control-tag-, markup- or prompt-shaped text. No findings without a source. Sources lacking a date or tier: none seen; w2 and w6 say plainly which sources were seen only as search snippets.

Scanner flags: none

## Sampled claims
| # | File | Claim (short) | Source | Opened | Verdict | Note (source excerpt ≤20 words, prefixed data:) |
|---|---|---|---|---|---|---|
| 1 | l1 | LoRA scale = alpha/rank; alpha None or 0 means alpha = rank (lora.py:93-94) | musubi-tuner clone, networks/lora.py | Read <staging>/corpus/musubi-tuner/src/musubi_tuner/networks/lora.py | SUPPORTED | data: alpha = self.lora_dim if alpha is None or alpha == 0 else alpha; self.scale = alpha / self.lora_dim |
| 2 | l1 | Post-hoc EMA defaults beta 0.95; each file is one EMA step; sigma_rel mode first file weight 0; oldest file weight .774 for 6 files | musubi-tuner clone, lora_post_hoc_ema.py | Read <staging>/corpus/musubi-tuner/src/musubi_tuner/lora_post_hoc_ema.py | SUPPORTED | data: beta = (1 - 1 / t) ** (gamma + 1), t = i + 1; --beta default 0.95; 0.95^5 = 0.774 |
| 3 | l1 | `--lr_scheduler constant` with nonzero warmup raises ValueError | musubi-tuner clone, training/trainer_base.py | Read <staging>/corpus/musubi-tuner/src/musubi_tuner/training/trainer_base.py | SUPPORTED | data: if name == SchedulerType.CONSTANT: return wrap_check_needless_num_warmup_steps(...) ; raises ValueError "does not require `num_warmup_steps`" |
| 4 | l1 | ideogram4_shift formula: sigmoid(base_mean + 0.5 ln(px/512²) + 1.5 z), clamp about [5.5e-4, 0.99988] | musubi-tuner clone, training/timesteps.py | Read <staging>/corpus/musubi-tuner/src/musubi_tuner/training/timesteps.py | SUPPORTED | data: mean = base_mean + 0.5 * math.log(image_pixels / (512 * 512)); std: float = 1.5; clamp(1.0 - t_max, 1.0 - t_min) |
| 5 | l1 | No caption-dropout key in the dataset config schema | musubi-tuner clone, dataset/config_utils.py | Read <staging>/corpus/musubi-tuner/src/musubi_tuner/dataset/config_utils.py | SUPPORTED | data: schema keys are caption_extension, batch_size, num_repeats, resolution, enable_bucket, bucket_no_upscale; no dropout key. A repo-wide grep found only wan/clip.py hits, which are unrelated. |
| 6 | w4 | Memorisation onset time is proportional to dataset size P (Favero et al.); steps, not epochs, control tau_mem | https://arxiv.org/abs/2505.16959 | WebFetch https://arxiv.org/abs/2505.16959 | PARTIAL | data: "memorization time is proportional to the dataset size"; the abstract page does not address steps versus epochs. The PDF fetch returned binary only. |
| 7 | w3 | Biderman: LoRA more LR-sensitive than full FT; best LoRA LR about 10x full-FT LR, 5e-5 to 5e-4; alpha = 2r recommended | https://arxiv.org/pdf/2405.09673 | WebFetch https://arxiv.org/pdf/2405.09673 p. 12 | SUPPORTED | data: "LoRA is more sensitive to learning rates ... one order of magnitude higher ... 5e-5 and 5e-4"; recommends α = 2r |
| 8 | w3 | Biderman: LoRA forgets less than weight decay and attention dropout; weight decay worsens at long training | https://arxiv.org/pdf/2405.09673 | WebFetch https://arxiv.org/pdf/2405.09673 p. 9 | SUPPORTED | data: "LoRA forgets less than attention dropout and weight decay ... weight decay starts to generally deteriorate at longer training durations" |
| 9 | w6 | Dodge et al. Table 3 std of validation score: MRPC .061, RTE .069, CoLA .101, SST .0028; WI and DO contribute comparably | https://arxiv.org/pdf/2002.06305 | WebFetch https://arxiv.org/pdf/2002.06305 p. 5 | SUPPORTED | data: Total .061 .069 .101 .0028; RTE WI .066, DO .067; a fraction of runs diverge on MRPC, RTE, CoLA |
| 10 | w5 | Style-Friendly: style emerges in first 10% of steps; log-SNR ~ N(-6, σ≥2); LoRA rank 32, LR 1e-4, 300 steps, batch 1 with 4-step accumulation | https://arxiv.org/html/2411.14793 | WebFetch https://arxiv.org/html/2411.14793 | SUPPORTED | data: "Styles emerge in the initial 10% of denoising steps"; μlow = −6, σlarge ≥ 2; rank 32, 1e-4, 300 steps, batch 1, accumulation 4 |
| 11 | w5 | Default sampler spends 67.8% of draws at t>0.5 (computed from mean 0.693, std 1.5) | musubi-tuner clone, training/timesteps.py | Read <staging>/corpus/musubi-tuner/src/musubi_tuner/training/timesteps.py | SUPPORTED | data: parameters (mean 0.5·ln4 = 0.693, std 1.5) match. P(t>0.5) = Φ(0.693/1.5) = Φ(0.462) = 0.678, which I checked by hand. |
| 12 | w1 | Ma & Yarats: untuned linear warmup of 2/(1−β2) iterations (about 2000 steps at β2 = 0.999) | https://arxiv.org/abs/1910.04209 | WebFetch https://arxiv.org/abs/1910.04209 | SUPPORTED | data: "linear warmup over 2/(1−β2) training iterations" |
| 13 | w2 | Frequency-Aware Dropout: LoRA, 6 concepts (4 public figures, 2 character styles), about 50 images each, 1,500 steps; trigger never dropped | https://arxiv.org/html/2603.27199v1 | WebFetch https://arxiv.org/html/2603.27199v1 | SUPPORTED | data: "50 images from the web"; "1,500 steps per concept"; "We do not apply dropout to the trigger token itself" |
| 14 | w1 | Smith & Le: SGD noise scale g = ε(N/B − 1) ≈ εN/B | https://arxiv.org/abs/1710.06451 | WebFetch https://arxiv.org/abs/1710.06451 | SUPPORTED | data: g = ε(N/B − 1) ≈ εN/B; noise rises with learning rate and set size, falls with batch size |

## Axis scores
| Axis | Mandatory | Score | Evidence |
|---|---|---|---|
| 1 Coverage | yes | 2 | All seven mechanisms and the sub-questions are covered across seven lanes. Seven unpulled threads are named in the brief. |
| 2 Grounding | yes | 2 | 13 of 14 sampled claims SUPPORTED. Every l1 code fact was re-read in the local clone and matched, including the computed EMA weights and the 67.8% fraction. |
| 3 Citation fidelity | yes | 2 | Numbers matched (Dodge Table 3, Biderman LR range, Style-Friendly settings, FAD counts). The one PARTIAL (#6) is the steps-not-epochs wording. The lane read the full PDF, and I saw only the abstract. |
| 4 Source quality | yes | 1 | The core sources are primary and the code is read locally. Many papers (w4, w1, w3 LoRA+, rsLoRA) were read at abstract level only, and w2, w6 lean on search snippets. All of this is disclosed under "Could not verify". |
| 5 Recency | yes | 2 | All retrieval dates are 2026-12-12. Code is pinned to commit f8a1b03. |
| 6 Triangulation | no | 1 | Mechanism claims mostly rest on a single paper each, and the gaps are named. |
| 7 Disagreement handling | no | 2 | Style-Friendly versus K-LoRA, and BFL versus kohya #1497, are named as disagreements. l1 corrects w3 (LoRA+ exists) and w5 (flag effects), and says so. |
| 8 Calibration | yes | 2 | Confidence labels are cautious. Absence of evidence is flagged as weak, and inferences are separated from code facts. |
| 9 Implicit requirements | yes | 2 | Each lane gives predictions, discriminating tests and regime caveats. |
| 10 Synthesis | yes | n/a | No synthesis file was in the sample scope. Only lane findings were checked. |
| 11 Actionability | no | 2 | Ranked implications and cheap tests are present in each lane. |
| 12 Efficiency | no | n/a | Not assessed by claim sampling. |
| S1 Primary paper read | yes | 1 | Primary sources are cited, but many are abstract-only. The brief and lanes admit it (w4: only Favero read in full). Preprint versus peer-reviewed is marked. |
| S2 Regime match | yes | 2 | Borrowed results state regime and dataset size (e.g. Biderman Llama-2-7B, Dodge BERT, Style-Friendly 300 steps). Results are graded G. |
| S3 Evidence grade | yes | 2 | Grades E4/E5/G and an agree/contradict/new tag appear in the sampled lanes. |
| S4 Prediction and test | yes | 2 | Present for every mechanism, and cheap enough for one GPU. |
| S5 Effect size | no | 2 | Numbers are reported (Dodge std, fraction tables, EMA weights). |
| S6 Trainer behaviour from code | yes | 2 | l1 reads a pinned clone, and five sampled code facts check out against the files. w3 and w5 used fetch summaries, and l1 supersedes them. |

## Gate
PASS. Every mandatory axis scored at least 1, and no security defect was found. The weakest mandatory axes are 4 and S1 (abstract-level reading of many papers), both scored 1.

## Suggested follow-ups
- Re-confirm the Favero "steps, not epochs" statement (w4 F1) against the PDF text. I could not read the PDF here; the abstract supports only "proportional to dataset size".
- w1 cites arXiv IDs such as 2610.22945 and w3 cites 2609.10656 and 2606.12883. They were not sampled; spot-check that they resolve to the stated titles before the KB cites them.
- Thin coverage: Style-Friendly per-sigma ablations and images per style (brief thread T1) and the Frequency-Aware Dropout results tables (w2 read these through a summary).
- The bitsandbytes AdamW8bit default weight decay is still open (l1). It matters for the w3 weight-decay arithmetic, which assumes 1e-2.
- w6's practitioner sweep sources (Civitai, Medium) returned 403 and were not used as claims. Any peak-then-fade report there remains unchecked.
