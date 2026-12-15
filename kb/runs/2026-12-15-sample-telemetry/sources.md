---
run: 2026-12-15-sample-telemetry
date: 2026-12-15
retrieved: 2026-12-15
---
# Sources (by lane, as each lane listed them)

## w1-practice
- <staging>/ (this lane's raw copies under scratchpad/w1raw, read only)
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/training/trainer_base.py · primary · 2026-12-15 · logging keys, sample logging, no validation
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/training/parser_common.py · primary · 2026-12-15 · log flags, grad metrics
- https://github.com/kohya-ss/musubi-tuner/blob/main/docs/dataset_config.md and docs/advanced_config.md · primary · 2026-12-15 · no validation options; log_with
- https://api.github.com/repos/kohya-ss/musubi-tuner/releases/latest · primary · 2026-12-15 · v0.3.6
- https://raw.githubusercontent.com/kohya-ss/sd-scripts/main/docs/validation.md · primary · 2026-12-15 · validation loss
- https://raw.githubusercontent.com/kohya-ss/sd-scripts/main/train_network.py · primary · 2026-12-15 · val log keys, options
- https://github.com/kohya-ss/sd-scripts/blob/main/docs/train_README-ja.md · primary · 2026-12-15 · sample options
- https://raw.githubusercontent.com/bghira/SimpleTuner/main/documentation/evaluation/EVAL_LOSS.md · primary · 2026-12-15
- https://github.com/bghira/SimpleTuner/blob/main/documentation/evaluation/CLIP_SCORES.md · primary · 2026-12-15
- https://raw.githubusercontent.com/bghira/SimpleTuner/main/documentation/OPTIONS.md · primary · 2026-12-15 · webhook, eval options
- https://api.github.com/repos/bghira/SimpleTuner/releases/latest · primary · v5.1.0, 2026-12-09
- https://raw.githubusercontent.com/ostris/ai-toolkit/main/toolkit/config_modules.py and jobs/process/BaseSDTrainProcess.py · primary · 2026-12-15
- https://github.com/Nerogar/OneTrainer/wiki/How-Validation-works · primary (wiki) · 2026-12-15
- https://github.com/spacepxl/demystifying-sd-finetuning · secondary · 2026-12-15 · fixed-noise validation loss
- https://civarchive.com/articles/37807/anima-loss-lora-analyzing-lora-training-results-with-timestep-loss · community · 2026-12-15
- https://civarchive.com/articles/14941/optimizing-lora-performance-introducing-alpha-versions-of-epoch-and-strength-analyzer-scri · community · 2026-12-15

## w2-style-metrics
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

## w3-low-level-stats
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

## w4-failure-detectors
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

## w5-training-toolkit
- https://github.com/kohya-ss/musubi-tuner · primary · 2026-12-15 · front page, log_grad_metrics mention
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/docs/dataset_config.md · primary · 2026-12-15 · no validation settings
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/docs/advanced_config.md · primary · 2026-12-15 · log_grad_metrics, timestep options
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/hv_train_network.py · primary · 2026-12-15 · call_dit target, no validation
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/training/trainer_base.py · primary · 2026-12-15 · hooks, logging, no val loop
- https://github.com/kohya-ss/musubi-tuner/pull/63 · primary · 2026-12-15 · open draft validation PR
- https://github.com/kohya-ss/sd-scripts/pull/914 · primary · 2026-12-15 · sd-scripts validation loss, merged 2026-01-19
- https://raw.githubusercontent.com/bghira/SimpleTuner/main/documentation/evaluation/EVAL_LOSS.md · primary · 2026-12-15 · SimpleTuner eval loss options
- https://arxiv.org/abs/2302.04841 · primary (NeurIPS 2023) · 2026-12-15 · fixed-input loss as stopping rule
- https://arxiv.org/abs/2609.26392 · primary preprint · 2026-12-15 · test loss vs overfitting in diffusion
- https://arxiv.org/abs/2410.21228 · primary preprint · 2026-12-15 · intruder dimensions (LLM)
- https://discuss.huggingface.co/t/training-from-scratch/35433/10 · community · seen via search summary only · re-seeded validation noise
- https://medium.com/@damian0815/fine-tuning-stable-diffusionwith-validation-3fe1395ab8c3 · community · 403, search summary only
- https://pypi.org/pypi/pyiqa/json · primary · 2026-12-15 · version, licence, deps
- https://pypi.org/pypi/open-clip-torch/json · primary · 2026-12-15 · version, licence, deps
- https://pypi.org/pypi/insightface/json · primary · 2026-12-15 · version, licence note
- https://pypi.org/pypi/dreamsim/json , https://pypi.org/pypi/vendi-score/json , https://pypi.org/pypi/lpips/json , https://pypi.org/pypi/clean-fid/json , https://pypi.org/pypi/torchmetrics/json , https://pypi.org/pypi/paddleocr/json , https://pypi.org/pypi/transformers/json · primary · 2026-12-15 · versions, licences
- https://github.com/deepinsight/insightface/tree/master/python-package · primary · 2026-12-15 · MIT code, non-commercial models
- https://github.com/learn2phoenix/CSD · primary · 2026-12-15 · CSD licence and weights
- https://github.com/chaofengc/IQA-PyTorch and https://raw.githubusercontent.com/chaofengc/IQA-PyTorch/main/tests/Efficiency_benchmark.csv · primary · 2026-12-15 · licences, metric list, 3090/V100 timing
- https://github.com/ssundaram21/dreamsim · primary · 2026-12-15 · ensemble, 224 px, MIT
- Local: .../worktrees/caption-poc/scripts/skew_metric.py, .../worktrees/knowledge-base/scripts/lora_ema.py, kb/notes/practices/peak-then-fade.md, kb/runs/2026-12-15-sample-telemetry/00-brief.md · primary · read 2026-12-15
