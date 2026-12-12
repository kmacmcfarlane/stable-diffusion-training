---
question: Why does a style LoRA's effect on out-of-distribution subjects peak at an early or isolated checkpoint and then fade back toward the base model with further training, instead of overfitting and breaking the model, and when does each outcome happen?
run: 2026-12-12-style-lora-peak-then-fade
date: 2026-12-12
retrieved: 2026-12-12
intensity: standard
shape: kb
confidence: well-supported
supersedes: []
volatile: true
audience: agents
---
# Sources — 2026-12-12-style-lora-peak-then-fade

One line per source as each lane listed it: URL or path · tier · retrieved · what it was used for · lane.
Code paths (l1) are repo-relative in kohya-ss/musubi-tuner at commit f8a1b03 (2026-09-27).
Sources marked "search summary only" or "snippet" were not opened and carry no claim.

## l1-musubi-code-facts

- src/musubi_tuner/ideogram4_train_network.py @f8a1b03 · primary code · 2026-12-12 · defaults, CFG sampling path, loss, weighting rejection · l1-musubi-code-facts
- src/musubi_tuner/training/trainer_base.py @f8a1b03 · primary code · 2026-12-12 · optimizer, scheduler, seed, timesteps, loop, sampling RNG · l1-musubi-code-facts
- src/musubi_tuner/training/parser_common.py @f8a1b03 · primary code · 2026-12-12 · all CLI defaults · l1-musubi-code-facts
- src/musubi_tuner/training/timesteps.py @f8a1b03 · primary code · 2026-12-12 · ideogram4_shift formula · l1-musubi-code-facts
- src/musubi_tuner/training/sampling_prompts.py @f8a1b03 · primary code · 2026-12-12 · prompt keys, sample triggers · l1-musubi-code-facts
- src/musubi_tuner/training/train_utils.py @f8a1b03 · primary code · 2026-12-12 · checkpoint pruning · l1-musubi-code-facts
- src/musubi_tuner/networks/lora.py @f8a1b03 · primary code · 2026-12-12 · scale, init, dropouts, LoRA+, max-norm, multiplier · l1-musubi-code-facts
- src/musubi_tuner/networks/lora_ideogram4.py @f8a1b03 · primary code · 2026-12-12 · target modules · l1-musubi-code-facts
- src/musubi_tuner/lora_post_hoc_ema.py @f8a1b03 · primary code · 2026-12-12 · post-hoc EMA (weights recomputed in scratch) · l1-musubi-code-facts
- src/musubi_tuner/ideogram4/ideogram4_utils.py @f8a1b03 · primary code · 2026-12-12 · generate_images CFG, initial_sigma · l1-musubi-code-facts
- src/musubi_tuner/ideogram4/sampler_configs.py and ideogram4_scheduler.py @f8a1b03 · primary code · 2026-12-12 · presets, schedule · l1-musubi-code-facts
- src/musubi_tuner/ideogram4/sampling_policy.py, ideogram4_model.py, ideogram4_quantized_loading.py @f8a1b03 · primary code · 2026-12-12 · CFG policy, checkpointing, fp8 · l1-musubi-code-facts
- src/musubi_tuner/ideogram4_generate_image.py @f8a1b03 · primary code · 2026-12-12 · reference-inference flags · l1-musubi-code-facts
- src/musubi_tuner/dataset/config_utils.py, image_video_dataset.py, bucket.py, cache_io.py @f8a1b03 · primary code · 2026-12-12 · data seed/shuffle, timestep buckets, no caption dropout · l1-musubi-code-facts
- src/musubi_tuner/flux_2_train_network_self_flow.py, minimax_h3_train_network.py @f8a1b03 · primary code · 2026-12-12 · only EMA / uncond machinery elsewhere · l1-musubi-code-facts
- docs/ideogram4.md and pyproject.toml @f8a1b03 · primary doc/config · 2026-12-12 · FP8 base, CFG note, dependency pins · l1-musubi-code-facts

## w1-optimizer-noise-averaging

- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/lora_post_hoc_ema.py · primary · 2026-12-12 · post-hoc EMA script · w1-optimizer-noise-averaging
- https://api.github.com/repos/kohya-ss/musubi-tuner/commits?path=src/musubi_tuner/lora_post_hoc_ema.py · primary · 2026-12-12 · script dates · w1-optimizer-noise-averaging
- https://api.github.com/repos/kohya-ss/musubi-tuner/git/trees/main?recursive=1 · primary · 2026-12-12 · file list (truncated) · w1-optimizer-noise-averaging
- https://api.github.com/repos/kohya-ss/musubi-tuner/commits?per_page=1 · primary · 2026-12-12 · head commit · w1-optimizer-noise-averaging
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/training/parser_common.py · primary · 2026-12-12 · defaults · w1-optimizer-noise-averaging
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/training/trainer_base.py · primary · 2026-12-12 · hooks, scheduler · w1-optimizer-noise-averaging
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/hv_train_network.py · primary · 2026-12-12 · no EMA · w1-optimizer-noise-averaging
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/docs/ideogram4.md · primary · 2026-12-12 · no EMA text · w1-optimizer-noise-averaging
- https://raw.githubusercontent.com/ostris/ai-toolkit/main/toolkit/ema.py · primary · 2026-12-12 · w1-optimizer-noise-averaging
- https://raw.githubusercontent.com/ostris/ai-toolkit/main/config/examples/train_lora_flux_24gb.yaml · primary · 2026-12-12 · w1-optimizer-noise-averaging
- https://raw.githubusercontent.com/bghira/SimpleTuner/main/documentation/OPTIONS.md · primary · 2026-12-12 · w1-optimizer-noise-averaging
- https://ar5iv.labs.arxiv.org/html/2312.02696 · secondary mirror of primary · 2026-12-12 · post-hoc EMA · w1-optimizer-noise-averaging
- https://arxiv.org/abs/2404.02241 · primary abstract · 2026-12-12 · LCSC · w1-optimizer-noise-averaging
- https://arxiv.org/abs/2209.14981 · primary abstract · 2026-12-12 · LAWA · w1-optimizer-noise-averaging
- https://arxiv.org/abs/1803.05407 · primary abstract · 2026-12-12 · SWA · w1-optimizer-noise-averaging
- https://arxiv.org/abs/2306.03241 · primary abstract · 2026-12-12 · early averaging high LR · w1-optimizer-noise-averaging
- https://arxiv.org/abs/2203.05482 · primary abstract · 2026-12-12 · model soups · w1-optimizer-noise-averaging
- https://arxiv.org/abs/2610.22945 · primary abstract (preprint) · 2026-12-12 · EMA vs schedule-free in diffusion · w1-optimizer-noise-averaging
- https://arxiv.org/abs/1710.06451 , https://arxiv.org/abs/2205.10287 , https://arxiv.org/abs/1910.04209 , https://arxiv.org/abs/2003.02218 , https://arxiv.org/abs/2103.00065 , https://arxiv.org/abs/2207.14484 · primary abstracts · 2026-12-12 · SDE noise scale, Adam SDE, warmup, catapult, EoS, adaptive EoS · w1-optimizer-noise-averaging

## w2-caption-shortcuts-trigger

- https://arxiv.org/html/2603.27199v1 · primary preprint · 2026-12-12 · FAD: trigger entanglement, LoRA, regime and numbers · w2-caption-shortcuts-trigger
- https://arxiv.org/abs/2208.12242 · primary, CVPR 2023 · 2026-12-12 · DreamBooth abstract and metadata · w2-caption-shortcuts-trigger
- https://ar5iv.labs.arxiv.org/html/2208.12242 · primary (HTML copy) · 2026-12-12 · language drift, class noun, prior preservation, image counts · w2-caption-shortcuts-trigger
- https://arxiv.org/abs/2004.07780 · primary, Nature Machine Intelligence · 2026-12-12 · shortcut learning definition · w2-caption-shortcuts-trigger
- https://docs.bfl.ai/flux_2/flux2_klein_training_example · primary vendor doc · 2026-12-12 · no style descriptors, unique trigger · w2-caption-shortcuts-trigger
- https://raw.githubusercontent.com/kohya-ss/sd-scripts/main/docs/config_README-en.md · primary doc · 2026-12-12 · dropout options listed · w2-caption-shortcuts-trigger
- https://github.com/kohya-ss/sd-scripts/discussions/1497 · community · search summary only · opposing practitioner view · w2-caption-shortcuts-trigger
- https://civitai.com/articles/38061 · community · search summary only · "describe little of the look" (article identity unconfirmed) · w2-caption-shortcuts-trigger
- arXiv 2402.12004, 2403.07500, 2412.09169 · secondary/primary · search summary only · leads, not relied on · w2-caption-shortcuts-trigger
- https://arxiv.org/pdf/2410.03039 and 2212.04488 · surfaced in search only · not used for claims · w2-caption-shortcuts-trigger

## w3-lora-capacity-and-breaking

- https://arxiv.org/abs/2405.09673 (PDF at https://arxiv.org/pdf/2405.09673) · primary, TMLR 2024 · 2026-12-12 · LoRA learns less/forgets less; LR sensitivity, alpha=2r, rank of full-FT delta · w3-lora-capacity-and-breaking
- https://arxiv.org/abs/2410.21228 (PDF) · primary, arXiv preprint v3 · 2026-12-12 · intruder dimensions, LR/alpha effect on them · w3-lora-capacity-and-breaking
- https://arxiv.org/pdf/2312.03732 · primary, arXiv preprint · 2026-12-12 · rsLoRA theorem 3.2 (SGD), instability at high rank · w3-lora-capacity-and-breaking
- https://arxiv.org/abs/2312.03732 · primary abstract · 2026-12-12 · rsLoRA claim · w3-lora-capacity-and-breaking
- https://arxiv.org/abs/2402.12354 · primary abstract · 2026-12-12 · LoRA+ claim (abstract only) · w3-lora-capacity-and-breaking
- https://arxiv.org/html/2507.05964 and https://arxiv.org/abs/2507.05964 · primary, preprint · 2026-12-12 · T-LoRA timestep overfitting, training settings · w3-lora-capacity-and-breaking
- https://arxiv.org/abs/2609.10656 · primary abstract, preprint · 2026-12-12 · rank trade-off on CIFAR-10 DDPM (weak) · w3-lora-capacity-and-breaking
- https://arxiv.org/abs/2606.12883 · primary abstract, preprint · 2026-12-12 · alpha vs LR claim (weak) · w3-lora-capacity-and-breaking
- https://arxiv.org/abs/2208.12242 · primary abstract · 2026-12-12 · DreamBooth (not usable for drift) · w3-lora-capacity-and-breaking
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/networks/lora.py · primary code (fetch summary) · 2026-12-12 · scale, init, dropout · w3-lora-capacity-and-breaking
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/networks/lora_ideogram4.py and .../training/trainer_base.py · primary code (fetch summaries, trainer truncated) · 2026-12-12 · target modules, optimiser creation · w3-lora-capacity-and-breaking
- https://huggingface.co/blog/alvdansen/revisit-diffusers-default-params · community, search snippet only · 2026-12-12 · LR advice anecdote (not opened) · w3-lora-capacity-and-breaking

## w4-nonmonotonic-memorisation

- https://arxiv.org/abs/2505.16959 and https://arxiv.org/pdf/2505.16959 · primary · 2026-12-12 · full text read (pdftotext), scaling law, SD fine-tune setup · w4-nonmonotonic-memorisation
- https://arxiv.org/abs/2505.21777 · primary · 2026-12-12 · abstract, associative memory · w4-nonmonotonic-memorisation
- https://arxiv.org/abs/2605.06077 · primary · 2026-12-12 · abstract, position paper · w4-nonmonotonic-memorisation
- https://arxiv.org/abs/2310.02557 · primary · 2026-12-12 · abstract, generalisation geometry · w4-nonmonotonic-memorisation
- https://arxiv.org/abs/2310.02664 · primary · 2026-12-12 · abstract, dataset-size effect · w4-nonmonotonic-memorisation
- https://arxiv.org/abs/2212.03860 · primary · 2026-12-12 · abstract, replication · w4-nonmonotonic-memorisation
- https://arxiv.org/abs/2201.02177 · primary · 2026-12-12 · abstract, grokking · w4-nonmonotonic-memorisation
- https://arxiv.org/abs/2210.01117 · primary · 2026-12-12 · abstract, Omnigrok · w4-nonmonotonic-memorisation
- https://arxiv.org/abs/1912.02292 · primary · 2026-12-12 · abstract, double descent · w4-nonmonotonic-memorisation
- https://arxiv.org/abs/2405.19931 · primary · 2026-12-12 · abstract, few-shot corruption stage · w4-nonmonotonic-memorisation
- https://arxiv.org/abs/2506.20856 · primary · 2026-12-12 · abstract, LoRA memorisation in LLMs · w4-nonmonotonic-memorisation

## w5-timestep-cfg-prior

- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/ideogram4_train_network.py · primary · 2026-12-12 · default sampling, loss, weighting rejection · w5-timestep-cfg-prior
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/training/trainer_base.py · primary · 2026-12-12 · sampling options (first 100k chars) · w5-timestep-cfg-prior
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/training/timesteps.py · primary · 2026-12-12 · ideogram4 shift formula · w5-timestep-cfg-prior
- https://arxiv.org/html/2411.14793 · primary preprint · 2026-12-12 · Style-Friendly sampler · w5-timestep-cfg-prior
- https://arxiv.org/abs/2411.14793 · primary · 2026-12-12 · abstract · w5-timestep-cfg-prior
- https://arxiv.org/html/2502.18461v2 · primary preprint (CVPR 2025) · 2026-12-12 · K-LoRA timestep claim · w5-timestep-cfg-prior
- https://arxiv.org/abs/2403.03206 · primary · 2026-12-12 · SD3 abstract · w5-timestep-cfg-prior
- https://arxiv.org/abs/2204.00227 · primary · 2026-12-12 · P2 abstract · w5-timestep-cfg-prior
- https://arxiv.org/html/2507.05964v1 · secondary (search summary only) · 2026-12-12 · T-LoRA · w5-timestep-cfg-prior
- https://arxiv.org/pdf/2511.01355 · secondary (search summary only) · 2026-12-12 · blending paper, secondhand · w5-timestep-cfg-prior

## w6-practitioner-reports

- https://docs.bfl.ai/flux_2/flux2_klein_training_example · primary (vendor doc) · 2026-12-12 · style LoRA best at 1500 of 3000 steps, settings · w6-practitioner-reports
- https://www.runpod.io/blog/effects-of-rank-epochs-learning-rate-textual-loras · secondary · 2026-12-12 · LLM LoRA rank/epoch/LR table · w6-practitioner-reports
- https://huggingface.co/blog/alvdansen/revisit-diffusers-default-params · secondary · 2026-12-12 · SDXL LR, checkpoints per image, overfit signs · w6-practitioner-reports
- https://huggingface.co/blog/alvdansen/thoughts-on-lora-training-1 · secondary · 2026-12-12 · underfit/overfit diagnostic · w6-practitioner-reports
- https://github.com/kohya-ss/sd-scripts/discussions/1497 · community · 2026-12-12 · optimiser, trigger-only caption, batch remarks · w6-practitioner-reports
- https://github.com/kohya-ss/musubi-tuner/discussions/455 · community · 2026-12-12 · resume/plateau reports, Wan 2.2 · w6-practitioner-reports
- https://raw.githubusercontent.com/bghira/SimpleTuner/main/documentation/OPTIONS.md · primary (docs) · 2026-12-12 · EMA options and wording · w6-practitioner-reports
- https://www.runcomfy.com/trainer/ai-toolkit/ai-toolkit-preview-vs-inference-mismatch · secondary · 2026-12-12 · seed/RNG and mismatch causes · w6-practitioner-reports
- https://arxiv.org/abs/2002.06305 (PDF read, Table 3) · primary preprint (published ICML-era NLP paper; peer-review status not checked) · 2026-12-12 · seed variance numbers · w6-practitioner-reports
- Search-result summaries (not opened pages): https://civitai.com/articles/7547 and https://civitai.com/articles/38060 · community · 2026-12-12 · secondhand mentions only · w6-practitioner-reports
- Search result list for Layer.ai, Scenario and dev.to seed claims · community · 2026-12-12 · secondhand mentions only, not used as claims · w6-practitioner-reports

