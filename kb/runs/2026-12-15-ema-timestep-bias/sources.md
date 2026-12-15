---
question: Would EMA of LoRA weights and biasing training timesteps toward style-forming noise levels improve an Ideogram 4 style LoRA trained with musubi-tuner, and how is each done there?
run: 2026-12-15-ema-timestep-bias
date: 2026-12-15
retrieved: 2026-12-15
intensity: standard
shape: kb
confidence: well-supported
supersedes: []
volatile: true
audience: agents
---
# Sources — 2026-12-15-ema-timestep-bias

One line per source: URL or path · tier · retrieved · what it was used for · lane.
Code was read on each project's `main`/`master` branch on the date given. Sources marked "snippet" or
"search summary" were not opened and carry no claim on their own.

## e1-ema

- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/lora_post_hoc_ema.py · primary code · 2026-12-15 · post-hoc EMA script: args, per-file beta, sigma_rel, mtime sort, traps · e1
- kohya-ss/musubi-tuner `main` snapshot (run 2026-12-12-style-lora-peak-then-fade corpus): docs/tools.md, training/trainer_base.py, flux_2_train_network_self_flow.py, docs/hunyuan_video.md · primary code/docs · 2026-12-12, re-read 2026-12-15 · EMA hook stubs, Self-Flow stub, docs' beta/sigma_rel advice, fp32-save note · e1
- https://github.com/kohya-ss/musubi-tuner/releases · secondary (search result only) · 2026-12-15 · no EMA in listed release notes · e1
- https://raw.githubusercontent.com/kohya-ss/sd-scripts/main/docs/lora_post_hoc_ema.md · primary doc · 2026-12-15 · ported script, first-file weight beta^(n-1), A/B averaged separately · e1
- https://raw.githubusercontent.com/kohya-ss/sd-scripts/main/README.md · primary doc · 2026-12-15 · port of the script (PR #2510) · e1
- https://raw.githubusercontent.com/kohya-ss/sd-scripts/main/train_network.py · primary code · 2026-12-15 · no in-training EMA · e1
- https://raw.githubusercontent.com/ostris/ai-toolkit/main/toolkit/ema.py · primary code · 2026-12-15 · EMA class, class default 0.995 · e1
- https://raw.githubusercontent.com/ostris/ai-toolkit/main/toolkit/config_modules.py · primary code · 2026-12-15 · EMAConfig (use_ema False, ema_decay 0.999); content_or_style and timestep_type defaults · e1, e2
- https://raw.githubusercontent.com/ostris/ai-toolkit/main/jobs/process/BaseSDTrainProcess.py · primary code · 2026-12-15 · EMA set-up and save-as-EMA; content_or_style cubic branches (first 100k of 143k chars) · e1, e2
- https://raw.githubusercontent.com/ostris/ai-toolkit/main/extensions_built_in/sd_trainer/SDTrainer.py · primary code · 2026-12-15 · EMA update once per optimizer step · e1
- https://raw.githubusercontent.com/ostris/ai-toolkit/main/config/examples/train_lora_flux_24gb.yaml · primary config · 2026-12-15 · example ema_decay 0.99 and its comment ("Recommended to leave on") · e1
- https://raw.githubusercontent.com/bghira/SimpleTuner/main/documentation/OPTIONS.md · primary doc · 2026-12-15 · EMA flags, warm-up, decay examples · e1
- https://raw.githubusercontent.com/bghira/SimpleTuner/main/simpletuner/helpers/training/trainer.py · primary code · 2026-12-15 · init_ema_model over trainable params, LoRA EMA, final save copy · e1
- https://raw.githubusercontent.com/bghira/SimpleTuner/main/simpletuner/helpers/training/ema.py · primary code · 2026-12-15 · warm-up, power, decay · e1
- https://raw.githubusercontent.com/Nerogar/OneTrainer/master/modules/util/config/TrainConfig.py · primary code · 2026-12-15 · EMA defaults (0.999, every 5 steps) · e1
- https://raw.githubusercontent.com/Nerogar/OneTrainer/master/modules/module/EMAModule.py · primary code · 2026-12-15 · decay ramp, update interval · e1
- https://raw.githubusercontent.com/Nerogar/OneTrainer/master/modules/trainer/GenericTrainer.py · primary code · 2026-12-15 · EMA swapped in for saves and samples · e1
- https://arxiv.org/abs/2312.02696 and https://ar5iv.labs.arxiv.org/html/2312.02696 · primary paper (EDM2, CVPR 2024) · 2026-12-15 · post-hoc EMA, sigma_rel, optimal length vs guidance and LR · e1
- https://arxiv.org/html/2610.22945v1 · secondary (preprint, first 100k chars) · 2026-12-15 · EMA vs cosine decay in diffusion pre-training, checkpoint variability · e1
- https://arxiv.org/html/2610.12572 · secondary (preprint, first 100k chars) · 2026-12-15 · LoRA RL post-training, EMA against collapse · e1
- https://arxiv.org/abs/1803.05407 · primary paper (abstract) · 2026-12-15 · SWA · e1
- https://arxiv.org/abs/1704.00109 · primary paper (abstract) · 2026-12-15 · Snapshot Ensembles · e1
- https://arxiv.org/abs/2404.02241 · primary paper (search snippet only) · 2026-12-15 · LCSC, checkpoint combination vs EMA (no claim carried) · e1
- https://arxiv.org/abs/2508.17586 · primary paper (search snippet only) · 2026-12-15 · small-BERT LoRA EMA hurt (LLM, G) · e1
- https://www.answeroverflow.com/m/1405192382076555304 · community (snippet only; fetch 429) · 2026-12-15 · a plan to merge Qwen-Image LoRA checkpoints, no result · e1

## e2-timestep

- https://raw.githubusercontent.com/ostris/ai-toolkit/main/toolkit/samplers/custom_flowmatch_sampler.py · primary code · 2026-12-15 · timestep_type options, descending index (index 0 = pure noise), weight tables · e2
- https://raw.githubusercontent.com/ostris/ai-toolkit/main/toolkit/models/base_model.py · primary code · 2026-12-15 · checked, nothing relevant · e2
- https://raw.githubusercontent.com/bghira/SimpleTuner/main/simpletuner/helpers/training/custom_schedule.py · primary code · 2026-12-15 · flow shift, timestep_bias_* weights · e2
- https://raw.githubusercontent.com/bghira/SimpleTuner/main/simpletuner/helpers/models/common.py · primary code (partial) · 2026-12-15 · sigmoid/uniform/beta schedules · e2
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/training/trainer_base.py · primary code · 2026-12-15 · sampling branches, logsnr, min/max timestep, preserve shape · e2
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/training/timesteps.py · primary code · 2026-12-15 · ideogram4_shift formula (std 1.5, resolution mean) · e2
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/training/parser_common.py · primary code · 2026-12-15 · flag choices and defaults (logit_mean 0, logit_std 1) · e2
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/ideogram4_train_network.py · primary code · 2026-12-15 · default ideogram4_shift, model_t mapping, weighting guard · e2
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/docs/ideogram4.md · primary doc · 2026-12-15 · plain MSE, timestep docs · e2
- https://arxiv.org/html/2411.14793v3 · primary paper (Style-Friendly SNR Sampler, WACV 2026) · 2026-12-15 · style at high noise, log-SNR N(-6, 3²), DINO/CLIP and human-study numbers · e2
- https://arxiv.org/html/2507.05964 · primary paper (T-LoRA) · 2026-12-15 · per-range training: high noise memorises poses/backgrounds · e2
- https://arxiv.org/pdf/2505.08695 · primary paper (SPAST, pdftotext) · 2026-12-15 · three-stage view citing others (secondhand) · e2
- https://arxiv.org/abs/2602.18936 · primary paper (CRAFT-LoRA; search summary only) · 2026-12-15 · content/style LoRA step gating (no claim carried alone) · e2
- https://estylon.substack.com/p/training-an-ideogram-4-style-lora · community · 2026-12-15 · how-to's EMA 0.99, timestep linear, content_or_style advice · e2

## Local (this repo)

- kb/notes/practices/peak-then-fade.md · primary (KB) · 2026-12-15 · prior mechanism 3 and averaging rules · e1, e2
- kb/notes/models/ideogram-4.md · primary (KB) · 2026-12-15 · musubi flags, post-hoc EMA traps, 1024 px figures, 341 MB LoRA size, 4.0% merge gap · e1, e2, synthesis
- kb/runs/2026-12-12-style-lora-peak-then-fade/findings/w1-optimizer-noise-averaging.md · primary (KB) · 2026-12-15 · earlier averaging findings (LAWA, model soups) · e1
- Our r14 post-hoc EMA check (0.99/step, 50-step saves, step 1650, 0.21% relative L2) · E2, operator's training notes in the sidecar · 2026-12-15 · "LR minimum already averages" · synthesis
