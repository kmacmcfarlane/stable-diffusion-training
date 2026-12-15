---
lane: w5-training-toolkit
run: 2026-12-15-sample-telemetry
date: 2026-12-15
sources: 21
confidence: well-supported (musubi facts, licences, versions); uncertain (whether any training-side number tracks LoRA quality on diffusion)
---
# Training-side telemetry and the image-metrics toolkit

## TL;DR
- **musubi-tuner mainline has no validation loss.** The only attempt, PR #63, is still an open draft (author moved it to draft 2025-02-09; "still in progress?" asked 2025-11-10, no maintainer reply shown). I read `trainer_base.py` in full (both fetch windows): no `val_loss`, no validation loop; the only "eval" hits are optimizer eval-mode switches. [primary; established as of fetch 2026-12-15]
- **Gradient norm already ships**: `--log_grad_metrics` logs `grad/norm` (pre-clip total L2), `grad/mean_norm`, `grad/max` per optimisation step to the tracker (wandb included), at a small GPU-sync cost. Off by default. Turn on; no code. [primary docs + source; established]
- **Fixed-noise held-out loss is the best-motivated loss signal but its evidence is photo/concept-personalisation only.** NeurIPS 2023 paper (Textual Inversion/DreamBooth, SD, 48 concepts) shows the standard training loss fails to show convergence, and a loss on a fixed set of inputs does, as a stopping rule. No source I found shows it tracks style-LoRA quality, or any flow-matching model. Grade E4 for personalisation, "absence" for our case. [secondary/primary preprint; well-supported]
- **No diffusion-LoRA evidence exists for delta norm / SVD / effective rank as a quality or overbaking signal.** The nearest paper (intruder dimensions) is LLM-only (arXiv preprint, v3 Oct 2025; NeurIPS 2025 listing seen via search only). Log them as cheap diagnostics (a hypothesis-generator), not as a quality predictor. [well-supported absence]
- **Cheapest implementation: a post-save script on the .safetensors, not a trainer patch.** Exact `||scale·B@A||_F` and the singular values of `B@A` come from r×r matrices (r=32): milliseconds per layer. A trainer hook (`on_post_save`) exists if in-run W&B logging is wanted. [computed + source; well-supported]
- **Toolkit gotchas**: pyiqa 0.1.17 (2026-11-28) is now **PolyForm-Noncommercial-1.0.0** (code) and needs transformers>=5; insightface code is MIT but its pretrained packs (buffalo_l) are non-commercial research only; `lpips`, `clean-fid`, `vendi-score` are old (2021/2022) but stable. Our LoRAs sit on a non-commercial base anyway, so NC is workable, but the repo is public: do not vendor weights. [primary; established]
- **A 200-image pass is minutes, not tens of minutes**, on one 96 GB GPU if decode (1456² PNG) and the per-metric resize are shared; only Q-Align-class VLMs (15 GB) and MANIQA (~0.4 s/img on 3090 in pyiqa's benchmark) are slow. [pyiqa benchmark primary; others estimated]

## Findings

### A. Training-side telemetry

**A1. Does musubi-tuner have validation loss?** No (mainline).
- `docs/dataset_config.md`: no mention of validation/val/is_val (WebFetch of raw file, 2026-12-15, primary). `docs/advanced_config.md`: covers `--log_grad_metrics`, timestep options (`--min_timestep`, `--max_timestep`, `--preserve_distribution_shape`, `--num_timestep_buckets`) as training sampling only (primary).
- `src/musubi_tuner/training/trainer_base.py` (~105k chars, read via two fetch windows): no validation pass. Per step, `generate_step_logs(...)` output is merged with `loss_metrics`, `grad_metrics`, and `extra_step_logs(...)`, then `accelerator.log(logs, step=global_step)`; epoch loss logged as `loss/epoch`. Hooks present: `on_epoch_end`, `extra_step_logs`, `on_post_save(args, accelerator, network, transformer, ckpt_name, save_dtype, metadata, force_sync_upload)` called inside `save_model` after `save_weights`. (One fetch said `on_post_save` absent in the last 5k chars; the first window found it, consistent: it is earlier in the file.) Primary, fetch is LLM-summarised: moderate confidence on exact signatures. https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/training/trainer_base.py
- PR #63 "validate() on val_dataset_group each epoch, MSE, logs `val_loss`": open draft; a commit "Set fixed timestep to stabilize validation loss"; kohya suggested an `is_val` dataset attribute. https://github.com/kohya-ss/musubi-tuner/pull/63 (primary, 2026-12-15).
- Repo front page (July 2026 update) confirms `--log_grad_metrics` as the latest logging addition; no validation mention. https://github.com/kohya-ss/musubi-tuner
- Sibling note (w1 owns trainer-validation practice): sd-scripts merged validation loss (PR #914, merged into dev 2026-01-19 after ~2 years; config `validation_split`, `validation_seed`; wandb metrics `loss/validation_current`, `loss/validation_average`) https://github.com/kohya-ss/sd-scripts/pull/914 . SimpleTuner has `dataset_type: eval`, `--eval_steps_interval`, `--eval_epoch_interval`, `--num_eval_images`, wandb-only full charts, flagged experimental, "implements ideas from Demystifying SD fine-tuning" (docs page does not state fixed timesteps/seed) https://raw.githubusercontent.com/bghira/SimpleTuner/main/documentation/evaluation/EVAL_LOSS.md . ai-toolkit and diffusers examples: not read (w1).

**A2. Does a fixed-noise validation loss track quality or overfit?**
| Source | Tier | Says | Limit |
|---|---|---|---|
| DVAR, "Is This Loss Informative?" arXiv 2302.04841, NeurIPS 2023 | primary (peer-reviewed), abstract read | Standard convergence metrics fail to indicate that concepts are learned early; evaluating the training objective on a fixed set of inputs each iteration works as an early-stopping rule; SD, 48 concepts, 3 methods, up to 8x faster adaptation, no significant quality drop | Photo/concept personalisation on SD 1.x; no correlation coefficient on the abstract page; number of fixed inputs not read |
| HF forum thread "Training from scratch" (EveryDream2 experiment) and Damian Stewart's Medium post | community (Medium 403 on direct fetch; seen via search snippets only) | Noise variance between validation passes swamps the small loss trend; re-seeding the same noise gives a readable curve; one commenter says reliably shows the minimum, another calls the loss uninformative | Anecdote; disputed in-thread |
| arXiv 2609.26392 "Double Descent and Malign Overfitting in Diffusion Models" (v2 2026-09-29, preprint) | primary preprint, abstract read | U-Net on CelebA + random-features theory: test loss starts rising before the interpolation peak (overfitting regime = memorisation); early stopping advised | Unconditional full models on faces; says nothing on FID in the abstract |
| arXiv 2601.13416 (plankton diffusion case study) | secondary, search snippet only (secondhand) | Validation loss bottomed then rose while FID kept improving: loss and FID pick different stop points | Not opened |
| T-LoRA arXiv 2507.05964 | secondary, search snippet only | Noisiest timesteps drive overfitting (poses/backgrounds) in SDXL LoRA | Not a loss-vs-quality test |
- Reading: a fixed-noise loss is more informative than raw train loss (our brief says train loss does not track quality), and it detects memorisation (val-loss up) earlier than FID does. It does NOT measure "style strength", "overbaked look" or title-text survival; a held-out loss on art-style images falls as the LoRA learns the style, so the minimum marks "dataset fit", not "operator's best checkpoint". Grade E4 (personalisation) / E2 only after our r11-r15 verdicts are correlated.
- The "timestep-stratified" variant (separate bucket means at e.g. 5 fixed sigmas, same noise per image) is what SimpleTuner's docs/PR #63's "fixed timestep" point toward; I found no paper validating the stratified form against human judgement. Absence, not evidence of absence.
- Flow-matching specifics (computed from musubi source note: `target = noise - latents` in `call_dit`): a fixed-noise loss needs fixed (latent, noise, sigma) triples; with a timestep shift the sigma grid should be chosen in the post-shift space the trainer samples from. Mixing LoRA-on minus LoRA-off (as `peak-then-fade.md` proposes) removes the irreducible-noise floor and is the better-motivated readout. Design, not evidence.

**A3. LoRA delta norm, SVD spectrum, effective rank**
- Intruder dimensions: Shuttleworth, Andreas, Torralba, Sharma, arXiv 2410.21228 (v1 Oct 2024, v3 22 Oct 2025; NeurIPS 2025 poster per search listing, not opened at nips.cc). Finding: LoRA matrices carry new high-ranking singular vectors absent in full FT; LoRA forgets less overall but forgetting is localised to the intruder dimensions; scaling them down recovers pre-training loss with little downstream loss; LLaMA2-7B/RoBERTa, intruders vanish at high rank (about r>=256 per search snippet, secondhand). Abstract page did not state the measurement threshold. https://arxiv.org/abs/2410.21228 (primary, LLM-only). **No image-model replication found.** Our LoRA is rank 32, below the range where they appear, so the intruder-dimension story is the relevant one, but only as a prior.
- Weight-norm tracking in diffusion LoRA as an overtraining detector: **absence** (searched; nothing found). `peak-then-fade.md` mechanism 4 already proposes norm, top singular values and consecutive-delta cosine as a test of "fade is magnitude or direction", with a multiplier sweep: this is a diagnostic design in the KB, not a validated signal.
- Implementation (computed, not from a source): with delta = s·B@A, A in R^{r×in}, B in R^{out×r}: `||delta||_F^2 = s^2 · trace((BᵀB)(A Aᵀ))` (two r×r Grams, no full matrix); singular values of `B@A` via thin QR of B and Aᵀ (`B=Q1R1`, `Aᵀ=Q2R2`, SVD of `R1 R2ᵀ`, r×r). Effective rank = exp(entropy of normalised singular values). Cost: ~96 modules × a few r×r ops, well under a second per checkpoint on CPU, order of 10 s on loading a rank-32 file. Per-layer values aggregate to: total delta Frobenius norm, per-block (early/mid/late, attn vs MLP) norms, top-1/top-5 singular share, effective rank, cosine of this save's delta vs previous save's (flattened, via Gram of the factors: `<ΔW1,ΔW2> = s1 s2 trace((B1ᵀB2)(A2 A1ᵀ))`). LoRA key names/alpha handling not verified here; `lora_ema.py` averages up/down factors separately (read), so the file stores factors, not merged deltas.

**A4. Gradient norm**
- Shipped: `--log_grad_metrics` (above). Evidence that it tracks quality: none found. Use: spotting spikes/instabilities and picking `--max_grad_norm` (musubi's default clipping is 1.0 per the KB). At batch 1 it will be as noisy as the loss; log it, smooth in W&B. [primary docs; absence for quality]

**A5. Ranked training-side candidates** (grade = evidence it tracks LoRA quality; cost to add)
| Rank | Candidate | Hook point | Cost | Evidence | Grade |
|---|---|---|---|---|---|
| 1 | Post-save LoRA stats script (delta Frobenius norm total/per-block, top singular values, eff. rank, cosine to previous delta; log to W&B as per-save points, step = save step) | External watcher on the output dir, or `on_post_save` | seconds per save, no VRAM, no trainer fork | none for diffusion; supports the existing mechanism-4 test | G/design |
| 2 | `--log_grad_metrics` | flag | small sync per step | none for quality | G |
| 3 | Fixed-noise held-out loss, LoRA-on minus LoRA-off, ~16-32 held-out images x 3-5 sigmas, same noise per image, per save | needs a patch: `on_post_save`/`on_epoch_end` hook calling `call_dit` on cached latents+text cache, or an external script that loads each save into the DiT | one forward per (image, sigma): ~100 forwards x 2 (on/off) per save; seconds on a 96 GB GPU but contends with training memory unless done as a separate process; text cache ~100 MB/image (KB) | DVAR (SD, personalisation) + doubled-descent theory; none for style quality | E4 |
| 4 | Train loss smoothed by sigma bucket (already logged raw) | `extra_step_logs` | none | none | G |
- Because the loss needs held-out images from the same dataset, and our dataset is 225 images, holding out 15-20 reduces training data (Stewart suggests ~15%, community, unverified). An alternative with no data cost: use the training images themselves at fixed noise (measures fit, not generalisation); weaker but free. Operator decision.

### B. Toolkit table (versions from PyPI JSON / repo pages fetched 2026-12-15)
GPU time per 1456² image: "reported" = from a source, "est" = my estimate with no measurement. Almost all of these models resize to 224-518 px; the GPU forward is milliseconds, PNG decode (about 2.1 MP) and resize on CPU dominate (est. 30-80 ms per image per worker). No benchmark on our hardware was run.

| Library (role) | Version, release date | Code licence | Weights licence | Install footprint | Per-image GPU | Provides |
|---|---|---|---|---|---|---|
| open_clip_torch (CLIP/SigLIP image-text, image-image) | 4.3.0 (release date not captured; requires torch>=2.6, timm>=1.0.30) | MIT | per-model (LAION/OpenAI/Google; not verified per model) | small wheel + torch; weights 0.4-4 GB | est. <10 ms at 224-384 px | CLIPScore-style, image-image cosine |
| transformers (SigLIP2, DINOv2, Qwen-VL OCR) | 5.27.1 (latest on PyPI; upload date not shown), Python >=3.11 | Apache-2.0 | DINOv2 and SigLIP2 licences not verified in this lane (believed Apache-2.0; unverified) | large (hundreds of MB w/ deps) | est. 5-20 ms (DINOv2-L at 224-518 px, fp16); our `skew_metric.py` runs it at batch 32, "well under 10 GB" per its docstring (read) | embeddings, NN copy score |
| CSD (learn2phoenix/CSD) | repo, no release | MIT (repo page) | not stated; weights on HF `tomg-group-umd/CSD-ViT-L`; repo carries a disclaimer about an issue with uploaded weights causing paper-number discrepancies | ViT-L ~1.2 GB (est.) | est. like ViT-L at 224 px, ~10 ms | style embedding |
| insightface (ArcFace, buffalo_l) | 2.1, 2026-10-03 (sdist 1.1 MB); needs onnxruntime(-gpu), opencv | MIT | **non-commercial research only** (stated for all pretrained models, "downloaded automatically or manually"; buffalo_l not singled out, but covered) | pack ~300 MB (est.) | est. 20-50 ms detection+embed per image at 640 det size (no figure) | face identity cosine to base |
| paddleocr | 3.8.0 (requires paddlex[ocr-core] 3.8.x), Python >=3.9; upload date not shown | Apache-2.0 | PP-OCR models: licence not checked | Paddle stack is heavy (GB-scale, est.) and may collide with torch CUDA libs | not reported; est. 100-300 ms/img on the 2000x768 title images | OCR text for CER |
| pyiqa (NR/FR IQA) | 0.1.17, 2026-11-28, wheel 8.9 MB; needs transformers>=5.0, timm, bitsandbytes, datasets, tensorboard etc. | **PolyForm-Noncommercial-1.0.0** (PyPI `license_expression`; README also names NTU S-Lab licence) | per-model (HF `IQA-PyTorch-Weights`; not stated on page) | small wheel, many deps; caches to `~/.cache/torch/hub/pyiqa/` | **reported** (repo `tests/Efficiency_benchmark.csv`, RTX 3090; units and input size NOT stated, columns suggest seconds): musiq 0.035, clipiqa 0.040, topiq_nr 0.051, niqe 0.035, arniqa 0.042, lpips 0.034, dists 0.090, maniqa 0.41, qalign 0.12; peak GPU GB: musiq 0.40, clipiqa 0.63, topiq_nr 0.74, maniqa 2.7, qalign 15.4 | NR IQA, LPIPS, DISTS, FID |
| lpips | 0.1.4, 2021-08-25 | BSD (classifier; licence field empty) | BSD (bundled linear heads; AlexNet/VGG backbone from torchvision) | tiny | reported via pyiqa 0.034 s (3090, see above) | LPIPS for seed diversity |
| dreamsim | 0.2.1, 2024-10-15 (sdist only) | MIT (repo page/classifier) | not stated; auto-download at first use; default = ensemble of 3 ViT-B/16 (CLIP, DINO, OpenCLIP) at 224x224; single-branch variants "~3x speedup" | small + peft + open-clip + timm | not reported; est. ~15-30 ms | perceptual distance (diversity) |
| vendi-score | 0.0.3, 2022-08-30; no declared deps | MIT | n/a | tiny | CPU eigendecomposition of a K x K similarity matrix; K=~10-50 per cell: negligible (est.) | Vendi diversity from any embedding |
| torchmetrics | 1.9.0, Python >=3.10, core deps numpy, packaging, torch>=2.0.0, lightning-utilities | Apache-2.0 | FID/KID Inception weights via torch-fidelity extra (not checked) | small core, extras pull torch-fidelity/transformers | not reported | FID, KID, CLIPScore wrappers |
| clean-fid | 0.1.35, 2022-12-18 | MIT (README), BSD classifier | Inception weights downloaded | tiny | not reported | resize-safe FID/KID |
- pyiqa licence change is the notable surprise (PolyForm-Noncommercial on 0.1.17); older pyiqa pins would carry the older terms (not checked). The repo is public and Ideogram 4 weights are already non-commercial, so use is not blocked but needs a line in the KB; avoid redistributing weights.
- Dependency collision risk: pyiqa 0.1.17 needs transformers>=5, open_clip_torch 4.3.0 needs torch>=2.6/timm>=1.0.30, paddleocr drags paddlex. **Put OCR and insightface (onnxruntime) in a separate virtualenv/process**; keep torch metrics in one env. (Judgement; not tested.)
- `transformers` 5.x vs `skew_metric.py`: the script uses `AutoModel.from_pretrained(model, dtype=...)` (read), the `dtype=` keyword of transformers 5; fits.

### C. Metrics-pass design sketch (pseudocode only)
Inputs
- Study root: PNG + sidecar JSON per render (checkpoint, prompt, seed, strength, CFG, job id). Base pairing key = (prompt, seed, cfg) with strength 0 or the base run's folder (the `skew_metric.py` convention: a sample is base when it comes from a `--base` dir or strength parses as 0; checkpoint-sampler path regex with named groups). Sidecar JSON is the authoritative source of the key; the path regex is the fallback.
- Training set image dir (for copy and style references), read-only; frozen set of reference embeddings cached.

```
for study in new_studies:
  items = scan(study)                # sidecar JSON -> key; skip if metrics file exists and sha256(png)+metrics_version unchanged
  base = index(items where strength==0 or base_run)
  stage 1 (CPU workers, 8-16): decode PNG once -> uint8 array; keep one 1456^2 copy in RAM; produce
        low-level stats (Laplacian var, HF energy, colourfulness, contrast) on the full-res array
  stage 2 (GPU, one model at a time, fp16, batch 32-64): resize per model; embed
        DINOv2, SigLIP2, CSD (style), DreamSim; NR-IQA (musiq/clipiqa/topiq) if w3 recommends them
        write embeddings to cache keyed (path,size,mtime,model,version)  # as skew_metric.py does
  stage 3 (separate process/env): insightface face embeds; PaddleOCR on title prompts only
  stage 4 (CPU): pairwise: cos(sample, base same key); NN to training set + excess over base;
        seed diversity per (checkpoint,prompt,strength,cfg) group: Vendi on embeddings, mean LPIPS/DreamSim
  write <render>.metrics.json beside the PNG:  {metrics_version, tool_versions{...}, key{...},
        metrics{name: value}, base_ref: path, errors[]}   # additive, never rewrite the sidecar
  summarise: checkpoint x strength x cfg x prompt-group -> CSV/Parquet + W&B table (one row per checkpoint)
  join to training-side stats by (run, step): delta norm, eff rank, grad norm, val loss
```
- Sidecar patterns: per-image `<name>.metrics.json` (separate file, so the sampler's own JSON is untouched; same stem; `metrics_version` plus `tool_versions` for cache invalidation), plus one `study_metrics.parquet`. Idempotence by content hash; failures recorded in `errors[]`, never abort the batch.
- Throughput estimate (est., not measured): 200 images at 4-8 ms/img/model on GPU plus 30-80 ms decode on 8 workers, so GPU-bound work finishes in a few tens of seconds; model loading (several GB of weights) and OCR/face dominate, 2-4 min total. Q-Align or VLM-as-OCR would raise this to ~1 min for 200 at the reported 0.12 s/img but adds 15 GB VRAM: acceptable on 96 GB but contends with ComfyUI.

## Implications (ranked)
1. **Log `--log_grad_metrics` now and run a post-save LoRA stats script (delta norm per block, singular spectrum, eff. rank, cosine to previous save) as an external watcher.** Zero trainer patching, negligible cost; frame as hypothesis telemetry for `peak-then-fade` mechanism 4. Wrong if: stats are flat across good and bad saves (then drop at Phase 2).
2. **Treat a fixed-noise held-out loss as Phase-2 experimental, implemented outside the trainer** (separate process reading each save) rather than waiting on PR #63. Use LoRA-on minus LoRA-off at fixed noise and 3-5 fixed sigmas. Wrong if: its curve is monotone on r11-r15 and does not separate the operator's "best" from "overbaked".
3. **Do not spend effort on weight-norm or val-loss as a quality gate before correlating with the operator's r11-r15 verdicts.** The published evidence is personalisation / LLM, not style LoRAs on flow models.
4. **Toolkit: reuse `skew_metric.py`'s embed-and-cache pattern** (transformers, fp16, batch 32, cached by path/size/mtime) as the common backbone; add DINOv2/SigLIP2/CSD embeddings once and derive copy, style and diversity from the same cache; isolate insightface and PaddleOCR in a second env; record tool versions in each metrics JSON.
5. **Licensing line for the KB**: pyiqa 0.1.17 PolyForm-NC, insightface weights NC-research; CSD weights licence unstated; do not publish weights or derived caches; the metrics are for internal analysis.

## Could not verify
- Whether musubi-tuner has any unmerged or fork validation-loss implementation beyond PR #63 (searched; only #63 found). Whether #63's fixed timestep is per-image or global: not read.
- DVAR details (number of fixed samples, correlation figures): only the abstract page was read, not the PDF.
- Damian Stewart's Medium article (403) and the HF forum thread: seen only as search-result summaries.
- Release dates for open_clip_torch 4.3.0, transformers 5.27.1, paddleocr 3.8.0, torchmetrics 1.9.0 (PyPI JSON truncated).
- Licences of DINOv2 / SigLIP2 / CLIP weights, CSD weights, DreamSim weights, PaddleOCR models, pyiqa model weights; the buffalo_l pack size.
- Any measured GPU time on our hardware, for any metric; all non-pyiqa timings are estimates. The pyiqa benchmark CSV states neither units nor input size.
- ai-toolkit and diffusers validation implementations (left to w1). No Ideogram-specific evidence of any training-side metric.
- LoRA key naming in musubi files (lora_down/up, alpha) not opened.

## Open questions
- Run a 1-hour calibration: compute delta stats on the existing r11-r15 saves and see whether they differ between operator "best" and "overbaked" checkpoints (cheapest test; source: our run saves on the training host).
- Time the real stack on the training host (DINOv2-L, SigLIP2, CSD, DreamSim, insightface, PaddleOCR) on 200 renders, including cold model loads.
- Check whether pinning an older pyiqa avoids the NC licence and the transformers>=5 requirement.
- Does SigLIP2 or DINOv2 at native 1456 px (patch-14, ~10k tokens) beat 224/518 px resize for style, or is it cost-prohibitive? (w2/w4 validity.)

## Sources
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
