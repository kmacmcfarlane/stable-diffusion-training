# telemetry: sample and training metrics for style-LoRA checkpoints

Phase 2 of the sample-telemetry spike ([kb practice note](../../kb/notes/practices/sample-telemetry.md)):
compute the shortlisted metrics on renders that already exist, as **paired deltas against the base render**
(same prompt, seed, CFG, steps and size), plus per-save LoRA statistics, and correlate both with the
operator's verdicts. Metrics are telemetry, not gates: no thresholds are set here.

## Layout

| Module | Role |
|---|---|
| `keys.py` | render key from the sampler's sidecar JSON (authoritative) and file name (strength fallback); base pairing and seed-cell keys |
| `lowlevel.py` | HSV saturation mean/p95, clipping, RMS contrast, colourfulness, spectral slope |
| `embed.py` | DINOv2, SigLIP2, CSD (style head, full + 2x2 tiles), SSCD, DreamSim; one decode per image; cache by sha256 |
| `pairing.py` | base pairing, deltas, cosine to base, centroid / kNN / NN similarity, seed diversity ratio |
| `textmetrics.py` | CER, NED, substring CER for the title line; intended text from the prompt's JSON text elements |
| `aux_metrics.py` | insightface `buffalo_l` faces and PaddleOCR, run in a separate venv (onnxruntime and paddle collide with the torch env) |
| `images.py` | the per-render pass: scan, GPU stage, aux stage, assemble |
| `lora_stats.py` | per-save delta norm (total, per block), top-1/top-5 singular energy share, effective rank, cosine to the previous save, all from the rank-r factors on CPU |
| `analyze.py` | ordinal verdicts (`verdicts.json`), Spearman / AUC / strength monotonicity per CFG, plots, tables |
| `wandb_upload.py` | logs LoRA stats (`lora/*` vs `lora/step`) and per-checkpoint image means (`eval/*` vs `eval/step`) into the training run's W&B run |
| `balance.py` | clusters the training images (CSD + DINOv2, k-means and Ward) into private contact sheets |

## Setup on the training host

```bash
cd <telemetry_dir>
uv venv --python 3.12 venv && uv pip install --python venv/bin/python torch torchvision \
  --index-url https://download.pytorch.org/whl/cu128
uv pip install --python venv/bin/python transformers open_clip_torch dreamsim pandas pyarrow scikit-learn \
  scipy opencv-python-headless safetensors matplotlib wandb pillow
uv venv --python 3.12 venv-aux && uv pip install --python venv-aux/bin/python insightface onnxruntime-gpu \
  opencv-python-headless numpy pandas pyarrow pillow paddlepaddle paddleocr
# weights (never committed): <weights_dir>/csd-vit-l/ from HF tomg-group-umd/CSD-ViT-L,
# <weights_dir>/sscd_disc_mixup.torchscript.pt from the SSCD README; DreamSim and buffalo_l download on first use
cp paths.example.json paths.json   # fill in the placeholders
```

Notes: if `onnxruntime` (CPU) and `onnxruntime-gpu` both end up in `venv-aux`, uninstall both and reinstall
`onnxruntime-gpu`. Faces run on the CPU provider by default (the GPU provider needs cuDNN on the library
path). PaddleOCR runs with `enable_mkldnn=False` (paddle 3.3's oneDNN path fails on PP-OCRv6). The CSD
checkpoint is a training pickle; it is converted once to `csd_model.safetensors` beside it.

## Run

From `<telemetry_dir>/code` (a copy of this package's parent directory):

```bash
../venv/bin/python -m telemetry images   --config ../paths.json            # idempotent by sha256
../venv/bin/python -m telemetry training --config ../paths.json
../venv/bin/python -m telemetry analyze  --config ../paths.json
../venv/bin/python -m telemetry all      --config ../paths.json --runs <run> [<run> ...]
../venv/bin/python -m telemetry wandb    --config ../paths.json --runs <run>   # once per run
../venv/bin/python -m telemetry balance  --config ../paths.json
```

Long passes go in `systemd-run --user --unit=telemetry-<name> --collect --working-directory=<abs dir>`.
The GPU stage refuses to start with under 12 GiB free and peaks near 5 GiB (fp16, batch 16).

## Outputs (under `<data_root>`, never inside the sampler's folders)

- `images/<run>/<study>.parquet`: one row per render: key (run, study, checkpoint, step or `base`, strength,
  cfg, prompt, seed, steps, size), `png`, `sha256`, `base_ref`, every metric and its `_delta`,
  `metrics_version`, `tool_versions`, `errors`.
- `summary/<run>/<study>.csv`: per (step, strength, cfg): mean, std, n of every metric.
- `training/<run>.parquet`: per save step: LoRA stats.
- `cache/`: embeddings (`emb/<model>.npz`, keyed `sha256|view`), low-level stats, face/OCR rows, sha memo.
- `reports/`: `phase2-tables.md`, correlation CSVs, plots, `labelled_renders.parquet`.

## Metric definitions (short)

- `csd_centroid` cosine of the CSD style embedding to the normalised mean of the training set's; `csd_knn5`
  mean of the 5 nearest training images; `csd_tiles_*` the same on the mean of 2x2 tile embeddings;
  `csd_to_base` style cosine to the base render.
- `dinov2_to_base`, `siglip2_to_base` content cosine to the base render (square centre view);
  `dreamsim_to_base` DreamSim distance to the base render.
- `<model>_nn` max cosine to any training image (DINOv2/SigLIP2 over centre and letterbox views, SSCD on a
  320x320 squash); `_nn_excess` = render minus its base render.
- `dreamsim_div` mean pairwise DreamSim distance across the seeds of one (step, strength, cfg, prompt) cell;
  `dreamsim_div_ratio` = that / the base cell's. With two seeds per cell this is one pair: noisy.
- `face_cos_base` ArcFace cosine of the largest face to the base render's largest face (only where the base
  render has a face); `face_found` detection flag.
- `title_cer` / `title_ned` against all text elements of the title prompt in reading order;
  `title_cer_main` substring CER of the main title line; `ocr_empty` the read was empty. The intended text
  is read from the prompt file at run time and never stored in the repo.

## Verdicts

`verdicts.json` encodes the operator's E1 verdicts on r11-r15 as an ordinal label per (run, step,
strength): 0 undertrained, 1 best/keeper, 2 overbaked, 3 unusable, with a strict set (as stated) and an
extended set (monotone-in-strength rules). Add new verdicts there; `analyze` reads it.

## W&B

`wandb` resumes the run whose display name equals the training run name (`resume="must"`), falling back to a
sibling run `<run>-telemetry` in the same group. Re-running appends duplicate points: upload once per run.
