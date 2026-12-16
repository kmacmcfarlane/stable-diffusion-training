# sdtrain

The shared training library of this repo: training cards, run naming, LR schedules, launch rendering and the
launch gate, with one backend per trainer and one module per model family. Every training launch is rendered
from a card with sdtrain; nothing is typed by hand.

```sh
python3 -m sdtrain render configs/projects/psyart/ideogram46/2026-12-16-ideogram46-first-run/r18.yaml
python3 -m sdtrain render <card> --only command|table|toml|job [--placeholders]
python3 -m sdtrain diff <card> .run-notes/plans/<plan>.md     # launch gate: exit 1 = do not launch, ask
python3 -m unittest discover -s sdtrain/tests && python3 -m unittest discover -s scripts/tests
```

Needs PyYAML. Card layout, layers and placeholders: [configs/README.md](../configs/README.md).

## Architecture

```
sdtrain/
  core/
    card.py         find a card's layers, merge them, fill <placeholders>, check supported keys
    naming.py       the run naming rule (r<NN>-…-cos4f-lr…-seed…-<res>[-<family tags>]-ds-<version>)
    schedules.py    schedule shape and the minima-on-save-grid rule
    lr_schedules.py the LR schedules themselves (self-contained: the host may copy it as lr_schedules.py)
    launch.py       systemd-run argv and quoting
    render.py       validate a card, card params table (formats.md order), dispatch to the backend
    diff.py         the launch gate against a frozen card in a plan or run note
  backends/
    musubi.py            musubi-tuner through the host launcher run.sh (Ideogram 4)
    ai_toolkit.py        ai-toolkit job YAML + systemd unit (Ideogram 4.6)
    ai_toolkit_entry.py  runs on the training host with ai-toolkit's python (see § ai-toolkit)
  families/
    base.py         what a family declares; COMMON_KEYS every family accepts
    ideogram4.py    backend musubi
    ideogram46.py   backend ai_toolkit; the training-adapter lever and its name tag
  cli.py            python3 -m sdtrain render|diff
scripts/render_run.py, scripts/lr_schedules.py   thin shims (old command line; `import lr_schedules`)
```

Rendering a card: `load_card` merges the layers → `validate` (required fields, types, schedule shape, the
backend's limits, **supported keys**, the family's rules, the naming rule) → the backend renders its launch argv
and artifacts. A key that no layer of the chain declares support for is refused, never dropped: family keys =
`COMMON_KEYS` + the backend's `KEYS` + the family's `keys`.

## Adding a model family

1. `sdtrain/families/<family>.py`: a `Family` subclass with `name`, `backend`, any family-only `keys`,
   `extra_rows` for card rows the fixed formats.md order lacks, and `validate` / `name_errors` /
   `row_values` hooks if needed. Register it in `families/__init__.py`.
2. `configs/families/<family>.yaml`: the family's public defaults and trainer constants (placeholders for
   host paths).
3. A project folder `configs/projects/<project>/<family>/` with an optional `base.yaml` and one folder per
   experiment series.
4. Tests in `sdtrain/tests/`: the cards validate, a snapshot of what the backend renders, refusals.

## Adding a backend

A module in `sdtrain/backends/` providing `NAME`, `KEYS` (card keys it adds), `REQUIRED` (dotted fields),
`validate(card) -> [errors]` (everything the trainer cannot express is an error), `working_directory(card)`,
`launch_argv(card)` (use `core.launch.systemd_run_argv`), `artifacts(card, mapping) -> {section: text}`,
`ARTIFACT_TITLES` and `row_values(card, values)`. Add its name to `backends/BACKENDS`. If the trainer needs
behaviour it lacks, add it from this repo (an entry script, as for ai-toolkit), never by editing the
trainer's files.

## musubi (Ideogram 4)

`backends/musubi.py` renders exactly what `scripts/render_run.py` rendered before the move (golden tests:
r14/r16 in `scripts/tests/test_render_run.py`). The launcher `run.sh` lives on the training host; its
hard-coded values are declared in `configs/projects/<project>/ideogram4/base.yaml` (`launcher.hardcoded`) and a
card that differs fails. The host copy of `lr_schedules.py` beside run.sh comes from
`sdtrain/core/lr_schedules.py` (self-contained; its new `step_offset` argument defaults to 0, so musubi
behaviour is unchanged).

## ai-toolkit (Ideogram 4.6)

`backends/ai_toolkit.py` renders one job YAML (`job: extension`, `config.process[0].type: sd_trainer`) and a
unit that runs it:

```
systemd-run --user --unit=i46-r<NN> --collect --working-directory=<ai_toolkit> --setenv=… --setenv=SEED=<seed> \
  <ai_toolkit>/venv/bin/python <sdtrain_repo>/sdtrain/backends/ai_toolkit_entry.py \
  --run-dir <i46_runs>/<run> [--refuse-if-active <unit>] <i46_runs>/<run>/job.yaml
```

The entry script does what `cd <ai_toolkit> && venv/bin/python run.py <job.yaml>` does (it runs ai-toolkit's
own `run.py` in the same process) after three additions, so ai-toolkit's files stay untouched. Write the job
file before launching, e.g. `python3 -m sdtrain render <card> --only job | ssh <host> 'mkdir -p <run dir> &&
cat > <run dir>/job.yaml'`, then diff the card and launch the rendered command. The training host needs this
repo at `<sdtrain_repo>` at a commit that has the entry script.

Verified against ai-toolkit's source at commit `5124595` (2026-12-11); paths are relative to the ai-toolkit
folder. Re-check these after an ai-toolkit update.

### (a) Schedule: warm-up 50 + cosine with hard restarts + 1% floor, minima on the save grid

- ai-toolkit cannot express it. `toolkit/scheduler.py:6-57` maps `cosine` to torch `CosineAnnealingLR`,
  `cosine_with_restarts` to torch `CosineAnnealingWarmRestarts` (a floor via `eta_min`, but no warm-up),
  `constant_with_warmup` to a flat schedule, and anything else to diffusers by name (diffusers'
  hard-restarts schedule has warm-up but no floor, and its name is caught by the torch branch first).
  `jobs/process/BaseSDTrainProcess.py:2228-2239` builds the scheduler from `train.lr_scheduler` and
  `lr_scheduler_params` (adding `total_iters`).
- **What we do:** the entry script wraps `toolkit.scheduler.get_lr_scheduler` before
  `BaseSDTrainProcess` imports it by name (line 52), and maps `sdtrain_cosine_restarts_warmup_min_lr` /
  `sdtrain_constant` to `lr_schedules.CosineRestartsWarmupMinLR` / `ConstantOffsetLR`; every other name goes
  to ai-toolkit unchanged, and stock `run.py` rejects ours (no silent fallback).
- **Save-grid alignment:** ai-toolkit steps the scheduler once per train step
  (`extensions_built_in/sd_trainer/SDTrainer.py:2407`, plus `scheduler.step(0)` before the loop at
  `BaseSDTrainProcess.py:2540`), and saves step N *after* training index N (`BaseSDTrainProcess.py:2561`,
  `2582`, `2734-2744`): N+1 updates, where musubi's step-N file has N. So the job runs `steps + 1` trainer steps
  with `step_offset: 1` (one leading LR-0 step): ai-toolkit's step-N file holds exactly musubi's first N
  updates, and the LR minima (450 / 850 / 1250 / 1650 for r18) are the saved files. Checked on the host with
  ai-toolkit's venv and its real `AcceleratedScheduler`: for r17, the step-40 file's last update runs at
  1.6e-6 (the floor region), as musubi's index 39.
- ai-toolkit's final save after the loop (`BaseSDTrainProcess.py:2847`, no step in the name) duplicates the
  last step file.

### (b) W&B keys

- ai-toolkit logs `learning_rate` and `loss/loss` (`BaseSDTrainProcess.py:2783-2804`) every `log_every` steps
  (default 100, `toolkit/config_modules.py:37`; the job sets 1), to the project and run name from
  `logging.project_name` / `run_name` (`toolkit/logging_aitk.py:40-68`). The logged learning rate is read
  after the scheduler step, so at step N it shows the LR of the next update.
- **No grad norm:** `SDTrainer.py:2384-2390` discards `accelerator.clip_grad_norm_`'s return value. The entry
  script wraps `accelerate.Accelerator.clip_grad_norm_` and logs musubi's `--log_grad_metrics` keys
  `grad/norm` (total L2 before clipping), `grad/mean_norm`, `grad/max` on the same step.
- Key names differ from musubi (`loss/current`, `loss/average`, `lr/unet`): dashboards comparing families map
  `loss/loss` ↔ `loss/current` and `learning_rate` ↔ `lr/*`.
- The W&B key comes from `~/.netrc` for `WANDB_BASE_URL`'s host, as run.sh does; it is never printed.

### (c) Timestep sampling, content_or_style, caption dropout

- `train.noise_scheduler: flowmatch` is required for these options to apply (`BaseSDTrainProcess.py:1184-1213`).
- `timesteps` → `train.timestep_type` (`toolkit/samplers/custom_flowmatch_sampler.py:111-230`): `linear` =
  uniform t over 1000 steps (ai-toolkit's UI default for `ideogram4.6`,
  `extensions_built_in/diffusion_models/ui.tsx:2674-2711`); `sigmoid` (TrainConfig default) concentrates on
  mid noise; also `shift`, `lognorm_blend`, `weighted`.
- `timestep_bias` → `train.content_or_style` (`BaseSDTrainProcess.py:1271-1316`): `balanced` draws a uniform
  index; `style` biases toward low noise (index `(1 - u³)·1000` into the descending timesteps), `content`
  toward high noise. Our Ideogram 4 finding that a style LoRA acts at high noise makes `style` a lever to test,
  not a default.
- Caption dropout → `datasets[].caption_dropout_rate`; ai-toolkit replaces the caption with `''`, and skips
  dropout when text embeddings are cached (`toolkit/dataloader_mixins.py:536-541`), so the card refuses that
  combination.
- Captions are digested before encoding (`extensions_built_in/diffusion_models/ideogram4/ideogram4.py:489`,
  `toolkit/ideogram_caption.py:303`): JSON captions are re-serialised in the official key order with uppercase
  hex palettes. A verifier-clean caption should pass through unchanged; check one on the smoke run.

### (d) LoRA keys and file names

- Transformer LoRAs are saved in PEFT form (`toolkit/lora_special.py:423-433`, `toolkit/network_mixins.py:619-636`):
  `lora_A.weight` / `lora_B.weight`, **no alpha keys**, and alpha is forced to the rank (so the card refuses
  alpha ≠ rank). `lora_keys_use_comfy_prefix` (`ideogram4.py:590`, `toolkit/models/base_model.py:1810-1817`)
  turns the `transformer.` prefix into `diffusion_model.`: keys look like
  `diffusion_model.layers.<i>.<module>.lora_A.weight`.
- Files: `<training_folder>/<run>/<run>_<step zero-padded to 9>.safetensors` (`BaseSDTrainProcess.py:529`,
  `552`), e.g. `r18-…-ds-v0.3_000000450.safetensors`, plus the final `<run>.safetensors`. ai-toolkit deletes
  saves beyond `max_step_saves_to_keep` (the family sets 1000). musubi names files `<run>-step<8 digits>`, so
  sampler templates and scripts that parse step numbers need the ai-toolkit form too.

### Other settings and differences from musubi

- Training adapter: `model.assistant_lora_path` (hub form `org/repo/file.safetensors` is downloaded),
  attached as a live LoRA on the DiT at 1.0 while training and off while sampling
  (`extensions_built_in/diffusion_models/ideogram4/ideogram46.py:151-237`). ai-toolkit's UI sets it by default.
- Seed: `training_seed` in the process (`jobs/process/BaseTrainProcess.py:33-39`) plus `SEED` in the unit env
  (`run.py:10-15`, `42-48`).
- AdamW 8-bit is built with `eps=1e-6` (`toolkit/optimizer.py:71`); musubi uses the bitsandbytes default
  1e-8. Weight decay is the same default (0.01). Not overridable from the job without a duplicate argument.
- Base precision `bf16` = `quantize: false`; `convrot8` loads the int8 files. With a local diffusers folder as
  `name_or_path`, the text encoder comes from a local Comfy file if one is found, else the Qwen3-VL repo in the
  HF cache (`src/checkpoints46.py:166-224`).
- Sampling is off (`disable_sampling`, `skip_first_sample`): review happens in ComfyUI.
