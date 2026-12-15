---
run: 2026-12-15-ideogram-4-6
date: 2026-12-15
retrieved: 2026-12-15
intensity: standard
shape: kb
---
# Sources: 2026-12-15-ideogram-4-6

One line per source across the run, in the form: URL · title · date · tier · lanes.

How to read the fields:
- **Date** is the source's own date where a lane gave one (commit, issue, PR, post). Otherwise it is "n.d.".
- **Retrieval date** is 2026-12-15 for every source.
- **Code clones** were shallow, so their commit is the clone HEAD.
- **"summary only"** marks a source that was not opened or was read only as a search summary. It carries no claim of
  its own.
- **Titles in brackets** are descriptive, written by us, not the page's own title.

## Official: Ideogram

- https://github.com/ideogram-oss/ideogram4.6 · [Ideogram 4.6 open-source repo, README] · HEAD 8d4685d, 2026-12-09 · primary · i1, i2
- https://raw.githubusercontent.com/ideogram-oss/ideogram4.6/main/README.md · [repo README, raw: model zoo, precision variants, licence sentences] · 2026-12-09 · primary · i1
- https://raw.githubusercontent.com/ideogram-oss/ideogram4.6/main/docs/model_architecture.md · [architecture: dims, encoder taps, reference projection] · 2026-12-09 · primary · i1, i2
- https://raw.githubusercontent.com/ideogram-oss/ideogram4.6/main/docs/pipeline.md · [pipeline: schedule, reference handling, CFG-free] · 2026-12-09 · primary · i1
- https://raw.githubusercontent.com/ideogram-oss/ideogram4.6/main/docs/inference.md · [inference: size constraints, presets] · 2026-12-09 · primary · i1
- https://raw.githubusercontent.com/ideogram-oss/ideogram4.6/main/docs/prompting.md · [prompting: JSON schema, verifier, magic prompt, instruction_caption] · 2026-12-09 · primary (fetch summary) · i1, i2
- https://raw.githubusercontent.com/ideogram-oss/ideogram4.6/main/docs/safety.md · [safety: Hive filters] · 2026-12-09 · primary · i1
- https://raw.githubusercontent.com/ideogram-oss/ideogram4.6/main/src/ideogram4/sampler_configs.py · [sampler preset V4_6_TURBO_12] · 2026-12-09 · primary code · i1
- https://raw.githubusercontent.com/ideogram-oss/ideogram4.6/main/src/ideogram4/scheduler.py · [logit-normal schedule and clamps] · 2026-12-09 · primary code (fetch summary) · i1
- https://raw.githubusercontent.com/ideogram-oss/ideogram4.6/main/examples/lora_training/README.md · [official LoRA recipe: train_lora.sh, infer_lora.py] · 2026-12-09 · primary · i1, i2
- https://huggingface.co/ideogram-ai/Ideogram-4.6-dev · [Ideogram 4.6 Dev model card (gated, rendered)] · 2026-12-09 · primary · i1, i2, i3
- https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy · [ComfyUI repackage: int8-convrot and bf16 files, licence, magic-prompt use] · 2026-12-09 · primary · i1
- https://ideogram.ai/models/4.6-dev/ · [Ideogram model page: editing, references, LoRA recipe] · n.d. · primary (vendor) · i3

## Official: ComfyUI

- https://docs.comfy.org/tutorials/image/ideogram/ideogram-4-6 · [ComfyUI Ideogram 4.6 tutorial: sampling profile, nodes, Snapback, files] · n.d. · official docs · i1, i2, i3
- https://github.com/comfyanonymous/ComfyUI/issues/18357 · [int8 edits ignore the reference image] · ~2026-12 · primary (bug report) · i3

## Trainers

- https://github.com/huggingface/diffusers · [diffusers: train_dreambooth_lora_ideogram4_6.py] · HEAD a83cd62, 2026-12-15 · primary code · i2
- https://github.com/huggingface/diffusers/blob/main/examples/dreambooth/README_ideogram4_6.md · [diffusers Ideogram 4.6 DreamBooth README] · 2026-12 · primary · i2
- https://github.com/huggingface/diffusers/pull/15560 · [PR: training-adapter support for Ideogram 4.6 (open, approved 2026-12-14)] · 2026-12-14 · primary · i2
- https://github.com/ostris/ai-toolkit · [ai-toolkit: ideogram4/ideogram46.py, ui.tsx] · HEAD 5124595, 2026-12-11 · primary code · i2
- https://github.com/bghira/SimpleTuner · [SimpleTuner: ideogram model.py, quickstart IDEOGRAM4.md, 4.6 example config] · HEAD b56feec, 2026-12-14 · primary code · i2
- https://github.com/modelscope/DiffSynth-Studio · [DiffSynth-Studio: examples/ideogram4_6, Ideogram-4.6 docs] · HEAD 1754c04, 2026-12-15 · primary code · i2
- https://github.com/Nerogar/OneTrainer · [OneTrainer tree (absence check: 4.0 files only)] · HEAD 68204e7, 2026-12-15 · primary code · i2
- https://github.com/kohya-ss/musubi-tuner · [musubi-tuner tree (absence check)] · HEAD f8a1b03, 2026-09-27 · primary code · i2
- https://github.com/kohya-ss/musubi-tuner/issues/1174 · [Feature Request: Ideogram 4.6 support] · 2026-12-09 · primary (tracker) · i2
- https://github.com/kohya-ss/musubi-tuner/pulls?q=ideogram · [musubi PR search, plus branch search] · 2026-12-15 · secondary (fetch summary) · i2

## Adapters and published LoRAs

- https://huggingface.co/ostris/ideogram_4_training_adapter · [ostris Ideogram 4.6 training adapter (212 MB, no card)] · ~2026-12-09 · primary · i2
- https://huggingface.co/ostris/krea2_turbo_training_adapter · [ostris Krea 2 Turbo training adapter card (sibling mechanism)] · n.d. · primary · i2
- https://huggingface.co/models?other=base_model:adapter:ideogram-ai/Ideogram-4.6-dev · [HF adapter listing for 4.6 (15 models)] · 2026-12-15 · secondary (fetch summary) · i2
- https://huggingface.co/linoyts/ideogram-4.6-yarn-art-lora · [yarn-art style LoRA for 4.6, full recipe] · ~2026-12-10 · primary (card) · i2
- https://huggingface.co/inlineresearch/lin-ideogram-4-6-lora · [character LoRA for 4.6, best at step 500] · ~2026-12 · primary (card) · i2
- https://huggingface.co/siraxe/3dhardware_ideogram_4.6 · [edit-style LoRA, no metadata] · ~2026-12 · primary (card) · i2
- https://huggingface.co/akhaliq/Ideogram-4.6-dev-TurboTime · [TurboTime few-step LoRA repackage] · ~2026-12 · primary (card) · i2
- https://huggingface.co/BitPoet/Ideogram4-Inpaint-LoRA/discussions · [Ideogram 4 inpaint LoRA (card unreadable)] · n.d. · community · i3
- https://replicate.com/replicate/ideogram-v4.6-community-lora/readme · [Replicate hosted 4.6 community-LoRA runner docs] · n.d. · secondary (hosted runner) · i2, i3

## Community, reviews, news

- https://note.com/sepiablue/n/n7190a98cb7b7 · [ai-toolkit character LoRA guide for 4.6 on a 12 GB card] · ~2026-12-13 · secondary (blog) · i2
- https://www.helpfultiger.com/ideogram-4-6-dev-review/ · [Ideogram 4.6 Dev review: edit preservation vs Qwen / Klein] · ~2026-12 · secondary (measured review) · i3
- https://lilting.ch/en/articles/ideogram-4-6-dev-m1-max-local/ · [4.6 Dev locally on Apple silicon: sequential edits and restyle] · ~2026-12 · secondary (measured review) · i3
- https://computingforgeeks.com/run-ideogram-4-6-dev-locally/ · [Run Ideogram 4.6 Dev locally: speed, VRAM, failures] · ~2026-12 · secondary (measured review) · i3
- https://www.buildfastwithai.com/blogs/ideogram-4-6-dev-review · [4.6 Dev review (no local tests)] · ~2026-12 · secondary · i3
- https://www.i-scoop.eu/ideogram-4-6-dev/ · [4.6 Dev overview; secondhand Reddit 54-edit test] · ~2026-12 · secondary · i3
- https://aipclab.com/en/news-ideogram-4-6-dev · [4.6 Dev news: benchmark caveat, Snapback] · ~2026-12 · news · i3
- https://comfyui-wiki.com/en/news/2026-12-09-ideogram-4-6-dev · [ComfyUI Wiki: Ideogram 4.6 Dev release] · 2026-12-09 · secondary (community wiki) · i1, i3
- https://comfyui-wiki.com/en/news/2026-12-11-ideogram-4-6-turbotime · [ComfyUI Wiki: TurboTime for 4.6] · 2026-12-11 · secondary (community wiki) · i3
- web search summaries (dealroom, ai-tldr and others) · [hosted vs open caveat] · n.d. · news (summary only) · i1

## Internal

- kb/notes/models/ideogram-4.md · [Ideogram 4 model note: baseline] · 2026-12-14 · internal (this KB) · i1, i2, i3
