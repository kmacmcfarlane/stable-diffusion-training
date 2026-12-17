# stable-diffusion-training

## Purpose

Tools, example configs and research for training image models (LoRAs) on a single GPU
training host. The training data itself stays on that host (location in the git-ignored
`AGENTS_LOCAL.md`; template `AGENTS_LOCAL.example.md`). This repo holds the tooling around it: captioning pipelines, parameterised/templated training
configs (so a new experiment iteration doesn't mean hand-editing model identifiers in TOML),
and the notes from each experiment.

The first thread is a research spike on fine-tuning Ideogram 4 with musubi-tuner, in
particular how to caption training images in Ideogram 4's structured JSON prompt format.

Agents start at `CLAUDE.md`; the shared training library is `sdtrain/` (see `sdtrain/README.md`).
