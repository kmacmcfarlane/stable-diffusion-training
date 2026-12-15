# Models and trainers (by-entity)

One note per model or trainer: facts, licence, settings that worked or broke, memory/speed,
pitfalls. Limit: 12 notes, then split by family.

| Note | What |
|---|---|
| [ideogram-4.md](ideogram-4.md) | Ideogram 4 with musubi-tuner LoRA: facts and licence, JSON caption schema and verifier rules, hooks and CFG presets, memory and speed on a 96 GB card, pitfalls (safety-filter placeholder, wandb under systemd) |
| [qwen-image.md](qwen-image.md) | Qwen-Image with musubi-tuner: full-finetune LR band (2e-6 worked, 3e-6 damaged), sample/dataset TOML keys, memory and speed on 24 GB and 96 GB cards, pitfalls |
| [ideogram-4-6.md](ideogram-4-6.md) | Ideogram 4.6 Dev: architecture vs 4, sampling, editing, trainers, license |
