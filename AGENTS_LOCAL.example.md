# AGENTS_LOCAL.md — this machine's setup (template)

Copy to `AGENTS_LOCAL.md` (git-ignored) and fill in. Agents read it at the start of every session (CLAUDE.md
§ Read first). Keep secrets out: name where a secret lives, never its value.

## Training host

- Name / SSH alias: `<host>` (`ssh <host>`), GPU: `<model, VRAM>`, OS: `<os>`.
- Long jobs: `systemd-run --user --unit=<name> --collect --working-directory=<abs dir> …` (a queued unit starts in
  `$HOME` without `--working-directory`).
- Things that share the GPU and how to coordinate (other services, other agent sessions): `<…>`.

## Where things live on the host

| What | Path |
|---|---|
| Datasets | `<datasets root>/<dataset>/` (+ manifests) |
| Trainer checkouts | `<repos root>/<org>/<repo>` (e.g. musubi-tuner, ai-toolkit) with their venvs |
| Runs (launcher, run dirs, logs) | `<runs dir>` |
| Training checkpoints | `<checkpoints root>/<family>/<run>/` |
| Shipped LoRAs (+ cards) | `<lora root>/<family>/` |
| Base models | `<models root>` |
| ComfyUI (checkout, outputs, user workflows) | `<comfyui dir>`, `<outputs dir>`, `<workflows dir>` |
| Sampler renders | `<sampler outputs>/<training run>/<study>/` |
| Review copies for the operator | `<review dir>` |
| Telemetry data | `<telemetry dir>` |

## Links the operator can click

How the operator opens host files from chat (e.g. a mapped drive and `file:///X:/…` links), what does not work, and
where to copy files that live elsewhere before linking them.

## Services

ComfyUI URL, W&B URL and project, other dashboards: `<…>` (internal URLs stay in this file only).

## Peer sessions

Names and roles of other agent sessions this one works with (e.g. the checkpoint sampler), and their standing rules.

## Private data in this checkout

- `local/` (git-ignored, own git repo): private research, investigations, reports; index `local/INDEX.md`.
- `.run-notes/` (git-ignored, own git repo): plans, run notes, study notes.
- Other private inputs (e.g. example images): `<path>`, never committed.
