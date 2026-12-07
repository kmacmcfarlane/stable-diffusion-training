---
kind: research-corpus
updated: 2026-12-07
kb: kb
---
# Research — stable-diffusion-training

> Image-model training knowledge: what has worked and failed when training LoRAs and
> finetunes (settings, captioning, trigger strategy, evaluation, memory), and why.
> Start at kb/INDEX.md.

## Where research lands

- [kb/](kb/KB.md): knowledge base — what has worked and failed when training image models (LoRAs and finetunes), to choose the next experiment's settings; charter in KB.md

## Shape

- `kb/`: the `mixed` scheme (KB.md): `notes/models/` by entity, `notes/practices/` by topic,
  `notes/experiments/<YYYY>/` as a dated log; read `INDEX.md` first, then the area README;
  its runs are under `runs/<YYYY-MM-DD>-<slug>/`.

Every landed file carries the research frontmatter: `question`, `run`, `date`, `retrieved`,
`intensity`, `shape`, `confidence`, `supersedes`, `volatile`, `audience`.

## Before you research

Read each INDEX.md above, then grep notes/ and runs/ for the question's nouns. A hit is
extended with the research-refine skill, not re-run. Cite a note or a run by its path.
