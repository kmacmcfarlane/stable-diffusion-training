---
question: What do the operator's own Qwen-Image full-finetune runs and a long chatbot conversation about small-dataset training establish about learning rate, triggers, captions, evaluation, memory and regularization?
run: 2026-12-07-small-dataset-training-sources
date: 2026-12-07
retrieved: 2026-12-07
intensity: standard
shape: kb
confidence: well-supported
supersedes: []
volatile: false
audience: agents
---
# Sources

Both sources are the operator's private notes and are not in this repository. They are
summarised in the findings and never quoted at length. The only exact strings reproduced are
the operator's own trigger phrase for the 225-image dataset and generic sample-prompt subjects.

| ID | Source | Kind | Date | Tier |
|---|---|---|---|---|
| S1 | Operator's run log: Qwen-Image full finetune with musubi-tuner on a 225-image painted style dataset | Personal training notes (note-app export), about 18 runs in log order, settings and results | Undated; runs predate 2026-12 | Primary for **[observed]** and **[measured]** claims |
| S2 | Operator's chatbot conversation on small-dataset training and sampling (7-image and 225-image sets, musubi-tuner, Qwen-Image, ComfyUI) | Chat transcript: the operator's run reports plus the chatbot's suggestions | Undated; same period as S1, and it overlaps S1's later runs | Operator statements: primary **[observed]**. Chatbot replies: **[advice]**, unverified, wrong in places |

Operator's private notes, not in repo. The originals stay in the untracked sidecar.

What was left out on purpose: dataset file names (some name artists), the per-image captions,
the 7-image set's name, slug and style phrase (they describe a third party's artwork),
host names and paths, and a credential that appears in S2's pasted command output.
