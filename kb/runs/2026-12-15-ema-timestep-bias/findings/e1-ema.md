---
lane: e1
run: 2026-12-15-ema-timestep-bias
date: 2026-12-15
sources: 22
confidence: well-supported
---
# EMA of LoRA weights for diffusion/flow style LoRAs: trainer support, outcomes, conversion

Grades: E3 = reproducible from code/config; E4 = reported outcome by a named source; E5 = talk/opinion; G = general theory, not shown on diffusion LoRAs. "calc" = my arithmetic from stated formulas (script at `.../research/2026-12-15-ema-timestep-bias/ema_calc.py`, reproducible).

## TL;DR
- **musubi-tuner has no working in-training EMA.** Only `lora_post_hoc_ema.py` (post-hoc over saved LoRA files). The one in-training EMA in the tree is a Flux.2 "Self-Flow" teacher that is a stub raising `NotImplementedError`. [E3; snapshot 2026-12-12, main re-read for the script 2026-12-15]
- **No shown outcome evidence that EMA or checkpoint averaging helps or hurts a diffusion style LoRA.** Every doc that recommends it (musubi, sd-scripts, ai-toolkit) states an expectation, not a result. The measured evidence is diffusion pre-training (EDM2, constant-LR EMA) and LoRA RL post-training stability, both G for us. Absence found by several searches, not proof. [E3 for the docs; absence well-supported]
- **musubi script semantics:** decay `beta` is per file, not per step. `beta=0.95` with saves every 50 steps is a ~20-save (~1000-step) window and, over 40 files, leaves the first file 13.5% of the result (calc). `--sigma_rel` instead scales the window with the number of files passed (file index = time), and gives file 0 zero weight. [E3]
- **Traps:** mtime sort (copies reset it), first-file dominance with `--beta`, `lora_down`/`lora_up` averaged separately (not the product), alpha must match, metadata copied from the newest file, `sigma_rel` >= ~0.2887 crashes (no non-negative root; calc). [E3]
- **Other trainers:** ai-toolkit (in-training, per optimizer step, saves EMA weights, config default 0.999, no warm-up, so 2000 steps leave 13.5% of the init in the shadow, calc), SimpleTuner (`--use_ema`, `--ema_decay`, interval, warm-up, LoRA EMA state supported), OneTrainer (off by default, 0.999, update every 5 steps, EMA copied in for saves and samples). sd-scripts has only a post-hoc script ported from musubi. [E3]
- **Decay conversion (save spacing 50):** per-step `d` is `d^50` per save. 0.99 gives ~2 saves of window (almost no averaging of 50-step saves); 0.999 gives ~20 saves. Per-save beta 0.8 ~ 5 saves ~ 250 steps ~ per-step 0.9955. [calc, G for the equivalence]
- **Restarts:** averaging within the last low-LR tail of a cycle mostly re-averages an already settled trajectory; averaging across restarts mixes two different basins' excursions (SWA/snapshot-ensemble style, G). These are two different tests; run both. [G + reasoning]
- **Recommended cheap test:** offline, no training: 4 arms on one finished run (last file; tail average; end-of-cycle snapshot average; sigma_rel on the full run) rendered at the operator's CFG 7 and 3, fixed seeds, including portrait prompts. Section 5 gives kill criteria. EMA is expected to remove checkpoint-to-checkpoint jitter, not to cure over-fitting to one look or murky CFG-1 output. [reasoning, ungraded]

## Findings

### 1. musubi-tuner EMA support

**1a. No in-training EMA that works.**
- `src/musubi_tuner/training/trainer_base.py` has hook stubs only: around lines 1324-1360 the docstrings of `on_post_optimizer_step` ("Use for EMA updates or any post-step bookkeeping", ~l.1343) and `on_post_save` (companion files such as EMA weights, ~l.1360). Search for `ema` in that file returns only those docstring lines. Local snapshot `.../2026-12-12-style-lora-peak-then-fade/corpus/musubi-tuner/src/musubi_tuner/training/trainer_base.py` (primary, fetched 2026-12-12 by an earlier lane, re-grepped 2026-12-15). E3.
- `src/musubi_tuner/flux_2_train_network_self_flow.py` (same snapshot): `Flux2SelfFlowNetworkTrainer` documents `ema_lora_state` as an EMA "teacher" (l.43), an `--ema_decay` default 0.999 (l.~364), `lerp_(..., 1 - args.ema_decay)` in the docstring of `on_post_optimizer_step` (l.~253), but the method body raises `NotImplementedError("Self-Flow EMA update - see PR #913 _update_ema_weights")` (l.262) and `on_post_save` also raises (l.~300). It is Flux.2-only, a teacher for a self-supervised objective, and unfinished in the snapshot. Not usable for Ideogram 4. E3. Whether PR #913 has since merged: not checked (snapshot is 3 days old).
- A web search for a musubi EMA PR/issue returned nothing relevant (2026-12-15). Absence of evidence.
- The local KB already records "No in-training EMA" for Ideogram 4 (`kb/notes/models/ideogram-4.md` l.131); `docs/ideogram4.md` is silent on EMA (earlier lane).

**1b. Post-hoc script: `src/musubi_tuner/lora_post_hoc_ema.py`** (primary, WebFetch of raw main 2026-12-15; line numbers below are from that fetch and match the local snapshot copy). Entry shim `lora_post_hoc_ema.py` at repo root. Documented in `docs/tools.md` (sec. "LoRA Post-Hoc EMA merging"); sd-scripts ported it as `networks/lora_post_hoc_ema.py` (PR #2510, sd-scripts README l.51, and `docs/lora_post_hoc_ema.md`).
- Args (l.121-132): positional files; `--no_sort`; `--beta` default 0.95; `--beta2` default None = beta (linear interpolation of beta from file 2 to the last file); `--sigma_rel` default None; `--output_file` required.
- Algorithm: sort by mtime unless `--no_sort` (l.32-34). Metadata taken from the last (newest) file (l.37-43). State initialised from `path[0]`, floats upcast to fp32 (l.46-59). For each later file `i = 0..n-2`:
  - beta mode: `beta = beta1 + (beta2-beta1)*(i/(ema_count-1))`, or `beta1` if one step (l.74); update `state = state*beta + new*(1-beta)` (l.96).
  - sigma_rel mode: `t = i+1`, `beta = (1 - 1/t)**(gamma+1)` (l.71-72) with gamma from the cubic of EDM2 Algorithm 2 (l.16-25). So `t` is the file index, not the training step.
  - Output cast back to original dtype (l.101-103); hashes recomputed (l.106-110).
- Decay semantics: beta applies **per file**, not per step, and nothing in the script knows the save spacing. Weight on the first file with constant beta over n files is `beta^(n-1)`; sd-scripts' doc states this and warns that with few files the oldest dominates (4 files at 0.9: ~73%) (sd-scripts `docs/lora_post_hoc_ema.md`, WebFetch 2026-12-15). Calc for 40 saves (steps 50..2000):

| setting | weight on last file | files covering 90% of weight | mean step of the result (sd) |
|---|---|---|---|
| beta 0.5 | 0.50 | 4 | 1950 (71) |
| beta 0.7 | 0.30 | 7 | 1883 (139) |
| beta 0.8 | 0.20 | 11 | 1800 (223) |
| beta 0.9 | 0.10 | 22 | 1557 (442) |
| beta 0.95 (default) | 0.05 | 40 (all; first file keeps 13.5%) | 1179 (653) |
| sigma_rel 0.05 | 0.37 | 5 | 1920 (97) |
| sigma_rel 0.10 | 0.19 | 10 | 1806 (195) |
| sigma_rel 0.15 | 0.11 | 16 | 1674 (292) |
| sigma_rel 0.20 | 0.07 | 22 | 1515 (390) |
| sigma_rel 0.25 | 0.04 | 29 | 1308 (487) |

  Method: weights built by the script's own recursion; step = 50 x file number. All E3-by-calc.
- sigma_rel mode scales with the file list: the profile is `tau^gamma` over index, so the window is ~sigma_rel x (number of files) counted back from the newest. To centre an average on an interior step (say a good checkpoint at step 1200), pass only files up to it. Files after the one you care about are otherwise included only if listed.
- Docs' own advice (`docs/tools.md`, primary): beta 0.9 over the latter half of training; beta 0.95 if converged early; beta 0.8 "to avoid overfitting"; sigma_rel 0.2 (all epochs), 0.25 early convergence, 0.15 to omit the last overfitted epochs; "optimal values may vary"; no measured results. Advice is written for per-epoch saves of a 30-epoch run. E3 for the text; the recommendations themselves E5.

**1c. Traps (all E3 from code unless marked):**
1. **mtime ordering.** Copying or syncing checkpoints (rsync without `-t`, scp, docker cp) resets mtimes and silently scrambles order. Use `--no_sort` with files listed oldest to newest (l.32-34; sd-scripts doc says the same).
2. **First file is the init, with beta mode it keeps `beta^(n-1)`.** Pass only the stretch you want averaged. In sigma_rel mode file 0 gets zero weight (t=1 gives beta 0, l.71-72), so file 0 is dropped.
3. **Index is not step.** File k is treated as time k; saves at steps 50..2000 are really times 1..40. For long lists the offset is minor; for 4-6 files it distorts the profile slightly (reasoning).
4. **Per-save beta only approximates a per-step EMA.** The script sees snapshots every 50 steps; the EDM2 reconstruction needs dozens of snapshots and loses accuracy with one average per snapshot (EDM2 sec. 3, ar5iv, 2026-12-15, G).
5. **A and B averaged separately.** The loop averages every float key, so `lora_down` and `lora_up` are averaged independently (l.93-96); the averaged delta-W is not the average of delta-W (cross terms). sd-scripts' doc says the difference is small for late checkpoints (its claim, no measurement). Reasoning: larger across a restart where both factors move a lot. E3 for behaviour.
6. **`alpha` tensors must be identical** across files or it raises (l.80-86); non-float tensors keep the first file's value (l.53-59, 88-91).
7. **Metadata from the newest file** (l.37-43): step count, LR and epoch in the metadata describe the last file, not the average; hashes are recomputed so tooling will not flag it. Name outputs yourself.
8. **sigma_rel upper bound.** Code picks the largest real root >= 0 (l.24); at sigma_rel >= 1/(2 sqrt 3) = 0.2887 (gamma = 0, uniform) there is no non-negative root and numpy returns an empty set, so `max()` raises (calc: sigma_rel 0.2887 raised ValueError; 0.28 gave gamma 0.17, weights 0/0.20/0.25/0.27/0.29 on 5 files). The docs say values up to 0.5 are typical; 0.3 and above fail in this code. For a plain mean of a few snapshots, use a few-line script, or pass 0.28 and a throwaway first file.
9. **Save precision.** Output is stored in the first file's dtype (l.101-103). If the trainer saved bf16, the average is rounded to bf16 again; musubi docs (`docs/hunyuan_video.md` ~l.234) say fp32 saves preserve information for post-hoc EMA and merging, but that note is under HunyuanVideo; check `--save_precision` support for the Ideogram trainer (not verified).
10. Project note: musubi LoRAs run as forward hooks in the trainer and merge in ComfyUI (CLAUDE.md); an averaged file is still a standard LoRA file, so it loads in both. (Operator doc, not tested here.)

### 2. Other trainers

| trainer | in-training EMA | defaults | update | what is saved | evidence |
|---|---|---|---|---|---|
| ai-toolkit | yes, over the optimizer's param groups (so LoRA params) | `EMAConfig.ema_decay` 0.999 (`toolkit/config_modules.py` l.835-839); the class default in `toolkit/ema.py` is 0.995 but the config value is passed in; `use_ema` False; no num_updates warm-up unless `use_num_updates` (not exposed in config) | once per real optimizer step, after clipping and the step, skipped while accumulating (`extensions_built_in/sd_trainer/SDTrainer.py` l.2392-2400) | `save()` calls `ema.eval()` first ("always save params as ema", `jobs/process/BaseSDTrainProcess.py` l.518-520); samples also use EMA (l.371-373). So the saved LoRA is the EMA. | E3 (fetched 2026-12-15) |
| SimpleTuner | yes (`init_ema_model` builds `EMAModel` over `_get_trainable_parameters()`; `--init_lora_ema` loads an EMA state for LoRA; `trainer.py` l.4396-4455, OPTIONS l.2026-2030) | `--use_ema` off; `--ema_decay` doc examples 0.999 slow / 0.99 fast (OPTIONS l.1378-1381); default value not read; `--ema_update_interval`, `--ema_warmup_steps` (copy current weights at step N then fixed decay; default 0 keeps the old ramp), `--ema_device` cpu default | per interval of optimizer steps | final save copies EMA to the trained component in one branch (`trainer.py` l.~7985, the non-FSDP2 full-model branch); whether intermediate LoRA checkpoints store EMA or raw weights was not determined; EMA state is stored separately as `ema_model.pt` | E3 partial |
| OneTrainer | yes, `ema` OFF/GPU/CPU | `ema_decay` 0.999, `ema_update_step_interval` 5 (`modules/util/config/TrainConfig.py` l.1304-1306); decay ramp `min((1+n)/(10+n), decay)` (`modules/module/EMAModule.py` l.31-35) | every 5th optimizer step | save and sampling swap EMA in (`copy_ema_to`, `modules/trainer/GenericTrainer.py` l.333-337, 556-557); a "no-ema" sample set is made by default (`non_ema_sampling` True, l.351) | E3 |
| sd-scripts | none in training (grep of `train_network.py` finds no `ema`) | post-hoc only: `networks/lora_post_hoc_ema.py`, `--beta` 0.95, `--sigma_rel` | per file | merged LoRA | E3 |
| musubi-tuner | none usable (1a); post-hoc script | see 1b | per file | merged LoRA | E3 |

- ai-toolkit conversion (calc): `0.999^2000 = 0.135`, i.e. with the config default and no warm-up the EMA LoRA keeps 13.5% of its initial state (LoRA B = 0 at init, so the saved delta is also scaled down) at the end of a 2000-step run, and lags the raw weights by ~1000 steps. `0.99^500 = 0.0066` is negligible; `0.99` (the how-to's value) is a ~100-step window and is the mildest option. The example config comment says EMA "will smooth out learning, but could slow it down" (`config/examples/train_lora_flux_24gb.yaml`, l.57-60: lr 1e-4, 2000 steps) - E5 (author's statement, no test).
- SimpleTuner states a high-LR run "is advantageous" with EMA and warm-up (OPTIONS l.1291), no data. E5.
- Earlier search-engine summary claimed "SimpleTuner documents that EMA does not apply to LoRA". The current code and docs contradict this (`--init_lora_ema`, `EMAModel` on trainable params). Treat that claim as stale/unsupported.
- The local KB note lists two outside configs with EMA 0.99 (`kb/notes/models/ideogram-4.md` l.183, 192): configs only, no outcomes. E5.

### 3. Outcome evidence (shown vs claimed)

**Shown on diffusion LoRAs: none found.** Searches (2026-12-12 earlier lane, repeated 2026-12-15: LoRA+EMA flux, ai-toolkit ema_decay, post-hoc EMA musubi, LoRA checkpoint averaging, reddit/civitai terms) returned no side-by-side of EMA/averaged vs raw LoRA for style LoRAs. One Qwen-Image LoRA author said they would use the post-hoc script to merge their best checkpoints: a plan, not a result (answeroverflow thread, seen only in a search snippet; page fetch returned 429; secondhand, E5). Absence, not proof; community comparisons may exist behind Discord/Civitai that search does not index.

**Closest shown results (all G for us):**
- Diffusion pre-training, constant LR (SiT-XL/2 + REPA, ImageNet 256, up to 800k steps; arXiv 2610.22945, fetched 2026-12-15): EMA 0.9999 at constant LR gave FID-5K 9.2139 at 400k; without EMA FID worsened by ~1.8 to 4.4 across checkpoints; cosine decay + EMA 9.1248, and from the 360k branch 9.4895 without EMA to 9.1248 with. Checkpoint variability (trace variance of adjacent checkpoints): constant-LR online 7.16, constant EMA 5.6e-3, cosine-decay model 7.4e-4, cosine-decay EMA 1.2e-4. So **EMA mostly matters when LR is constant; once LR is decayed the raw model is already about 1e-4-1e-3 as variable as the online constant-LR model, and EMA adds a further ~6x on top**. E4 (preprint), regime pre-training. The operator's cosine-with-floor schedule is the decayed case.
- Same paper: reports its EMA baseline in the ReFL (reward fine-tuning) arm evaluates EMA LoRA weights, no ablation. E4.
- EDM2 (Karras et al., CVPR 2024, arXiv 2312.02696; abstract fetched, details via ar5iv 2026-12-15): optimal EMA length ~9-13% of training in ImageNet-512; shorter when LR is higher; depends strongly on guidance, with very short EMA (1.5-2%) best at guidance 1.2; anecdotal that the optimum shortens with capacity and with lower dataset complexity. E4 pre-training. **Implication: the EMA that is best at CFG 1 is not the one best at CFG 7**, relevant because the operator judges at CFG 7→3.
- LCSC (arXiv 2404.02241): learned linear combination of checkpoints beats EMA on diffusion/consistency models; EMA comparison and "EMA suboptimal" claim read only through a search snippet (secondhand; paper PDF listed in the search, not opened). G.
- DiffusionART (arXiv 2610.12572, fetched 2026-12-15): LoRA r32/a32... rank 32, alpha 64 RL post-training of SD3.5-M/FLUX; rollout-policy EMA with decay `min(0.001 i, 0.5)` (OCR up to 0.999); without EMA the on-policy variant "severely collapses"; a no-EMA two-update variant avoids collapse but trains 15.2x slower. No numeric table for the EMA ablation. E4 but RL, not supervised style fine-tuning: **EMA there stabilises a feedback loop, which a supervised LoRA lacks**; G.
- SWA (Izmailov et al., arXiv 1803.05407) and Snapshot Ensembles (Huang et al., arXiv 1704.00109): averaging or ensembling points along a trajectory with cyclical or constant LR improves generalisation (CIFAR/ImageNet CNNs; snapshot ensembles at cycle ends). Abstracts fetched 2026-12-15. G.
- Model soups (arXiv 2203.05482; earlier lane, abstract only): averaging fine-tuned models beats best single on classification. G.
- Small-BERT LoRA study (arXiv 2508.17586, via search snippet only): EMA hurt; authors tie it to short runs and decay choice (0.999 retains too much of init, 0.5 unstable). Secondhand, E4 but LLM; G. Consistent with the 13.5%-of-init point for ai-toolkit above.
- Net: expected benefit is **smoothing checkpoint-to-checkpoint noise**; no evidence it improves identity drift, style specificity or CFG-1 muddiness. Averaging is a diagnostic of how much of the noise is trajectory wander (matches `kb/notes/practices/peak-then-fade.md` l.77).

### 4. Converting decay to the operator's setup (saves every 50 steps, 1650-2050 steps)

- Per-step EMA with decay `d`: window ~`1/(1-d)` steps; the weight on a snapshot `k` steps old is `(1-d) d^k`. Per-save beta equivalent = `d^50`. Calc table:

| per-step d | per-save beta (50 steps) | window | in saves |
|---|---|---|---|
| 0.99 (ai-toolkit how-to) | 0.605 | 100 steps | 2 |
| 0.995 | 0.778 | 200 | 4 |
| 0.998 | 0.905 | 500 | 10 |
| 0.999 (ai-toolkit/OneTrainer default) | 0.951 | 1000 | 20 |
| 0.9995 | 0.975 | 2000 | 40 |

  Inverse: beta 0.5 ~ per-step 0.986 (2 saves); 0.7 ~ 0.9929 (3.3); 0.8 ~ 0.9955 (5); 0.9 ~ 0.9979 (10); musubi default 0.95 ~ 0.99897 (20 saves ~ 1000 steps).
- Reading for our plan: a 0.99 in-training EMA averages only ~2 saves, nearly no smoothing at 50-step saves; to remove checkpoint-to-checkpoint noise at batch 1 a window of 5-10 saves (250-500 steps, per-step 0.9955-0.998, per-save beta 0.8-0.9) is the range to test. 0.999 with 2000 steps lags a full ~1000 steps behind and keeps 13.5% of init if no warm-up (ai-toolkit) - too long for these runs. G for the choice, calc for the numbers.
- Batch size 1 vs EMA length: EDM2 gives no batch-1 result; the argument that a noisier trajectory wants a longer window is theory (G). The earlier lane's note (w1) already recorded ~10-step gradient averaging by Adam beta1 and that a smooth ~250-step peak is not obviously white noise (inference, ungraded).
- **Cosine with hard restarts.** The LR is high at the start of each cycle and ~1% of peak at the end of each cycle.
  - *Within the low-LR tail of one cycle:* weights barely move, so averaging the last ~5-10 saves of a cycle returns almost the last checkpoint; the decayed-LR variability numbers above (G) predict little change. Use this arm as the control for "EMA does nothing when LR is already decayed".
  - *Across a restart:* the trajectory after restart leaves the previous cycle's end point and wanders; a beta window that straddles the restart averages a settled point with a wandering one. A single exponential EMA across restarts gives the pre-restart point a decaying weight and is approximately an SWA of two different excursions; not what Karras post-hoc EMA assumes (a single monotone decay of EMA relative to length). G + reasoning.
  - *Cycle-end snapshots:* taking the low-LR end of each cycle and averaging them (Snapshot Ensembles/SWA logic, G) is the principled cross-restart average; with 2-4 snapshots use a uniform mean, not the script's recency-weighted beta. In sigma_rel mode, do not pass the entire run when the aim is a cycle-end subset: the file-count scale then shrinks the window.
  - Whether the final checkpoint should come from the last cycle or the best cycle depends on the peak-then-fade finding; averaging cannot rescue a faded cycle (earlier lane, w1 Finding 5).

### 5. Cheapest test: post-hoc EMA over a finished run (no training cost)

Prerequisites: a finished run with all 50-step saves, mtimes intact (or `--no_sort` with explicit order), same alpha. Use fp32 or the run's native save dtype and name outputs with the arm.
Arms (each rendered at the operator's CFG 7 and CFG 3, same fixed seeds, the same prompt set incl. portrait identity prompts and a few transfer prompts):
- A0: the checkpoint you would normally pick (last of the final cycle, and its two 50-step neighbours).
- A1: tail EMA within the last cycle: last ~10 saves, `--beta 0.8` (about 5-save window).
- A2: wide tail: last ~20 saves, `--beta 0.9`.
- A3: sigma_rel over all saves of the run, `--sigma_rel 0.1` (about the last 10 saves; scales with run length).
- A4: end-of-cycle snapshots (2-4 files) as a plain mean (small script, or `--sigma_rel 0.28` with a throwaway first file).
Metrics: (i) smoothness: render the same seed on every 50-step save and on arms; compare adjacent differences (LPIPS or pixel difference between neighbours, and a manual ranking of "jumpiness"); (ii) portrait identity consistency at the late-checkpoint saves; (iii) operator's usual pick-the-best review in ComfyUI.
- **Confirms** the idea (add EMA to the next plan): A1/A2/A3 render with lower neighbour-to-neighbour variation than raw checkpoints, same or better style strength, no loss of identity, at both CFG 7 and CFG 3, in a blind comparison by the operator (E2 until the operator verifies).
- **Kills** it: arms are visually indistinguishable from A0 (a decayed-LR run is already smooth; expected result, G), or only look different by being weaker/blurrier (style dilution), or the effect flips between CFG 7 and CFG 3.
- **Partial:** averaged arms are smoother but weaker: then the value is as a stable selection aid, not an improvement; in-training EMA adds nothing musubi can do (no implementation) so stop here.
- What it cannot answer: whether averaging fixes the over-fitting to one artist's look, CFG-1 murk, or identity drift: those depend on data, captions and objective (the earlier lane's mechanisms), and an average of drifted checkpoints is drifted. A denser cadence (25-step saves) in the next run would improve post-hoc resolution at ~100 MB per LoRA... size not measured; check.
- **In-training EMA for Ideogram 4 is not an option in musubi today.** Implementing it would be the Self-Flow hook route (`on_post_optimizer_step`, `on_post_save`) over LoRA tensors; an effort item with no evidence of payoff, so defer until the post-hoc test shows a gain.

## Implications (ranked)
1. **Do not add EMA to the next training plan on current evidence.** Run the post-hoc test (section 5) on an existing finished run first; it costs minutes and no GPU training. Wrong if: the test shows clear smoothness without style loss, and the operator wants it as the default; then post-hoc over saves (not in-training) is still the musubi-supported route.
2. **If averaged, choose a short window (5-10 saves at 50-step spacing: beta 0.8-0.9 or sigma_rel ~0.1) and judge at the real CFG range.** 0.95 default is a ~1000-step window and keeps 13% of the first file; 0.99 per step is ~2 saves. Wrong if: EDM2's guidance-dependence of the optimum does not transfer to LoRA (it is shown only for pre-training).
3. **Treat cycle structure as the design variable:** within-cycle tail averaging is the control (little expected), cycle-end snapshot averaging is the interesting arm. Wrong if: restart basins differ so much that the averaged LoRA falls off the loss valley (LoRA A/B averaged separately, product not averaged); the test shows this directly as broken or washed-out renders.
4. **EMA addresses noise only.** Do not expect it to fix portrait drift, CFG-1 murk or over-fitting; those need other levers (other lanes/KB). Wrong if: drift at late checkpoints is itself a high-frequency wander that averaging removes (the test would show it in A1-A3).
5. **If the how-to's ai-toolkit config is copied elsewhere:** 0.99 is mild and harmless; the 0.999 default is not (lag and init retention). E5/E3.

## Could not verify
- Any measured comparison of EMA/averaged vs raw LoRA for diffusion style LoRAs (searched 5+ queries incl. reddit/civitai phrasing; none surfaced). Answeroverflow thread fetch returned 429 (read only via snippet).
- Whether musubi PR #913 (Self-Flow EMA) has merged since the 2026-12-12 snapshot; GitHub API search needs authentication (401).
- SimpleTuner: default values of `use_ema`/`ema_decay`/`ema_update_interval` (field registry fetch returned 14 bytes) and whether intermediate LoRA checkpoints (not the final save) store EMA weights.
- LCSC's explicit EMA comparison numbers (paper body not opened); the 2508.17586 BERT EMA result (snippet only).
- Whether the Ideogram 4 trainer in musubi supports `--save_precision fp32` (not read).
- Size/ordering of the operator's saves and whether mtimes are intact (local, not inspected).
- OneTrainer: that EMA covers LoRA parameters (it builds from the trained `parameters`, `modules/util/create.py` `create_ema`, l.938, not read in full).

## Open questions
- Does averaging A/B separately vs averaging delta-W matter at this rank/LR across a restart? A 20-line offline script could compare the two merges numerically (norm of difference) on real saves.
- Optimal window at CFG 3 vs CFG 7 for a LoRA (EDM2 guidance dependence): answered only by the post-hoc test, by arm A1 vs A3.
- Would a denser save cadence plus uniform weight averaging (LAWA-like, arXiv 2209.14981, abstract only earlier) beat exponential weights? Source: the same test, extended.

## Sources
- https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/lora_post_hoc_ema.py · primary · 2026-12-15 · script, lines, semantics
- <scratchpad>/research/2026-12-12-style-lora-peak-then-fade/corpus/musubi-tuner/ (docs/tools.md, trainer_base.py, flux_2_train_network_self_flow.py, docs/hunyuan_video.md) · primary (local snapshot of main, fetched 2026-12-12) · 2026-12-15 re-read · docs, hooks, Self-Flow stub
- https://github.com/kohya-ss/musubi-tuner/releases · secondary (search result only) · 2026-12-15 · no EMA in listed notes
- https://raw.githubusercontent.com/kohya-ss/sd-scripts/main/docs/lora_post_hoc_ema.md · primary · 2026-12-15 · ported script, first-file weight
- https://raw.githubusercontent.com/kohya-ss/sd-scripts/main/README.md · primary · 2026-12-15 · PR #2510, port note
- https://raw.githubusercontent.com/kohya-ss/sd-scripts/main/train_network.py · primary · 2026-12-15 · no ema (grep count 0)
- https://raw.githubusercontent.com/ostris/ai-toolkit/main/toolkit/ema.py · primary · 2026-12-15 · EMA class
- https://raw.githubusercontent.com/ostris/ai-toolkit/main/toolkit/config_modules.py · primary · 2026-12-15 · EMAConfig defaults
- https://raw.githubusercontent.com/ostris/ai-toolkit/main/jobs/process/BaseSDTrainProcess.py · primary · 2026-12-15 · setup_ema, save with EMA
- https://raw.githubusercontent.com/ostris/ai-toolkit/main/extensions_built_in/sd_trainer/SDTrainer.py · primary · 2026-12-15 · per-step update
- https://raw.githubusercontent.com/ostris/ai-toolkit/main/config/examples/train_lora_flux_24gb.yaml · primary · 2026-12-15 · ema 0.99 comment
- https://raw.githubusercontent.com/bghira/SimpleTuner/main/documentation/OPTIONS.md · primary · 2026-12-15 · EMA flags
- https://raw.githubusercontent.com/bghira/SimpleTuner/main/simpletuner/helpers/training/trainer.py · primary · 2026-12-15 · init_ema_model, save copy_to
- https://raw.githubusercontent.com/bghira/SimpleTuner/main/simpletuner/helpers/training/ema.py · primary · 2026-12-15 · warm-up, power, decay
- https://raw.githubusercontent.com/Nerogar/OneTrainer/master/modules/util/config/TrainConfig.py · primary · 2026-12-15 · defaults
- https://raw.githubusercontent.com/Nerogar/OneTrainer/master/modules/module/EMAModule.py · primary · 2026-12-15 · decay ramp, interval
- https://raw.githubusercontent.com/Nerogar/OneTrainer/master/modules/trainer/GenericTrainer.py · primary · 2026-12-15 · EMA on save/sample
- https://arxiv.org/abs/2312.02696 and https://ar5iv.labs.arxiv.org/html/2312.02696 · primary (CVPR 2024 / mirror) · 2026-12-15 · Karras post-hoc EMA, sigma_rel
- https://arxiv.org/html/2610.22945v1 · secondary (preprint, first 100k chars read) · 2026-12-15 · EMA vs decay vs Schedule-Free numbers
- https://arxiv.org/html/2610.12572 · secondary (preprint, first 100k chars) · 2026-12-15 · LoRA RL EMA
- https://arxiv.org/abs/1803.05407 and https://arxiv.org/abs/1704.00109 · primary (abstracts) · 2026-12-15 · SWA, snapshot ensembles
- https://www.answeroverflow.com/m/1405192382076555304 · community (snippet only) · 2026-12-15 · user plan to merge Qwen-Image LoRA checkpoints
- kb/notes/practices/peak-then-fade.md, kb/notes/models/ideogram-4.md, kb/runs/2026-12-12-style-lora-peak-then-fade/findings/w1-optimizer-noise-averaging.md · primary (local KB) · 2026-12-15 · prior findings (LCSC, LAWA, model soups, Karras via earlier lane)
