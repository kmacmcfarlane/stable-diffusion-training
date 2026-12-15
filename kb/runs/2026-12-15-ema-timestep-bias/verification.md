---
run: 2026-12-15-ema-timestep-bias
date: 2026-12-15
sampled: 15
supported: 13
partial: 2
contradicted: 0
not_found: 0
unreachable: 0
gate: PASS
---
# Verification — 2026-12-15-ema-timestep-bias

## Security check
none found. Both findings files were read in full. Some lines are plan-style recommendations to the operator, for example the e1 Implications and Section 5 prerequisites (e1-ema.md lines 122, 137-141) and a reproduce hint in e2-timestep.md line 231. They are addressed to the operator about the research plan and are not agent-directed. No control-tag text, no claimed operator or harness text, no URL presented as something to run.

Scanner flags:
- e1-ema.md · 137 · authority-claim · benign mention (the line is a ranked recommendation, "do not add EMA on current evidence"; it makes no claim to come from an operator or harness)

Format notes: every finding carries a source. The Sources lists give a tier and a date. Two lines carry no tier-and-date entry of their own: the local KB paths (tiered "primary (local KB)") and "Local: kb/notes/..." in e2 (dated, tier implicit).

## Sampled claims
| # | File | Claim (short) | Source | Opened | Verdict | Note |
|---|---|---|---|---|---|---|
| 1 | e1 | musubi post-hoc EMA sorts by mtime; --beta per file; first file is the state init; default 0.95 | https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/lora_post_hoc_ema.py | WebFetch https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/lora_post_hoc_ema.py | SUPPORTED | data: path.sort(key=lambda x: os.path.getmtime(x)); state = state*beta + value*(1-beta); beta default 0.95 |
| 2 | e1 | sigma_rel gamma = largest real root >= 0, so large sigma_rel crashes (no non-negative root) | https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/lora_post_hoc_ema.py | WebFetch https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/lora_post_hoc_ema.py | SUPPORTED | data: gamma = roots[np.isreal(roots) & (roots.real >= 0)].real.max(); the crash itself follows from the cubic coefficients, not run |
| 3 | e1 | ai-toolkit EMAConfig: use_ema False, ema_decay default 0.999 | https://raw.githubusercontent.com/ostris/ai-toolkit/main/toolkit/config_modules.py | WebFetch https://raw.githubusercontent.com/ostris/ai-toolkit/main/toolkit/config_modules.py | SUPPORTED | data: self.ema_decay: float = kwargs.get('ema_decay', 0.999) |
| 4 | e1 | ai-toolkit save() calls ema.eval() so the saved LoRA is the EMA | https://raw.githubusercontent.com/ostris/ai-toolkit/main/jobs/process/BaseSDTrainProcess.py | WebFetch https://raw.githubusercontent.com/ostris/ai-toolkit/main/jobs/process/BaseSDTrainProcess.py | SUPPORTED | data: # always save params as ema; self.ema.eval() |
| 5 | e1 | musubi Self-Flow EMA is a stub raising NotImplementedError, Flux.2 only, ema_decay 0.999 | https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/flux_2_train_network_self_flow.py | WebFetch https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/flux_2_train_network_self_flow.py | SUPPORTED | data: raise NotImplementedError("Self-Flow EMA update — see PR #913 _update_ema_weights"); default=0.999 |
| 6 | e1 | sd-scripts doc: first-file weight beta^(n-1); 4 files at 0.9 gives 73%; down/up averaged separately | https://raw.githubusercontent.com/kohya-ss/sd-scripts/main/docs/lora_post_hoc_ema.md | WebFetch https://raw.githubusercontent.com/kohya-ss/sd-scripts/main/docs/lora_post_hoc_ema.md | SUPPORTED | data: with 4 files and --beta 0.9, 73% of the result is the oldest of the four checkpoints |
| 7 | e1 | Pre-training paper 2610.22945: constant-LR EMA FID-5K 9.2139 at 400k; no-EMA worse by 1.8-4.4; variability 7.16 vs 5.6e-3 | https://arxiv.org/html/2610.22945v1 | WebFetch https://arxiv.org/html/2610.22945v1 | PARTIAL | data: Constant LR + EMA scores FID-5K 9.2139; degradation approximately 1.8–4.4 points. Cosine-decay variability figures (7.4e-4, 1.2e-4) were not in the part returned |
| 8 | e1 | EDM2: optimal EMA length depends strongly on guidance; shorter at higher LR; ~13% optimum; LR and capacity remarks anecdotal | https://ar5iv.labs.arxiv.org/html/2312.02696 | WebFetch https://ar5iv.labs.arxiv.org/html/2312.02696 | SUPPORTED | data: the optimal EMA length depends very strongly on the guidance strength |
| 9 | e1 | ai-toolkit example config: ema_decay 0.99, comment "smooth out learning, but could slow it down", 2000 steps, lr 1e-4 | https://raw.githubusercontent.com/ostris/ai-toolkit/main/config/examples/train_lora_flux_24gb.yaml | WebFetch https://raw.githubusercontent.com/ostris/ai-toolkit/main/config/examples/train_lora_flux_24gb.yaml | PARTIAL | data: ema will smooth out learning, but could slow it down. Recommended to leave on. The lane omits the last sentence |
| 10 | e2 | ai-toolkit style idx = (1 - u**3) * num_train_timesteps; content idx = u**3 * N; remapped and clamped | https://raw.githubusercontent.com/ostris/ai-toolkit/main/jobs/process/BaseSDTrainProcess.py | WebFetch https://raw.githubusercontent.com/ostris/ai-toolkit/main/jobs/process/BaseSDTrainProcess.py | SUPPORTED | data: for style, it is best to favor later timesteps; (1 - orig_timesteps ** 3) * num_train_timesteps |
| 11 | e2 | Scheduler index 0 is the noisiest step (linspace(1000,1), descending) so style = low noise under linear | https://raw.githubusercontent.com/ostris/ai-toolkit/main/toolkit/samplers/custom_flowmatch_sampler.py | WebFetch https://raw.githubusercontent.com/ostris/ai-toolkit/main/toolkit/samplers/custom_flowmatch_sampler.py | SUPPORTED | data: timesteps = torch.linspace(1000, 1, num_timesteps); descending. Direction under sigmoid type not checked |
| 12 | e2 | musubi ideogram4_shift: std 1.5, mean = base 0 + 0.5*ln(pixels/512^2), clamp bounds | https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/training/timesteps.py | WebFetch https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/training/timesteps.py | SUPPORTED | data: mean = base_mean + 0.5 * math.log(image_pixels / (512 * 512)); std default 1.5 |
| 13 | e2 | sigmoid_scale and discrete_flow_shift ignored for ideogram4_shift; logsnr uses logit_mean/std only | https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/training/trainer_base.py | WebFetch https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/src/musubi_tuner/training/trainer_base.py | SUPPORTED | data: ideogram4_shift uses none of the four args; logsnr: t = torch.sigmoid(-logsnr / 2) |
| 14 | e2 | Style-Friendly: style set at early (high-noise) steps; FLUX mu -6, sigma 3; DINO 0.373 to 0.478; sigma 2 gives 0.461 | https://arxiv.org/html/2411.14793v3 | WebFetch https://arxiv.org/html/2411.14793v3 | SUPPORTED | data: styles are predominantly determined at early denoising steps, corresponding to intervals with higher noise levels |
| 15 | e2 | T-LoRA: 800-1000 overfits fast (poses/backgrounds) yet needed for shape; 0-500 best text alignment, loses shape/detail | https://arxiv.org/html/2507.05964 | WebFetch https://arxiv.org/html/2507.05964 | SUPPORTED | data: rapid overfitting, causing memorization of poses and backgrounds |

## Axis scores
The criteria in the brief name no mandatory flag per axis; all axes are treated as mandatory.
| Axis | Mandatory | Score | Evidence |
|---|---|---|---|
| Sourced, dated claims | yes | 2 | 15 of 15 sampled claims traced to an opened source; every Sources entry carries a date; 13 SUPPORTED. |
| Primary over secondary, grades E3-E5/G | yes | 2 | Code claims cite raw GitHub files and papers. Grades are applied and "calc"/"G" are separated from shown results. Secondhand items (SPAST, CRAFT-LoRA, LCSC) are labelled as such, though not sampled. |
| Evidence on diffusion/flow LoRAs, not LLMs | yes | 2 | Style-Friendly (FLUX LoRA) and T-LoRA (SDXL) are on-topic. The lane marks pre-training EMA papers (#7, #8) as G and says no diffusion-LoRA EMA outcome was found. |
| Outcome shown, not just config | yes | 2 | Outcome numbers are separated from config claims. The Style-Friendly DINO numbers (#14) match the paper. Config-only claims such as the ai-toolkit 0.99 (#9) are graded E5. #9 is PARTIAL because the lane drops the "Recommended to leave on" half of the comment. |
| Applicable to musubi + Ideogram 4 | yes | 2 | musubi script semantics (#1, #2, #5) and the ideogram4_shift and flag-ignoring claims (#12, #13) are confirmed in code. |

## Gate
PASS. No security defect was found and every axis scored 2.

## Suggested follow-ups
- e1 #7: the cosine-decay variability figures (7.4e-4, 1.2e-4) and the EMA gain after decay were not in the part of the paper read. They carry the "EMA mostly matters when LR is constant" argument, so re-check them in the later part of the paper.
- e1 #9: restore the omitted "Recommended to leave on" half of the ai-toolkit comment.
- e2 #11: direction under `sigmoid` timestep_type (the ai-toolkit default) and the last 43k characters of BaseSDTrainProcess.py were not read by the lane or by me. Style = low noise is confirmed only for `linear`.
- e2 SPAST, CRAFT-LoRA and SimpleTuner claims were not in the sample. SPAST is marked secondhand by the lane.
- e1 sigma_rel crash is derived from the code, not run. At exactly sigma_rel = 0.2887 the cubic has a root at 0, so the boundary statement is borderline. Running it once would settle this.
