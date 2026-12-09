---
lane: w4-writeups-forums
run: 2026-12-08-ideogram4-lora-community-findings
date: 2026-12-08
sources: 11
confidence: well-supported
---
# w4 — Write-ups, articles and forum threads on training Ideogram 4 LoRAs

## TL;DR
- The public write-up record is thin. Two usable Ideogram 4 training guides exist (a Substack ai-toolkit guide, 2026-06-11, and a RunComfy ai-toolkit page, undated). Neither reports measured results, loss curves or style-binding failures. Confidence: well-supported (absence in what I could reach, not proof of absence).
- Reddit was unreachable (fetch tool refuses old.reddit.com and www.reddit.com; web search returned no Reddit hits). The Reddit part of the scope is therefore NOT covered. See Could not verify.
- The only settings found: 1e-4, AdamW8bit, batch 1, rank 16/16 (Substack) or 32/32 (RunComfy), 1500-3000 steps for style, 30-100 images. All E4/E5 and all LR 1e-4 — none tests the 2e-4 to 4e-4 range r07 is probing. New.
- Both guides say overtrained checkpoints (about step 1000-1750 in the Substack guide) are the fix for mutated text and over-strong looks. That is "stop earlier", the opposite direction to our weak-style problem. New / partly contradicts our weak-style situation. E4.
- Trigger advice conflicts between the two guides. Substack: the trigger is injected by config, keep it out of the caption text, and keep style vocabulary identical across all files. RunComfy: put the trigger in every caption, kept separate from the subject. Neither has evidence. E5.
- "Keep style vocabulary identical across files" (Substack) agrees with our finding that a fixed style phrase binds, but is stated without evidence (E5). It says nothing about terse vs full captions or leakage.
- No write-up found on style failing to bind, isolated-checkpoint spikes, fading, unconditional-DiT or text-encoder training. Only the unconditional-LoRA repo from the ai-toolkit author exists (E5 for our purposes; w1/w3 territory).
- Nothing found on ComfyUI-vs-reference divergences; HN and HF discussions mention only a safety-filter false-positive on plain prompts and "overcooked" ComfyUI default CFG. Flagged to w2.

## Findings

### 1. Reported settings and outcomes (deliverable 1)
| Source (tier, retrieved 2026-12-08) | Date | LR | Steps | Rank/alpha | Optimiser | Scheduler | Res | Batch | Dataset | Result | Missing |
|---|---|---|---|---|---|---|---|---|---|---|---|
| https://estylon.substack.com/p/training-an-ideogram-4-style-lora (secondary, guide) | 2026-06-11 | 1e-4 | 2500 (ckpt every 250) | 16/16; 32/32 suggested for complex styles | adamw8bit, wd 1e-4 | flowmatch noise scheduler, linear timestep; no LR scheduler named; EMA 0.99 | 1024 train (512/768/1024 buckets optional) | 1, grad accum 1 | 30-60 recommended | None quantitative. Reports about 17 GB VRAM on 24 GB; about 1000 steps per 1.5-2 h on a 4090 | LR schedule, any measured outcome, the dataset actually used |
| https://www.runcomfy.com/trainer/ai-toolkit/ideogram4-lora-training (secondary, vendor guide) | undated | 1e-4 | 800-1500 subject; 1500-3000 style/product | 32/32 first run; 16-32 character | AdamW8Bit | timestep linear; LR schedule not stated | buckets 512/768/1024; 1024 for text/detail | 1 | 30-100 style; 15-40 subject | None; advice only | date, LR schedule, any result |
| https://batmanosama.kit.com/9fee60068c (community, gated landing page) | undated | not stated | 3000 | 64/64 | not stated | not stated | not stated | not stated | not stated | cites an RTX 3090 run of about 14 h; no result | almost everything (full guide behind email signup) |
| https://github.com/3xela/ideogram-lora (secondary, third-party starter trainer README) | undated | 2e-4 | 500 (ckpt every 100) | 16/8, `attention_mlp` targets | not stated | not stated | 512 (demo default); 768/1024 "not validated" | not stated | demo | no result stated; recommends comparing base vs LoRA across checkpoints to see where style takes hold | all outcomes |
| https://www.mindstudio.ai/blog/ideogram-4-open-weight-image-model-fine-tune (secondary, generic) | undated | none | none | "16-64" | none | none | none | none | 20-100 | none; text is generic LoRA advice, no Ideogram-specific content, sample code uses a repo name it does not confirm | all |

Grades and relation to our E2 results:
- 1e-4 as the working LR in both ai-toolkit guides: E4 (Substack, a worked example config but no stated result) / E5 (RunComfy, advice). Relation: agrees that 1e-4 is the stock value; our E2 says 1e-4 gives weak style on transfer subjects, and neither guide reports transfer-subject testing, so they neither support nor refute it. New.
- Step counts 1500-3000 for style (RunComfy, E5) and 2500 (Substack, E4 config): r07 at 3000 steps sits at the top of this range. Agrees (range); no evidence on outcome.
- rank 32 as the "first run" value (RunComfy, E5): agrees with our rank 32; rank 64 (kit.com page, E5, no result) is new and is the only higher-rank datum.
- LR above 1e-4: only the starter-trainer demo's 2e-4 at 500 steps, no outcome. No outside evidence at all for 4e-4. New gap, not a contradiction.
- Constant vs cosine: no write-up states an LR schedule. Our "cosine settles into plain" has no outside counterpart here.
- Substack guide enables EMA decay 0.99. Our run uses none stated; an EMA could smooth away an isolated spike and the guide gives no evidence for it either way. New, E4 (config only).

### 2. Captioning and trigger advice (deliverable 2)
- JSON captions are the right format: Substack (E5, argues that flat tag captions give weak or mutated text, drifting composition and near-duplicate-only LoRAs; no experiment shown), starter-trainer README (E5, "trained on structured JSON captions"), RunComfy and kit.com (E5, implied). Agrees with our use of JSON. No source tests JSON vs plain.
- Schema structure recommended by the Substack guide: high-level description, a style block (aesthetics, lighting, render type, medium, palette), compositional breakdown with bounding boxes. Agrees with ours. E5.
- Style vocabulary kept identical across all files (Substack): this means the style fields are fixed, not per-image. E5, no evidence. Agrees in direction with our "fixed phrase binds", but our E2 is the only evidence.
- Trigger placement: Substack says the trigger is injected by config and captions stay purely descriptive; trigger example is a multi-word phrase, not a single token (E5). RunComfy says include the trigger in every caption, kept separate from the subject, order trigger/subject/text/layout/style/lighting/background/medium (E5). Neither says where inside a JSON caption. The two disagree on whether the caption text carries the trigger (the Substack config injects a prefix; our CLAUDE.md-level finding is that bare prefixes are wrong for Ideogram, but that is a w1/w3 question). Relation: contradicts our "bare trigger word carries nothing" only if the Substack injection is a prefix, which the page does not show. Treat as unresolved.
- Full vs terse captions: neither guide addresses it. Both advise detailed content descriptions, with caption text transcribed exactly. Substack says make captions "more general" when the LoRA only works on near-duplicates — weakly consistent with our leakage finding (full captions leak style into promptless output). E5.
- Caption dropout 0.05 (Substack, config only, E4).
- Transcribe on-image text exactly; if captions ignore text, the LoRA garbles it (Substack, RunComfy; E5). New, not relevant to a text-free painted set.

### 3. Binding failures, spikes, fading, fixes (deliverable 3)
- No report found of: style not binding to a trigger, an isolated strong checkpoint with plain neighbours, or style fading with more training. Absence in reachable sources only (Reddit not reachable).
- Closest: Substack troubleshooting (E5, no data): overtraining → revert to a checkpoint between 1000 and 1750 steps; "works only on near-duplicates" → add diversity, fewer steps, more general captions; flat lighting → make lighting descriptions consistent. RunComfy (E5): "changes the whole look too much" → earlier checkpoint, lower rank, cleaner captions; stop at the checkpoint where the trigger works. These address too-strong style, not weak style. Contradicts nothing; irrelevant to our weak-style symptom except as a hint that checkpoint selection matters.
- starter-trainer README (E5) advises evaluating base vs LoRA at every 100 steps to find where the style takes hold. Weakly agrees with our spike observation that checkpoint-by-checkpoint testing is needed.
- Unconditional DiT / text encoder: the Substack guide freezes the text encoder to protect text rendering (E5). An unconditional-pass LoRA exists from the ai-toolkit author (https://huggingface.co/chfm/ideogram_4_unconditional_lora, a duplicate of an ostris repo; secondary): it replaces the unconditional model for sampling in ai-toolkit, initialised from the conditional/unconditional weight difference and then student-teacher tuned; the card says the full unconditional model likely gives better results and gives no hyperparameters or results. Not evidence about LoRA training outcomes; w1/w3 territory.
- HF base-model discussion on BF16 (https://huggingface.co/ideogram-ai/ideogram-4-fp8/discussions/4; community, reported 2026): users report "significant quality loss" with FP8 vs BF16 and want BF16; BF16 weights not released per commenters (unverified); one commenter speculates the model was trained FP8-only. E5. Possibly relevant to why style binds weakly on an FP8 base, but no evidence.

### 4. Inference divergences / safety cards (deliverable 4; w2's territory, one line each)
- Safety-filter false positives on ordinary plain prompts: HF discussions #3 ("a cat"), #5, #15, #23 ("red apple") titles in https://huggingface.co/ideogram-ai/ideogram-4-fp8/discussions (community, titles only, contents not opened); the HN thread (https://hn.svelte.dev/item/48385829, community) has a maintainer saying natural-language prompts can trigger the filter incorrectly and a future checkpoint will address it; the starter-trainer README says plain text can yield a gray "Image blocked by safety filter" placeholder. E5/E4. Agrees with our safety-card observation. Flag w2.
- HN: a benchmarker says the default ComfyUI workflow produced "overcooked" images from high CFG, fixed by adjusting the workflow (E5, one commenter). Possibly related to our CFG 1 finding; flag w2.
- No report of ComfyUI's last-layer tap, first-sigma, VAE BN stats, or LoRA merge-vs-bypass differences in any source reached.

## Implications (ranked)
1. Outside write-ups give no evidence for choosing r08's LR or schedule: all stated LRs are 1e-4, with 1e-4 as an untested default. r07 (4e-4) is outside every public datum; do not expect to borrow a result. Wrong if Reddit threads (not reachable) hold higher-LR reports.
2. The only transferable levers are checkpoint selection and EMA: both guides rely on picking an intermediate checkpoint, and the Substack config uses EMA 0.99. An r08 that saves frequently (every 250 or less) and evaluates every checkpoint on transfer subjects matches this, and fits our isolated-spike observation. Wrong if EMA's effect on spikes is negligible (untested).
3. The trigger conflict (inject vs in-caption) is unsettled outside. Keep ours: a fixed phrase in the style fields; the evidence that terse binds and full leaks is ours alone.
4. Rank 64 (one gated page, no result) is the only outside higher-rank datum; if r07 is still weak, rank is the lever with any outside hint, E5 only.
5. Treat all outside "overtraining" advice as irrelevant until style binds; our symptom is the opposite.

## Could not verify
- Reddit r/StableDiffusion and r/comfyui threads: both old.reddit.com and www.reddit.com refused by the fetch tool; two web searches (standard and extended) returned zero Reddit results. Whole Reddit scope uncovered.
- Civitai articles: one search returned only a generic non-Ideogram LoRA article (civitai.com/articles/32226, not opened) and no Ideogram 4 training article.
- HF discussions #3, #5, #15, #23 contents (titles only); discussions on other base repos (BF16 etc.) not enumerated.
- kit.com guide full content (gated email wall) and its date.
- Substack comment replies (author's answer to the 96 GB question not present in the fetched text).
- HN Algolia search (2026-12-08) returned no hit on training a LoRA for Ideogram 4; the thread page itself had none.

## Open questions
- Does any Reddit or Discord thread report weak style at 1e-4 on Ideogram 4 and a fix? Would need a route to Reddit (host-side fetch or operator-pasted threads).
- Are EMA or intermediate-checkpoint averaging reported to stabilise isolated spikes on this model? Check ai-toolkit GitHub issues (w1).
- Does the Substack injected trigger go as a prefix of a JSON caption? Needs the ai-toolkit Ideogram 4 dataloader code (w1).

## Sources
- https://estylon.substack.com/p/training-an-ideogram-4-style-lora · secondary · 2026-12-08 · settings, caption/trigger advice, troubleshooting
- https://www.runcomfy.com/trainer/ai-toolkit/ideogram4-lora-training · secondary (vendor) · 2026-12-08 · settings, trigger advice, troubleshooting
- https://www.mindstudio.ai/blog/ideogram-4-open-weight-image-model-fine-tune · secondary · 2026-12-08 · confirmed generic
- https://batmanosama.kit.com/9fee60068c · community · 2026-12-08 · rank 64 / 3000 steps datum
- https://github.com/3xela/ideogram-lora · secondary · 2026-12-08 · demo settings, JSON advice, safety placeholder
- https://hn.svelte.dev/item/48385829 · community · 2026-12-08 · safety filter, ComfyUI CFG comment
- https://hn.algolia.com/api/v1/search?query=ideogram%204%20lora · community · 2026-12-08 · no training hits
- https://huggingface.co/ideogram-ai/ideogram-4-fp8/discussions · community · 2026-12-08 · titles, safety-filter threads
- https://huggingface.co/ideogram-ai/ideogram-4-fp8/discussions/4 · community · 2026-12-08 · FP8 vs BF16 quality
- https://huggingface.co/ideogram-ai/ideogram-4-fp8/discussions/20 · community · 2026-12-08 · licence only, no training content
- https://huggingface.co/chfm/ideogram_4_unconditional_lora · secondary · 2026-12-08 · unconditional-pass LoRA description
