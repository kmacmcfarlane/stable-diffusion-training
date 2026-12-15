---
lane: i3
run: 2026-12-15-ideogram-4-6
date: 2026-12-15
sources: 14
confidence: well-supported
---
# Ideogram 4.6 Dev: customisation workflows and community experience

Grades: E3 checkable, E4 reported by a named source, E5 opinion, G guess/inference. All retrievals 2026-12-15. The model is days old (ComfyUI support merged about 2026-12-09), so everything here is early. No Reddit or Civitai thread could be opened; community evidence is blogs, an issue tracker and wikis.

## TL;DR
- Edit is the headline feature: one sentence, one change, optional multiple ordered reference images, ending in a Snapback node that copies back every pixel changed by less than a threshold. Official defaults: change_threshold 15, blur 8, feather 60, shade match on. [E3, ComfyUI docs]
- 4.6 Dev is a no-CFG, 12-step model with a single DiT. Ideogram 4 has two DiTs with asymmetric CFG (kb note). An Ideogram 4 LoRA, including v0.3, should be assumed incompatible until tested. Replicate's 4.6 LoRA page says "Don't assume a 4.0 adapter will work." No direct test was found. [E4 + G]
- No 4.6 style LoRA was found on Hugging Face or Civitai. The only community 4.6 LoRA is TurboTime, a 4-step speed LoRA transferred from Ideogram 4 without retraining. Ideogram's repo ships a Diffusers DreamBooth recipe for t2i and image-to-image LoRAs (rank 256, LR 1e-5, 2500 steps suggested). [E4/E3]
- Best measured edit evidence (helpfultiger, RTX 3090): 82-99% of pixels unchanged on single edits, against 36-81% for Qwen Image 2.1. Qwen Image Edit 2511 holds up better over repeated edits and can relight, which 4.6 cannot. [E4, one blog]
- Style transfer from a reference image is untested by anyone I could find. One measured test (lilting.ch) found a "redraw in a new illustration style" request barely changed the art style, and snapback made output 98.4% identical to the source. [E4, one source]
- Int8 edits ignore the reference on at least one setup (16 GB Blackwell card, open ComfyUI issue #18357). Another reviewer on a 4090 could not reproduce it. Workaround reported: bf16 for edits. [E4]
- Text editing is partly supported (the model card lists "revising lettering"), but one measured test broke down on text and background edits (see 1.5). [E4]
- Hosted-only caveat: the headline leaderboard score (1818) is for the hosted Precise Edit mode, which the open weights do not include. [E3, Ideogram page + blogs]

## Findings

### 1. Editing capabilities and limits

1.1 **Workflow shape.** The official edit template feeds the source image to three places: the reference latent encoder, the rewriter (magic prompt, Qwen3-VL-8B plus a 0.8 GB LoRA) and the Snapback node. Multiple references go in the same order to Magic Prompt `images` (edited image first) and Set Reference Multi Latent. Snapback `reference` takes the edited image only. If the reference latent node has no VAE connected, references are silently ignored. Images should be resized to a 32 px grid. [E3, docs.comfy.org/tutorials/image/ideogram/ideogram-4-6, primary]

1.2 **Model limits.** 9.3B parameters, 12 steps, no CFG; outputs up to 4096x4096 total; each reference side 256-8192 px, aspect up to 6:1; at most 20,480 reference tokens shared across all references (so more or larger references cost capacity per image). Prompts refer to references by position ("image 1"). [E3, https://huggingface.co/ideogram-ai/Ideogram-4.6-Dev; https://ideogram.ai/models/4.6-dev/ (primary)]. Note a discrepancy: the HF card says sizes in multiples of 32 for references, the Ideogram page says 16 for outputs; both can hold (reference vs output).

1.3 **Typical settings.** Official: sampler euler, 12 steps, mu 1.25, std 2.25, alpha 0.25, 2:3 at 2 MP default, rewriter on. Snapback 15/8/60 with shade match. Scheduler node defaults (steps 20, mu 0, std 1.75, alpha 0.5) do not match 4.6 on a hand-built graph. [E3 docs; E4 comfyui-wiki.com/en/news/2026-12-09-ideogram-4-6-dev (secondary)]. helpfultiger uses 8 steps for drafts and says 12 is enough. [E4]

1.4 **Edit-prompt discipline.** Describe only the change, say what must not move, one change per run; multi-change edits are less reliable. [E3 docs]. The magic prompt helps short prompts and edits but hurts long detailed ones, adds ~20 s, sometimes injects styling or unrequested text ("COFFEE & BAKERY", "EST. 1962" in one test). Its seed is fixed at 42 in the template per helpfultiger, so same seed does not mean varied rewrites. Turning it off makes sampling literal. [E4 helpfultiger.com/ideogram-4-6-dev-review; computingforgeeks.com/run-ideogram-4-6-dev-locally]

1.5 **Preservation numbers (measured, small samples).**
- helpfultiger (RTX 3090, ComfyUI): six chained edits on a mug photo, window and wall 100% unchanged; four single edits left 82-99% unchanged vs 36-81% for Qwen Image 2.1; Snapback lifted other models' scores 7-26 points but 4.6 still led. Qwen Image Edit 2511 beats 4.6 on repeated edits and whole-scene relighting. Author rates 4.6 4.5/5 for editing. [E4, one author, unclear how "unchanged" is thresholded]
- lilting.ch (Apple silicon, official script, not ComfyUI): five sequential edits on an anime character; turns 1-3 kept 90.4/95.5/95.7% of pixels identical; background swap dropped to 6.9%; the text edit reached 57.0% and changed areas outside the text; pink text overlapped the head and hair. Both magic-prompt i2i runs lost a small hair feature that the no-magic runs kept. ~395-405 s per turn at 832x1216. [E4, one author, different pipeline]
- Reading: local, one-object edits preserve well; whole-image changes (background, relight, grade) and text placement are where it frays. Snapback does not guarantee it (lilting turn 5). [G, synthesis of two E4s]

1.6 **Identity and faces.** Ideogram's demo of 15 edits over 16 steps without face or framing drift is a vendor claim relayed by comfyui-wiki [E4, secondhand]. The buildfastwithai review notes the hosted leaderboard used human-rated facial similarity but did not test locally and says demo images "don't establish a success rate" for your photos [E4]. Measured local face evidence: lilting.ch found the face did not become rounder (unlike a different model in its test) [E4]. No local face-identity measurement was found. Evidence for "Snapback keeps faces" is therefore mechanism-based: pixels that move less than the threshold return to the original (docs say this protects skin and hair) [E3 mechanism, no outcome data].

1.7 **Snapback side effects.** Helpful for local edits (text, removals, expressions). Bypass it for whole-image changes such as B&W or colour grades, where it can copy the wrong areas back (helpfultiger). buildfastwithai says it can partly undo a subtle whole-image restyle; the local pipeline has a `--no-snapback` flag. lilting measured the effect: with snapback on and magic prompt off, output matched source in 98.4% of pixels; with it off, mean differences were only 2.3-4.4 levels. [E4 x3]. Implication: Snapback is a preservation tool and works against restyling.

1.8 **No denoise control.** lilting says the official code has no denoise/strength control, so the operator's 0.4-0.8 img2img habit has no direct equivalent in the official edit path. [E4, one source on the official script; not checked in the ComfyUI template, where an ordinary sampler might expose it. G]

1.9 **Failure modes reported.**
- Weak edit result: on both cards in computingforgeeks, the int8 edit kept the portrait but painted a red patch in the corner instead of recolouring the turtleneck. [E4]
- Int8 edit ignores references (issue #18357, RTX 5060 Ti 16 GB, ComfyUI master 0.48.0): output is unrelated fresh t2i; bf16 works (~35 s per 1024 edit with offload); no maintainer reply captured. Not reproduced by computingforgeeks. [E4, https://github.com/comfyanonymous/ComfyUI/issues/18357, primary for the report]
- Exact brand colours, true black (comes out charcoal), bright yellow (mustard); hex codes can print as visible text; transparent background yields a fake checkerboard; overlapping bboxes broke layout in the Prompt Builder KJ node (helpfultiger). [E4]
- Text: neither 4.6 nor FLUX Klein spelled a long shell command correctly (computingforgeeks); helpfultiger found all compared models spelled text correctly and 4.6 followed layout most literally. These conflict by prompt difficulty (short display text vs a long literal string). [E4]
- No safety filter in 4.6 per helpfultiger (Ideogram 4.0 blocked 1 of 14 test prompts, 4.6 none). This matters for the operator because the kb notes "blocked by safety filter" cards on Ideogram 4. [E4, one source]

### 2. Style customisation without training

2.1 Ideogram's pitch lists restyling products, material swaps and recolouring, and says one can combine "a subject, product, or style from several images". [E3 claim, HF model card]. No evidence of outcome quality for painterly or visionary styles was found.
2.2 The one measured restyle test (lilting.ch) failed to change the art style when prompted to redraw in a new style (see 1.7). It used an anime source and a magic-prompt-rewritten instruction, so it is weak evidence about reference-driven style transfer, but it is the only data. [E4]
2.3 buildfastwithai advises giving each reference a role (subject vs lighting/palette), warns that fine detail is lost when references are resized and gives no measured style results. [E4, advice not data]
2.4 The official Ideogram page lists a creator post on "style transfer with Ideogram 4.6" but I could not open it. [E4, not verified]
2.5 Conclusion: reference conditioning is an edit mechanism (it reproduces the reference's content faithfully) and there is no independent evidence that it carries a distinctive brushwork or palette to a new subject. [G; absence of evidence, not evidence of absence]

### 3. LoRAs on 4.6

3.1 **Ideogram 4 LoRAs on 4.6.** Not documented anywhere I found. Replicate's 4.6 community-LoRA page: "Don't assume a 4.0 adapter will work", use an adapter trained for 4.6; it removes the 4.0 inputs `negative_prompt` and `unconditional_model`. [E3, replicate.com/replicate/ideogram-v4.6-community-lora/readme, primary for the hosted runner]. The kb note says Ideogram 4 has a conditional and an unconditional DiT, and musubi LoRAs touch the conditional DiT only; 4.6 reportedly runs one pass with no CFG (BasicGuider). Whether the layer names and shapes match is i1's question; if 4.6 is a different set of weights, a v0.3 adapter is a poor bet even when it loads. [G]
3.2 **Mismatch evidence by analogy:** TurboTime for 4.6 is described as the Ideogram 4 turbo LoRA "transferred onto 4.6 Dev without additional training" by a community member, with a 4.6 premerge of only 204 of 461 tensors verified. That shows some form of transfer is possible, but the method is unspecified, the page says its 2-step claims are not reproduced and one edit comparison showed no clear advantage. It is a community wiki, not official. [E4, comfyui-wiki.com/en/news/2026-12-11-ideogram-4-6-turbotime]. Don't read this as "Ideogram 4 style LoRAs transfer". [G]
3.3 **4.6 LoRAs that exist.** TurboTime (4-step; at LoRA strength 1.0 on the int8 transformer, between UNETLoader and BasicGuider; 4 steps recommended, 2 drifts on edits and degrades typography; stacking with other LoRAs not stated). The magic-prompt LoRA applies to the text encoder only (strength_model 0, strength_clip 1 per computingforgeeks) and is not a style LoRA. No 4.6 style LoRA or edit-style LoRA was found on HF or Civitai in two searches. A yarn-art LoRA on Ideogram's page is a DreamBooth example; the HF repos I found (linoyts/ideogram4-yarn-art-*) are labelled for Ideogram 4 (SDNQ FP8), not 4.6, so I do not count it as a 4.6 style LoRA. [E4]
3.4 **Training for 4.6.** Official repo has `examples/lora_training` (Diffusers DreamBooth, t2i and i2i); Ideogram's page suggests rank 256, LR 1e-5, 2500 steps as a starting recipe. [E3, ideogram.ai/models/4.6-dev, HF card]. This is far from the kb's Ideogram 4 musubi settings (rank 32, 1e-4). Whether musubi-tuner supports 4.6 is i2's lane. fal's trainer and the hosted route are 4.0 only. [E4]
3.5 **LoRA plus edit.** Replicate's runner says an image LoRA can be applied to an edit and takes multiple adapters with per-adapter scales. [E3 for the hosted runner, not tested locally]. No local report of a style LoRA applied during edit was found. Locally, in ComfyUI the LoRA would sit between loader and guider as for TurboTime (E4); whether a LoRA trained on t2i also behaves in the reference-latent edit path is untested. [G]
3.6 **The operator's concerns, unsupported either way:** I found no data on identity drift, title damage or bright-scene blow-out of a style LoRA on 4.6. The overfit concern applies the same way: the ai-toolkit guide in the kb notes late checkpoints damage text and layout (E5).

### 4. Community reception (weighted)

Credibility ranking: (a) helpfultiger (3090, numeric unchanged-pixel comparisons, but one author), lilting.ch (full per-turn numbers and a patched script), computingforgeeks (4090 and 8 GB card timings, explicit measured vs claimed) are the detailed, reproducible-style posts; (b) issue #18357 is a detailed single report; (c) buildfastwithai, i-scoop, grainzilla, aipclab are reviews that explicitly did not test or relay vendor material; (d) a "54 edit types on Reddit" result, found only secondhand via AGI Hunt via i-scoop, says 4.6 Dev is about as capable as Qwen Image 2.1 at editing, with more realistic texture but slower. i-scoop calls it a reason to test, not a verdict. I could not open the original thread. [E4, secondhand]

4.1 **Quality vs Ideogram 4:** no head-to-head found (lilting, computingforgeeks, buildfastwithai all state they did not compare). helpfultiger: for plain t2i, other open models caught up and Ideogram is among the slower ones; strong on film looks, hands, full-body figures, art styles and spelling. [E4, one source]. Layout: followed more literally than rivals (same). Ideogram 4 vs 4.6 on art styles: unknown.
4.2 **Speed (measured):**
- RTX 4090, ComfyUI 0.48.0: int8 1 MP t2i 3.5 s (~17.9 GB peak), 4 MP 17.9 s; bf16 DiT 7.3-7.6 s with the card full; with magic prompt 20.6-22.1 s; 1 MP edit 16.1 s including load (18.0 GB peak) int8, 25.8 s bf16. [E4 computingforgeeks]
- RTX 3090: 22.9 s at 2 MP, 57 s at 4 MP, int8 about 2.4x faster than bf16 with no visible loss (helpfultiger); the author of computingforgeeks says int8 and bf16 were nearly identical for the same seed. [E4]
- 8 GB card int8 1 MP: 11 s peak 7.2 GB (with system RAM streaming; magic prompt took 524-609 s). Apple silicon, 832x1216: ~400 s per edit. [E4]
- Compare with the kb's Ideogram 4 inference: ~14.5 s per 1024 image at 20 steps on a 96 GB card (with 31-40 GB peak). 4.6 on a 4090 is ~3.5 s at int8. The comparison mixes cards. [G]
4.3 **VRAM:** official int8 set fits 24 GB; bf16 suits 80 GB per the doc page but measured 4090 bf16 DiT ran at 23.6 GB with a slowdown. [E3 + E4]
4.4 **Common complaints:** the gated download; seeds not reproducible when magic prompt is on; text errors on long literals; colour fidelity; fake transparency; charcoal vs black; whole-scene relight; slow on weak hardware; non-commercial licence with a revenue test (under US$1M for commercial use, per HF card; hosting needs a separate deal). The Silmas-Labs ComfyUI-Ideogram46 custom nodes and GGUF variants exist as alternates (not tested). [E4/E3]

### 5. Workflow suggestions for this operator

Each has a grade for evidence, and what would falsify it.

A. **Fix title text with edit (keep Snapback on).** Evidence: official guidance on revising lettering [E3 claim]; one measured test where a text edit changed unrelated areas and misplaced text [E4, lilting]; helpfultiger says keep Snapback on for text edits [E4]. Grade E4 mixed. Best bet: try on a copy, quote the string, state its position, one change per run, and compare against the operator's usual inpaint fix. Also compose text in 4.6 at the start rather than repairing. A falsifying result: the operator's keepers repeatedly lose small details.
B. **Preserve faces by Snapback.** Mechanism clear [E3], local outcome numbers weak [E4: 82-99% unchanged on non-face single edits]. Grade E4 for pixel-preservation and G for identity. Risk: Snapback also blocks restyling (1.7).
C. **Restyle with the Qwen-Image fine-tune and use 4.6 for composition and local fixes (keep the current split).** Evidence: 4.6 failed to restyle in the one test; 4.6 has no denoise control in the official code; Qwen Image Edit 2511 is judged better for relighting and repeated edits. Grade G/E4. This is the lowest-risk option.
D. **Compose in 4.6 then restyle with an Ideogram 4 v0.3 LoRA through 4.6 edit.** No evidence; LoRA likely incompatible (3.1); snapback would pull pixels back to the source and weaken style (1.7); bypass or set a higher threshold. Grade G. Would need: a 4.6 trained style LoRA, or a test that v0.3 loads and changes outputs.
E. **Reference-image style transfer instead of a LoRA.** No outcome evidence for painterly or visionary styles (2.1-2.5). Cheap to test with a few of the operator's keepers as style reference and a differently composed subject; if it only copies content, it is not a LoRA replacement. Grade G.
F. **Bright scenes blown out at strength 1.0.** Not addressed for 4.6; recall that 4.6 has no CFG, so a LoRA's change is not multiplied by guidance as in Ideogram 4's asymmetric CFG (kb: LoRA effect is multiplied by guidance under true asymmetric CFG, an inference). That might make 4.6 LoRAs behave differently at strength 1.0, which is a hypothesis, not evidence. Grade G.
G. **Use int8 for t2i, bf16 for edits** until #18357 is resolved on your card. Grade E4. Cheap to check by an A/B on one image: does the edit keep the source?
H. **Use the Silmas-Labs custom nodes or TurboTime?** Not recommended before checking: TurboTime's own page says typography degrades at 2 steps and edit drift increases. Grade E4.

## Implications (ranked)
1. Do not plan on the v0.3 LoRA working on 4.6. Test once (load into the 4.6 graph, compare same prompt with and without), or plan to retrain with the Diffusers recipe or a 4.6-capable musubi. Wrong if the weights share layout; a single test settles it.
2. Edit and reference conditioning are complements, not a LoRA replacement, for style: no evidence they carry a distinctive style, one failed restyle test, and Snapback works against restyling.
3. Adopt 4.6 edit for local fixes (titles, small objects, expression) first, with Snapback on; keep the Qwen-Image fine-tune for restyle img2img.
4. Verify the int8 reference bug on the operator's own card before trusting any edit.
5. Wait for community style-LoRA and Reddit reports (the model is days old).

## Could not verify
- Any Reddit (r/StableDiffusion, r/comfyui) or Civitai thread: not returned by search or opened. The "54 edit types" test is known only via a summary relayed in i-scoop.
- Whether Ideogram 4 LoRAs load or work on 4.6: no direct test, no maintainer statement.
- Style-transfer quality from references: no tests found; the Ideogram page's "style transfer" creator post was not opened.
- The model card's mention of snapback (not in HF card text as fetched; documented in ComfyUI docs and the helpfultiger review).
- 4.6 vs Ideogram 4 quality, and comparisons with Flux Kontext (none found).
- Whether the official ComfyUI edit template exposes a denoise control (not checked in the workflow JSON).
- The BitPoet "Ideogram4-Inpaint-LoRA" (HF) targets "Ideogram4"; its model card was not readable, so its version and use is unknown.

## Open questions
- Does 4.6 share block layout and weights with Ideogram 4 (i1)? Does musubi-tuner support 4.6 (i2)?
- Does an Ideogram 4 LoRA load in the 4.6 ComfyUI graph and what happens to its effect with no CFG?
- Do 4.6 LoRAs trained with the Diffusers recipe apply during reference edits?
- Where to look next: Hugging Face model tree of ideogram-ai/Ideogram-4.6-dev ("adapters"), Civitai filter by base model, the ComfyUI repo issues, and r/StableDiffusion posts after 2026-12-09.

## Sources
- https://docs.comfy.org/tutorials/image/ideogram/ideogram-4-6 · primary · 2026-12-15 · workflows, settings, snapback, VRAM
- kb/notes/models/ideogram-4.md · repo kb · 2026-12-15 · Ideogram 4 baseline
- https://huggingface.co/ideogram-ai/Ideogram-4.6-Dev · primary · 2026-12-15 · model card, limits, licence
- https://ideogram.ai/models/4.6-dev/ · primary · 2026-12-15 · edit, references, LoRA recipe
- https://replicate.com/replicate/ideogram-v4.6-community-lora/readme · secondary (hosted runner docs) · 2026-12-15 · LoRA compatibility and edit with LoRA
- https://comfyui-wiki.com/en/news/2026-12-09-ideogram-4-6-dev · secondary · 2026-12-15 · speed, sizes
- https://comfyui-wiki.com/en/news/2026-12-11-ideogram-4-6-turbotime · secondary/community wiki · 2026-12-15 · TurboTime
- https://computingforgeeks.com/run-ideogram-4-6-dev-locally/ · secondary · 2026-12-15 · measured speed/VRAM, failures
- https://www.helpfultiger.com/ideogram-4-6-dev-review/ · secondary · 2026-12-15 · edit preservation vs Qwen/Klein
- https://lilting.ch/en/articles/ideogram-4-6-dev-m1-max-local/ · secondary · 2026-12-15 · sequential edit and restyle measurements
- https://www.buildfastwithai.com/blogs/ideogram-4-6-dev-review · secondary (no local tests) · 2026-12-15 · claims vs measured
- https://www.i-scoop.eu/ideogram-4-6-dev/ · secondary · 2026-12-15 · Reddit 54-edit test (secondhand), benchmark caveat
- https://aipclab.com/en/news-ideogram-4-6-dev · secondary · 2026-12-15 · benchmark caveat, snapback
- https://github.com/comfyanonymous/ComfyUI/issues/18357 · community/primary report · 2026-12-15 · int8 reference ignored
- https://huggingface.co/BitPoet/Ideogram4-Inpaint-LoRA/discussions · community · 2026-12-15 · unreadable card
