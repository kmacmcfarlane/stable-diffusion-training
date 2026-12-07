#!/usr/bin/env python3
"""Render an evaluation grid for one Ideogram 4 LoRA checkpoint (or the base model) with
musubi-tuner, loading the models once.

  python ideogram4_grid.py --musubi <musubi-tuner dir> --prompts prompts.json --out OUT_DIR \
      --dit ... --unconditional_dit ... --text_encoder ... --vae ... \
      [--lora LORA.safetensors] [--tag step-1000] [--seeds 1 2] [--presets V4_DEFAULT_20 CFG1_20]
      [--dry-run]

prompts.json: [{"name": "portrait-phrase", "caption": {<Ideogram 4 JSON caption>},
                "size": [height, width]}, ...]   (size optional, default 1024 1024)

Writes OUT_DIR/<tag>/<name>__s<seed>__<preset>.png and OUT_DIR/<tag>/grid.json. Existing
images are skipped, so an interrupted grid resumes.

Presets: musubi's named Ideogram 4 presets (guidance 7 for the main steps, 3 for the last
few), plus `CFG1_20`, registered here: the V4_DEFAULT_20 schedule with guidance 1.0 at every
step. In musubi's sampler the update is gw*pos + (1-gw)*neg, so gw = 1 is the conditional pass
alone: with a LoRA on the conditional DiT only, it shows the LoRA's effect without CFG
amplification (the overfit indicator).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--musubi", required=True, help="musubi-tuner checkout (its src/ is imported)")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dit", required=True)
    ap.add_argument("--unconditional_dit", required=True)
    ap.add_argument("--text_encoder", required=True)
    ap.add_argument("--vae", required=True)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--lora_multiplier", type=float, default=1.0)
    ap.add_argument("--tag", default=None, help="sub-directory name (default: base or the LoRA file stem)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--presets", nargs="+", default=["V4_DEFAULT_20", "CFG1_20"])
    ap.add_argument("--per-prompt-seeds", action="store_true",
                    help="derive each prompt's seeds from its name (seed + crc32(name) %% 100000), so one noise "
                         "pattern is not shared by every prompt of the same size")
    ap.add_argument("--attn_mode", default="torch")
    ap.add_argument("--dry-run", action="store_true", help="validate prompts and list the work, no GPU")
    a = ap.parse_args()

    sys.path.insert(0, str(Path(a.musubi) / "src"))
    from musubi_tuner.ideogram4 import ideogram4_utils
    from musubi_tuner.ideogram4.ideogram4_scheduler import SamplerParameters
    from musubi_tuner.ideogram4.sampler_configs import PRESETS

    base = PRESETS["V4_DEFAULT_20"]
    PRESETS["CFG1_20"] = SamplerParameters(num_steps=base.num_steps, guidance_schedule=(1.0,) * base.num_steps,
                                           mu=base.mu, std=base.std)
    for p in a.presets:
        if p not in PRESETS:
            raise SystemExit(f"unknown preset {p}; choices {sorted(PRESETS)}")

    prompts = json.loads(Path(a.prompts).read_text(encoding="utf-8"))
    texts = {}
    for p in prompts:
        t = json.dumps(p["caption"], separators=(",", ":"), ensure_ascii=False)
        ideogram4_utils.validate_prompt(t, warn_only=False)
        texts[p["name"]] = t
    import zlib

    def seed_for(name, s):
        return s + zlib.crc32(name.encode()) % 100000 if a.per_prompt_seeds else s

    tag = a.tag or (Path(a.lora).stem if a.lora else "base")
    out = Path(a.out) / tag
    jobs = [(p, s, pr) for p in prompts for s in a.seeds for pr in a.presets
            if not (out / f"{p['name']}__s{s}__{pr}.png").exists()]
    print(f"{tag}: {len(prompts)} prompts x {len(a.seeds)} seeds x {len(a.presets)} presets; {len(jobs)} to render")
    if a.dry_run or not jobs:
        return

    import torch
    from musubi_tuner.networks import lora_ideogram4
    from musubi_tuner.utils.lora_utils import attach_lora_weights
    from musubi_tuner.utils.device_utils import clean_memory_on_device

    device, dtype = torch.device("cuda"), torch.bfloat16
    tok = ideogram4_utils.load_ideogram4_tokenizer()
    te = ideogram4_utils.load_ideogram4_text_encoder(a.text_encoder, device=device, dtype=dtype)
    feats = {n: ideogram4_utils.encode_prompt_to_features(tok, te, t, device) for n, t in texts.items()}
    del tok, te
    clean_memory_on_device(device)
    cond = ideogram4_utils.load_ideogram4_transformer(a.dit, device=device, dtype=dtype,
                                                      expected_model_type=ideogram4_utils.IDEOGRAM4_COND_MODEL_TYPE,
                                                      attn_mode=a.attn_mode)
    if a.lora:
        attach_lora_weights(lora_ideogram4, cond, [a.lora], [a.lora_multiplier], None, None, device)
    uncond = ideogram4_utils.load_ideogram4_transformer(a.unconditional_dit, device=device, dtype=dtype,
                                                        expected_model_type=ideogram4_utils.IDEOGRAM4_UNCOND_MODEL_TYPE,
                                                        attn_mode=a.attn_mode)
    vae = ideogram4_utils.load_ideogram4_autoencoder(a.vae, device=device, dtype=dtype)
    out.mkdir(parents=True, exist_ok=True)
    log = []
    for p, seed, preset in jobs:
        h, w = p.get("size", [1024, 1024])
        t0 = time.time()
        imgs = ideogram4_utils.generate_images(
            conditional_transformer=cond, unconditional_transformer=uncond, autoencoder=vae,
            text_features=[feats[p["name"]]], unconditional_text_features=None,
            height=h, width=w, sampler_preset=preset, device=device, seed=seed_for(p["name"], seed), initial_sigma=1.004)
        f = out / f"{p['name']}__s{seed}__{preset}.png"
        imgs[0].save(f)
        log.append({"file": f.name, "prompt": p["name"], "seed": seed, "noise_seed": seed_for(p["name"], seed), "preset": preset, "secs": round(time.time() - t0, 1)})
        print(f"{f.name} {log[-1]['secs']}s", flush=True)
    meta = {"tag": tag, "lora": a.lora, "lora_multiplier": a.lora_multiplier, "images": log}
    gj = out / "grid.json"
    if gj.exists():
        old = json.loads(gj.read_text())
        meta["images"] = old.get("images", []) + log
    gj.write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
