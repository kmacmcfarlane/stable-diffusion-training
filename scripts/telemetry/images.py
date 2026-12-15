"""Per-render metrics pass over existing checkpoint-sampler renders (read-only on the sampler tree).

Stages, each cached by file sha256 so a re-run only touches new renders:
  1 scan       sidecar JSON + file name -> key (telemetry.keys); sha256 of the PNG
  2 GPU+CPU    decode once; low-level stats; DINOv2 / SigLIP2 / CSD / SSCD / DreamSim embeddings
  3 aux        faces (every render) and OCR (title prompts) in the aux venv (aux_metrics.py)
  4 assemble   pair with base, deltas, training-set similarities, seed diversity; write
               images/<run>/<study>.parquet and summary/<run>/<study>.csv
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import warnings

import numpy as np
from PIL import Image, ImageOps

from telemetry import lowlevel, pairing, textmetrics
from telemetry.config import METRICS_VERSION, Config
from telemetry.embed import Cache, Models, log
from telemetry.keys import cell_key, render_key, run_from_folder, step_sort_value

warnings.filterwarnings("ignore", message=".*DataFrame is highly fragmented.*")
LOW_KEYS = ("sat_mean", "sat_p95", "clip_lo", "clip_hi", "rms_contrast", "colourfulness", "spectral_slope")
EMB_MODELS = ("dinov2", "siglip2", "csd", "sscd", "dreamsim")
IMG_EXT = (".png", ".jpg", ".jpeg", ".webp")


def sha256_file(p: Path, memo: dict) -> str:
    st = p.stat()
    mk = f"{p}|{st.st_size}|{int(st.st_mtime)}"
    if mk not in memo:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        memo[mk] = h.hexdigest()
    return memo[mk]


def load_memo(path: Path) -> dict:
    return json.loads(path.read_text()) if path.is_file() else {}


def save_memo(path: Path, memo: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(memo))
    os.replace(tmp, path)


def scan(cfg: Config, runs: list[str], studies: list[str], memo: dict) -> list[dict]:
    root = cfg.p("renders_root")
    prefix = cfg.get("run_folder_prefix", "ideogram4_")
    out = []
    for rd in sorted(root.glob(prefix + "*")):
        run = run_from_folder(rd.name, prefix)
        if runs and run not in runs:
            continue
        for sd in sorted(p for p in rd.iterdir() if p.is_dir()):
            if studies and sd.name not in studies:
                continue
            for png in sorted(sd.rglob("*.png")):
                if "thumbnails" in png.parts:
                    continue
                side = png.with_suffix(".json")
                errs = []
                try:
                    meta = json.loads(side.read_text())
                except Exception as e:  # noqa: BLE001
                    meta, errs = {}, [f"sidecar: {e}"]
                k = render_key(meta, png.stem, png.parent.name)
                out.append(dict(run=run, study=sd.name, png=str(png), sha256=sha256_file(png, memo),
                                png_bytes=png.stat().st_size, errors=errs, **k))
    return out


def train_images(cfg: Config, memo: dict) -> list[dict]:
    d = cfg.p("train_dir")
    return [dict(png=str(p), sha256=sha256_file(p, memo))
            for p in sorted(d.rglob("*")) if p.suffix.lower() in IMG_EXT and p.is_file()]


def low_cache_load(path: Path) -> dict:
    if not path.is_file():
        return {}
    d = json.loads(path.read_text())
    return d if d.get("_version") == METRICS_VERSION else {}


def embed_stage(cfg: Config, renders: list[dict], train: list[dict], batch: int = 16, workers: int = 8):
    caches = {m: Cache(cfg.cache_dir / "emb" / f"{m}.npz") for m in EMB_MODELS}
    low_path = cfg.cache_dir / "lowlevel.json"
    low = low_cache_load(low_path)
    low["_version"] = METRICS_VERSION
    jobs = []  # (sha, path, views, want_low)
    seen = set()
    for r in renders:
        if r["sha256"] in seen:
            continue
        seen.add(r["sha256"])
        need = any(f"{r['sha256']}|{v}" not in caches[m] for m, v in
                   (("dinov2", "center"), ("siglip2", "center"), ("csd", "full"), ("csd", "tiles"),
                    ("sscd", "full"), ("dreamsim", "full")))
        if need or r["sha256"] not in low:
            jobs.append((r["sha256"], r["png"], ("center",), r["sha256"] not in low))
    for t in train:
        need = any(f"{t['sha256']}|{v}" not in caches[m] for m, v in
                   (("dinov2", "center"), ("dinov2", "pad"), ("siglip2", "center"), ("siglip2", "pad"),
                    ("csd", "full"), ("csd", "tiles"), ("sscd", "full"), ("dreamsim", "full")))
        if need:
            jobs.append((t["sha256"], t["png"], ("center", "pad"), False))
    log(f"embed: {len(jobs)} images to process")
    if not jobs:
        return caches, low
    import torch
    free = torch.cuda.mem_get_info()[0] / 2**30
    log(f"embed: GPU free {free:.1f} GiB")
    if free < 12:
        sys.exit(f"refusing GPU stage: only {free:.1f} GiB free")
    models = Models(cfg.p("weights_dir"))
    (cfg.cache_dir / "tool_versions.json").write_text(json.dumps(models.versions, indent=1))

    def work(job):
        sha, path, views, want_low = job
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        lo = lowlevel.stats(np.asarray(im)) if want_low else None
        return sha, models.prep(im, views), lo

    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        for s in range(0, len(jobs), batch):
            res = list(ex.map(work, jobs[s:s + batch]))
            embs = models.run([p for _, p, _ in res])
            for (sha, _, lo), e in zip(res, embs):
                for (m, v), vec in e.items():
                    caches[m].put(f"{sha}|{v}", vec)
                if lo is not None:
                    low[sha] = lo
            if (s // batch) % 10 == 0:
                log(f"  {s + len(res)}/{len(jobs)} ({time.time() - t0:.0f}s, "
                    f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB)")
                for c in caches.values():
                    c.save()
                low_path.write_text(json.dumps(low))
    for c in caches.values():
        c.save()
    low_path.write_text(json.dumps(low))
    log(f"embed: done in {time.time() - t0:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    del models
    torch.cuda.empty_cache()
    return caches, low


def aux_stage(cfg: Config, renders: list[dict]):
    titles = set(cfg.get("title_prompts", []))
    items, seen = [], set()
    for r in renders:
        if r["sha256"] in seen:
            continue
        seen.add(r["sha256"])
        items.append(dict(sha256=r["sha256"], path=r["png"], ocr=r["prompt"] in titles))
    f = cfg.cache_dir / "aux_items.json"
    f.write_text(json.dumps(items))
    here = Path(__file__).resolve().parent
    cmd = [cfg.get("aux_python"), str(here / "aux_metrics.py"), "--items", str(f),
           "--cache", str(cfg.cache_dir / "aux.parquet")]
    log("aux: " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def title_targets(cfg: Config) -> dict:
    """{prompt name: (all text in reading order, main title)} read from the prompt file at run time."""
    pf = cfg.get("prompt_file")
    out = {}
    if not pf:
        return out
    data = json.loads(Path(pf).expanduser().read_text())
    for it in data if isinstance(data, list) else []:
        if it.get("name") in set(cfg.get("title_prompts", [])):
            cap = it.get("caption") or {}
            out[it["name"]] = (" ".join(textmetrics.text_targets(cap)), textmetrics.main_target(cap))
    return out


def assemble(cfg: Config, renders: list[dict], train: list[dict], caches: dict, low: dict, versions: dict):
    import pandas as pd
    aux_path = cfg.cache_dir / "aux.parquet"
    aux = pd.read_parquet(aux_path).set_index("sha256") if aux_path.is_file() else None
    targets = title_targets(cfg)

    def T(m, v):
        return np.stack([caches[m].get(f"{t['sha256']}|{v}") for t in train])
    ref = {m: {v: T(m, v) for v in vs} for m, vs in
           (("dinov2", ("center", "pad")), ("siglip2", ("center", "pad")), ("csd", ("full", "tiles")),
            ("sscd", ("full",)))}

    groups = {}
    for r in renders:
        groups.setdefault((r["run"], r["study"]), []).append(r)
    written = []
    for (run, study), rs in sorted(groups.items()):
        rs.sort(key=lambda r: (step_sort_value(r["step"]), r["strength"], r["cfg"], r["prompt"], r["seed"]))
        keys = [dict(r) for r in rs]
        bix = pairing.base_index(keys)
        E = {(m, v): np.stack([caches[m].get(f"{r['sha256']}|{v}") for r in rs]) for m, v in
             (("dinov2", "center"), ("siglip2", "center"), ("csd", "full"), ("csd", "tiles"),
              ("sscd", "full"), ("dreamsim", "full"))}
        df = pd.DataFrame([{k: r[k] for k in ("run", "study", "checkpoint", "step", "strength", "cfg", "prompt",
                                              "seed", "steps", "width", "height", "is_base", "png", "sha256")}
                           for r in rs])
        df["step"] = df["step"].astype(str)
        df["base_ref"] = [rs[b]["png"] if b is not None else None for b in bix]
        # low-level
        for k in LOW_KEYS:
            df[k] = [low.get(r["sha256"], {}).get(k, np.nan) for r in rs]
        df["png_bpp"] = [r["png_bytes"] / max(r["width"] * r["height"], 1) for r in rs]
        # style (CSD) to the training set
        df["csd_centroid"] = pairing.centroid_cos(E[("csd", "full")], ref["csd"]["full"])
        df["csd_knn5"] = pairing.knn_mean(E[("csd", "full")], ref["csd"]["full"], 5)
        df["csd_tiles_centroid"] = pairing.centroid_cos(E[("csd", "tiles")], ref["csd"]["tiles"])
        df["csd_to_base"] = pairing.cos_to_base(E[("csd", "full")], bix)
        # content
        df["dinov2_to_base"] = pairing.cos_to_base(E[("dinov2", "center")], bix)
        df["siglip2_to_base"] = pairing.cos_to_base(E[("siglip2", "center")], bix)
        df["dreamsim_to_base"] = 1 - pairing.cos_to_base(E[("dreamsim", "full")], bix)
        # copying
        for m, views in (("sscd", ("full",)), ("dinov2", ("center", "pad")), ("siglip2", ("center", "pad"))):
            emb = E[(m, "full" if m == "sscd" else "center")]
            sim, ix = pairing.nn_max(emb, [ref[m][v] for v in views])
            df[f"{m}_nn"] = sim
            df[f"{m}_nn_index"] = ix
        # seed diversity
        div = pairing.cell_diversity(keys, E[("dreamsim", "full")])
        df["dreamsim_div"] = [div[cell_key(k)][0] for k in keys]
        df["dreamsim_div_ratio"] = pairing.diversity_ratio(keys, E[("dreamsim", "full")])
        # deltas vs base
        for k in LOW_KEYS + ("png_bpp", "csd_centroid", "csd_knn5", "csd_tiles_centroid"):
            df[f"{k}_delta"] = pairing.paired_delta(df[k].to_numpy(), bix)
        for m in ("sscd", "dinov2", "siglip2"):
            df[f"{m}_nn_excess"] = pairing.paired_delta(df[f"{m}_nn"].to_numpy(), bix)
        # faces and OCR
        fn, fs, fcos, fbase = [], [], [], []
        ocr_text, ocr_empty, cer_all, ned_all, cer_main = [], [], [], [], []
        for i, r in enumerate(rs):
            a = aux.loc[r["sha256"]] if aux is not None and r["sha256"] in aux.index else None
            if isinstance(a, pd.DataFrame):
                a = a.iloc[-1]
            fn.append(float(a["face_n"]) if a is not None and a["face_n"] is not None else np.nan)
            fs.append(float(a["face_det_score"]) if a is not None else np.nan)
            b = bix[i]
            ab = None
            if b is not None and aux is not None and rs[b]["sha256"] in aux.index:
                ab = aux.loc[rs[b]["sha256"]]
                if isinstance(ab, pd.DataFrame):
                    ab = ab.iloc[-1]
            fbase.append(float(ab["face_n"] > 0) if ab is not None and ab["face_n"] is not None and not np.isnan(ab["face_n"]) else np.nan)
            if a is not None and ab is not None and a["face_emb"] is not None and ab["face_emb"] is not None:
                fcos.append(float(np.dot(np.asarray(a["face_emb"]), np.asarray(ab["face_emb"]))))
            else:
                fcos.append(np.nan)
            t = targets.get(r["prompt"])
            txt = a["ocr_text"] if a is not None else None
            if t is None or txt is None:
                ocr_text.append(None), ocr_empty.append(np.nan), cer_all.append(np.nan)
                ned_all.append(np.nan), cer_main.append(np.nan)
                continue
            ocr_text.append(txt)
            ocr_empty.append(float(not textmetrics.normalise(txt)))
            cer_all.append(textmetrics.cer(txt, t[0]))
            ned_all.append(textmetrics.ned(txt, t[0]))
            cer_main.append(textmetrics.substring_cer(t[1], txt))
        df["face_n"], df["face_det_score"], df["face_cos_base"], df["base_face_found"] = fn, fs, fcos, fbase
        df["face_found"] = (df["face_n"] > 0).astype(float).where(df["face_n"].notna())
        df["ocr_text"], df["ocr_empty"] = ocr_text, ocr_empty
        df["title_cer"], df["title_ned"], df["title_cer_main"] = cer_all, ned_all, cer_main
        for k in ("title_cer", "title_ned", "title_cer_main"):
            df[f"{k}_delta"] = pairing.paired_delta(df[k].to_numpy(), bix)
        df["metrics_version"] = METRICS_VERSION
        df["tool_versions"] = json.dumps(versions)
        df["errors"] = [json.dumps(r["errors"]) for r in rs]

        out = cfg.data_root / "images" / run / f"{study}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out, index=False)
        summ = summarise(df)
        so = cfg.data_root / "summary" / run / f"{study}.csv"
        so.parent.mkdir(parents=True, exist_ok=True)
        summ.to_csv(so, index=False)
        written.append((run, study, len(df)))
        log(f"wrote {out} ({len(df)} renders), {so}")
    return written


SUMMARY_SKIP = {"seed", "steps", "width", "height", "sha256", "png", "base_ref", "is_base", "checkpoint",
                "sscd_nn_index", "dinov2_nn_index", "siglip2_nn_index", "face_n"}


def summarise(df):
    import pandas as pd
    num = [c for c in df.columns if c not in SUMMARY_SKIP and pd.api.types.is_numeric_dtype(df[c])
           and c not in ("strength", "cfg")]
    g = df.groupby(["run", "study", "step", "strength", "cfg"], sort=False)[num]
    parts = []
    for stat in ("mean", "std", "count"):
        s = getattr(g, stat)()
        s.columns = [f"{c}_{'n' if stat == 'count' else stat}" for c in s.columns]
        parts.append(s)
    out = pd.concat(parts, axis=1).reset_index()
    out["step_sort"] = out["step"].map(step_sort_value)
    return out.sort_values(["step_sort", "strength", "cfg"]).drop(columns="step_sort")


def main(cfg: Config, runs, studies, skip_aux=False):
    memo_path = cfg.cache_dir / "sha256_memo.json"
    memo = load_memo(memo_path)
    renders = scan(cfg, runs, studies, memo)
    train = train_images(cfg, memo)
    save_memo(memo_path, memo)
    log(f"scan: {len(renders)} renders, {len(train)} training images")
    caches, low = embed_stage(cfg, renders, train)
    if not skip_aux:
        aux_stage(cfg, renders)
    vp = cfg.cache_dir / "tool_versions.json"
    versions = json.loads(vp.read_text()) if vp.is_file() else {}
    ap = cfg.cache_dir / "aux.parquet"
    if ap.is_file():
        import pandas as pd
        av = pd.read_parquet(ap, columns=["aux_versions"])["aux_versions"]
        if len(av):
            versions.update(json.loads(av.iloc[-1]))
    return assemble(cfg, renders, train, caches, low, versions)
