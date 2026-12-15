"""Upload telemetry into each training run's existing W&B run (separate, re-runnable step).

Reads training/<run>.parquet and images/<run>/*.parquet + summary/<run>/*.csv; never recomputes.
Credentials come from the host's W&B login (netrc / settings); nothing is printed or stored here.

The training runs already logged up to their last step, so telemetry uses its own x-axes:
  lora/step  + lora/*   per save: delta_norm, norm_<block>, top1_share, top5_share, effective_rank, cos_prev
  eval/step  + eval/*   per checkpoint: image-metric means split by strength and CFG,
                        e.g. eval/csd_delta_s1.00_cfg7
plus one wandb.Table per study (the summary CSV with an empty operator_verdict column).

Target: the run whose display name equals the training run name, resumed with resume="must".
If that fails, a sibling run '<run>-telemetry' in the same project and group is created.
Re-running appends duplicate points (W&B has no upsert): upload once per run after the pass.
A run whose W&B state is still 'running' (trainer writing) is skipped.
"""
from __future__ import annotations

import math

from telemetry.config import Config
from telemetry.embed import log

EVAL_METRICS = {
    "csd_delta": "csd_centroid_delta",
    "csd_knn5_delta": "csd_knn5_delta",
    "csd_tiles_delta": "csd_tiles_centroid_delta",
    "dinov2_to_base": "dinov2_to_base",
    "sat_delta": "sat_mean_delta",
    "sat_p95_delta": "sat_p95_delta",
    "clip_hi_delta": "clip_hi_delta",
    "colourfulness_delta": "colourfulness_delta",
    "rms_contrast_delta": "rms_contrast_delta",
    "png_bpp_delta": "png_bpp_delta",
    "sscd_excess": "sscd_nn_excess",
    "dinov2_nn_excess": "dinov2_nn_excess",
    "face_cos": "face_cos_base",
    "diversity_ratio": "dreamsim_div_ratio",
}
TITLE_METRICS = {"title_cer": "title_cer_main", "title_cer_delta": "title_cer_main_delta"}



def eval_points(df, title_studies=()) -> dict:
    """{step: {eval key: mean}} over LoRA renders; square studies and the title study apart."""
    import numpy as np
    pts = {}
    lora = df[~df["is_base"]].copy()
    lora.loc[lora["base_face_found"] != 1, "face_cos_base"] = np.nan
    for title, metrics in ((False, EVAL_METRICS), (True, TITLE_METRICS)):
        sub = lora[lora["study"].isin(set(title_studies)) == title]
        if sub.empty:
            continue
        g = sub.groupby(["step", "strength", "cfg"])
        for (step, s, c), grp in g:
            d = pts.setdefault(int(step), {})
            for key, col in metrics.items():
                if col in grp and grp[col].notna().any():
                    d[f"eval/{key}_s{s:.2f}_cfg{c:g}"] = float(grp[col].mean())
    return pts


def find_run(api, entity, project, name):
    runs = list(api.runs(f"{entity}/{project}", filters={"display_name": name}))
    return runs[0] if runs else None


def main(cfg: Config, runs, dry_run=False):
    import pandas as pd
    import wandb
    project = cfg.get("wandb_project")
    api = wandb.Api()
    entity = cfg.get("wandb_entity") or api.default_entity
    for run in runs:
        tr_path = cfg.data_root / "training" / f"{run}.parquet"
        tr = pd.read_parquet(tr_path) if tr_path.is_file() else None
        parts = [pd.read_parquet(f) for f in sorted((cfg.data_root / "images" / run).glob("*.parquet"))]
        df = pd.concat(parts, ignore_index=True) if parts else None
        pts = eval_points(df, cfg.get("title_studies", [])) if df is not None else {}
        n_lora = 0 if tr is None else len(tr)
        log(f"{run}: {n_lora} LoRA saves, {len(pts)} checkpoints with eval points")
        if dry_run:
            for step in sorted(pts)[:2]:
                log(f"  eval/step {step}: {sorted(pts[step])[:6]} ...")
            continue
        target = find_run(api, entity, project, run)
        if target is not None and target.state == "running":
            log(f"  {run}: W&B run is still running (trainer is writing); skipped, re-run after training")
            continue
        used = None
        wr = None
        if target is not None:
            try:
                wr = wandb.init(entity=entity, project=project, id=target.id, resume="must")
                used = f"resumed {target.id}"
            except Exception as e:  # noqa: BLE001
                log(f"  resume failed ({type(e).__name__}); falling back to a sibling run")
        if wr is None:
            group = getattr(target, "group", None) if target is not None else None
            wr = wandb.init(entity=entity, project=project, name=f"{run}-telemetry", group=group,
                            job_type="telemetry")
            used = f"sibling {wr.id} ({run}-telemetry)"
        wandb.define_metric("lora/step")
        wandb.define_metric("lora/*", step_metric="lora/step")
        wandb.define_metric("eval/step")
        wandb.define_metric("eval/*", step_metric="eval/step")
        if tr is not None:
            cols = [c for c in tr.columns if c not in ("run", "step", "file", "n_modules")]
            for _, r in tr.sort_values("step").iterrows():
                wandb.log({"lora/step": int(r["step"]),
                           **{f"lora/{c}": float(r[c]) for c in cols if not math.isnan(float(r[c]))}})
        for step in sorted(pts):
            wandb.log({"eval/step": step, **pts[step]})
        for f in sorted((cfg.data_root / "summary" / run).glob("*.csv")):
            s = pd.read_csv(f).copy()
            s = s.assign(operator_verdict="")
            wandb.log({f"telemetry/{f.stem}": wandb.Table(dataframe=s)})
        wr.summary["telemetry_metrics_version"] = str(df["metrics_version"].iloc[0]) if df is not None else ""
        wr.finish()
        log(f"  {run}: uploaded to {used}")
