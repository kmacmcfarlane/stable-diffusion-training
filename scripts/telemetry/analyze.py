"""Join per-render metrics with the operator's ordinal verdicts; correlations, plots, report.

Unit of analysis: a cell = (run, step, strength, cfg); its value is the mean of the metric over
every labelled render in the cell (prompts x seeds, pooled across the square-image studies; the
title metrics use the title study only). Per metric and CFG:
  spearman_ext   Spearman rho of cell mean vs the extended ordinal label (verdicts.json)
  spearman_strict  the same on the strictly stated verdicts only
  auc            P(metric of an overbaked/unusable cell > metric of a best/keeper cell)
                 (0.5 = no separation, < 0.5 = separates in the other direction)
  auc_s1         the same on strength-1.0 cells only (removes the strength confound)
  within_run_up  share of (best, bad) cell pairs inside one run where bad > best
  mono_up/down   share of (run, step, cfg, prompt, seed) with all three thorough strengths where
                 the metric rises (falls) strictly from 0.75 to 1.0 to 1.25
  rho_strength   Spearman of the metric with strength over all LoRA renders
No thresholds are set; n is small and cells share prompts and seeds, so p-values are not quoted.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from telemetry.config import Config
from telemetry.embed import log

HERE = Path(__file__).resolve().parent
SQUARE_METRICS = [
    "csd_centroid_delta", "csd_knn5_delta", "csd_tiles_centroid_delta", "csd_to_base",
    "dinov2_to_base", "siglip2_to_base", "dreamsim_to_base",
    "sat_mean_delta", "sat_p95_delta", "clip_lo_delta", "clip_hi_delta", "rms_contrast_delta",
    "colourfulness_delta", "png_bpp_delta", "spectral_slope_delta",
    "sscd_nn_excess", "dinov2_nn_excess", "siglip2_nn_excess", "sscd_nn",
    "dreamsim_div_ratio", "face_found", "face_cos_base",
]
TITLE_METRICS = ["title_cer_main", "title_cer_main_delta", "title_cer", "title_ned", "ocr_empty"]
TITLE_STUDIES: set = set()  # from the config: title_studies
PRIMARY_STUDY = ""  # from the config: primary_study (the full strength x CFG grid)
LORA_METRICS = ["delta_norm", "top1_share", "top5_share", "effective_rank", "cos_prev"]
PLOT_METRICS = ["csd_centroid_delta", "csd_tiles_centroid_delta", "dinov2_to_base", "sat_mean_delta",
                "colourfulness_delta", "sscd_nn_excess", "dreamsim_div_ratio", "face_cos_base"]


def load_verdicts(path: Path = HERE / "verdicts.json"):
    v = json.loads(path.read_text())
    strict = {(r["run"], r["step"], r["strength"]): r["label"] for r in v["strict"]}
    ext = dict(strict)
    ext.update({(r["run"], r["step"], r["strength"]): r["label"] for r in v["extended_extra"]})
    return strict, ext, v["best"]


def load_images(cfg: Config, runs):
    import pandas as pd
    parts = []
    for run in runs:
        for f in sorted((cfg.data_root / "images" / run).glob("*.parquet")):
            parts.append(pd.read_parquet(f))
    df = pd.concat(parts, ignore_index=True)
    df["step_i"] = df["step"].map(lambda s: -1 if s == "base" else int(s))
    return df


def label_frame(df, strict, ext):
    key = list(zip(df["run"], df["step_i"], df["strength"].round(2)))
    df["label_strict"] = [strict.get(k, np.nan) for k in key]
    df["label_ext"] = [ext.get(k, np.nan) for k in key]
    # face cosine only where the base render has a face
    df.loc[df["base_face_found"] != 1, "face_cos_base"] = np.nan
    return df


def spearman(x, y):
    from scipy.stats import spearmanr
    m = ~(np.isnan(x) | np.isnan(y))
    if m.sum() < 4 or np.nanstd(x[m]) == 0 or np.nanstd(y[m]) == 0:
        return np.nan, int(m.sum())
    return float(spearmanr(x[m], y[m])[0]), int(m.sum())


def auc(x, label):
    from sklearn.metrics import roc_auc_score
    m = ~np.isnan(x) & ~np.isnan(label) & (label >= 1)
    y = (label[m] >= 2).astype(int)
    if m.sum() < 3 or y.min() == y.max():
        return np.nan, int((y == 0).sum()), int((y == 1).sum())
    return float(roc_auc_score(y, x[m])), int((y == 0).sum()), int((y == 1).sum())


def monotone(df, metric):
    t = df[(df["study"] == PRIMARY_STUDY) & (~df["is_base"])]
    up = down = n = 0
    for _, g in t.groupby(["run", "step", "cfg", "prompt", "seed"]):
        g = g.set_index("strength")[metric]
        if not all(s in g.index for s in (0.75, 1.0, 1.25)):
            continue
        a, b, c = g[0.75], g[1.0], g[1.25]
        if np.isnan([a, b, c]).any():
            continue
        n += 1
        up += a < b < c
        down += a > b > c
    return (up / n if n else np.nan), (down / n if n else np.nan), n


def within_run(cells):
    """Share of (best cell, overbaked/unusable cell) pairs inside one run where bad > best.

    Removes between-run offsets (LR, resolution); only runs with both kinds of cell count."""
    up = n = 0
    for _, g in cells.groupby("run"):
        good = g.loc[g["ext"] == 1, "v"].dropna().to_numpy()
        bad = g.loc[g["ext"] >= 2, "v"].dropna().to_numpy()
        for b in bad:
            for x in good:
                n += 1
                up += b > x
    return (up / n if n else np.nan), n


def correlate(df, metrics, studies_mask, label_col="label_ext"):
    rows = []
    sub = df[studies_mask & (~df["is_base"])]
    for cfgv in sorted(sub["cfg"].unique()):
        s = sub[sub["cfg"] == cfgv]
        for m in metrics:
            if m not in s or s[m].notna().sum() == 0:
                continue
            cells = s.groupby(["run", "step_i", "strength"]).agg(
                v=(m, "mean"), ext=("label_ext", "first"), strict=("label_strict", "first")).reset_index()
            rho_e, n_e = spearman(cells["v"].to_numpy(float), cells["ext"].to_numpy(float))
            rho_s, n_s = spearman(cells["v"].to_numpy(float), cells["strict"].to_numpy(float))
            a, n_good, n_bad = auc(cells["v"].to_numpy(float), cells["ext"].to_numpy(float))
            rs, _ = spearman(s["strength"].to_numpy(float), s[m].to_numpy(float))
            up, down, n_mono = monotone(s, m)
            w_up, n_w = within_run(cells)
            c1 = cells[cells["strength"] == 1.0]  # strength held fixed: no strength confound
            a1, n1g, n1b = auc(c1["v"].to_numpy(float), c1["ext"].to_numpy(float))
            rows.append(dict(metric=m, cfg=cfgv, spearman_ext=rho_e, n_ext=n_e, spearman_strict=rho_s,
                             n_strict=n_s, auc_bad_vs_best=a, n_best=n_good, n_bad=n_bad,
                             auc_s1=a1, n_best_s1=n1g, n_bad_s1=n1b, within_run_up=w_up, n_within=n_w,
                             rho_strength=rs, mono_up=up, mono_down=down, n_mono=n_mono,
                             n_renders=int(s[m].notna().sum())))
    import pandas as pd
    return pd.DataFrame(rows)


def lora_correlations(cfg: Config, runs, ext):
    import pandas as pd
    parts = [pd.read_parquet(f) for run in runs if (f := cfg.data_root / "training" / f"{run}.parquet").is_file()]
    if not parts:
        return None, None
    tr = pd.concat(parts, ignore_index=True)
    tr["label"] = [ext.get((r, s, 1.0), np.nan) for r, s in zip(tr["run"], tr["step"])]
    rows = []
    cols = LORA_METRICS + sorted(c for c in tr.columns if c.startswith("norm_"))
    for m in cols:
        rho, n = spearman(tr[m].to_numpy(float), tr["label"].to_numpy(float))
        a, ng, nb = auc(tr[m].to_numpy(float), tr["label"].to_numpy(float))
        rows.append(dict(metric=m, spearman_ext=rho, n=n, auc_bad_vs_best=a, n_best=ng, n_bad=nb))
    return tr, pd.DataFrame(rows)


def plots(df, tr, best, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    files = []
    sq = df[(~df["is_base"]) & (df["study"] == PRIMARY_STUDY)]  # one prompt set, no study mixing
    runs = sorted(sq["run"].unique())
    colours = dict(zip(runs, plt.get_cmap("tab10").colors))
    for cfgv in sorted(sq["cfg"].unique()):
        for strength in (1.0, 0.75):
            s = sq[(sq["cfg"] == cfgv) & (sq["strength"] == strength)]
            if s.empty:
                continue
            ms = [m for m in PLOT_METRICS if s[m].notna().any()]
            fig, axes = plt.subplots(2, (len(ms) + 1) // 2, figsize=(4.2 * ((len(ms) + 1) // 2), 7.5), squeeze=False)
            for ax, m in zip(axes.flat, ms):
                for run in runs:
                    g = s[s["run"] == run].groupby("step_i")[m].mean().sort_index()
                    if g.empty:
                        continue
                    short = run.split("-")[0]
                    ax.plot(g.index, g.values, "o-", color=colours[run], label=short, ms=4)
                    if run in best and best[run] in g.index:
                        ax.plot([best[run]], [g[best[run]]], marker="*", ms=16, color=colours[run], mec="k")
                ax.set_title(m, fontsize=9)
                ax.set_xlabel("step")
                ax.grid(alpha=0.3)
            axes.flat[0].legend(fontsize=7)
            fig.suptitle(f"primary study: metric mean vs step, cfg {cfgv:g}, strength {strength:g} "
                         "(star = operator's best)")
            fig.tight_layout()
            f = out / f"metrics_vs_step_cfg{cfgv:g}_s{strength:g}.png"
            fig.savefig(f, dpi=90)
            plt.close(fig)
            files.append(f)
    if tr is not None:
        cols = LORA_METRICS
        fig, axes = plt.subplots(1, len(cols), figsize=(4.2 * len(cols), 3.8), squeeze=False)
        for ax, m in zip(axes.flat, cols):
            for run in sorted(tr["run"].unique()):
                g = tr[tr["run"] == run].sort_values("step")
                c = colours.get(run, None)
                ax.plot(g["step"], g[m], "-", color=c, label=run.split("-")[0])
                if run in best:
                    b = g[g["step"] == best[run]]
                    ax.plot(b["step"], b[m], marker="*", ms=14, color=c, mec="k")
            ax.set_title(m, fontsize=9)
            ax.grid(alpha=0.3)
        axes.flat[0].legend(fontsize=7)
        fig.suptitle("LoRA stats per save (star = operator's best)")
        fig.tight_layout()
        f = out / "lora_stats_vs_step.png"
        fig.savefig(f, dpi=90)
        plt.close(fig)
        files.append(f)
    return files


def fmt(x, d=2):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def md_table(df, cols, digits=2):
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(r[c], digits) if isinstance(r[c], float) else str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def main(cfg: Config, runs):
    global PRIMARY_STUDY
    TITLE_STUDIES.update(cfg.get("title_studies", []))
    PRIMARY_STUDY = cfg.get("primary_study", "")
    strict, ext, best = load_verdicts()
    df = label_frame(load_images(cfg, runs), strict, ext)
    rep = cfg.data_root / "reports"
    rep.mkdir(parents=True, exist_ok=True)
    sq_mask = ~df["study"].isin(TITLE_STUDIES)
    corr_sq = correlate(df, SQUARE_METRICS, sq_mask)
    corr_th = correlate(df, SQUARE_METRICS, df["study"] == PRIMARY_STUDY)
    corr_ti = correlate(df, TITLE_METRICS, df["study"].isin(TITLE_STUDIES))
    tr, corr_lora = lora_correlations(cfg, runs, ext)
    for name, c in (("correlations_square.csv", corr_sq), ("correlations_thorough.csv", corr_th),
                    ("correlations_title.csv", corr_ti)):
        c.to_csv(rep / name, index=False)
    if corr_lora is not None:
        corr_lora.to_csv(rep / "correlations_lora.csv", index=False)
    files = plots(df, tr, best, rep)
    counts = df.groupby(["run", "study"]).size().reset_index(name="renders")
    lab = df[~df["is_base"]].groupby(["cfg"]).agg(labelled_ext=("label_ext", lambda s: int(s.notna().sum())),
                                                    labelled_strict=("label_strict", lambda s: int(s.notna().sum())))
    # base-render detector rates
    base = df[df["is_base"]]
    det = dict(
        base_face_rate=float((base["face_n"] > 0).mean()) if len(base) else np.nan,
        base_title_empty=float(base.loc[base["study"].isin(TITLE_STUDIES), "ocr_empty"].mean())
        if base["study"].isin(TITLE_STUDIES).any() else np.nan,
        base_title_cer_main=float(base.loc[base["study"].isin(TITLE_STUDIES), "title_cer_main"].mean())
        if base["study"].isin(TITLE_STUDIES).any() else np.nan,
    )
    cols = ["metric", "cfg", "spearman_ext", "n_ext", "spearman_strict", "n_strict", "auc_bad_vs_best",
            "n_best", "n_bad", "auc_s1", "n_best_s1", "n_bad_s1", "within_run_up", "n_within", "rho_strength", "mono_up", "mono_down", "n_mono"]
    txt = [
        "# Phase 2 sample telemetry: metrics vs operator verdicts (auto-generated)",
        "",
        "Generated by `python -m telemetry analyze`. Correlations only; no thresholds. Cells = (run, step, "
        "strength, cfg), value = mean over the cell's renders. Labels: verdicts.json (0 undertrained, 1 best/keeper, "
        "2 overbaked, 3 unusable; extended adds the monotone-in-strength rules and r14's 'lighter' minima).",
        "",
        "## Inputs", "", md_table(counts, ["run", "study", "renders"]), "",
        "Labelled LoRA renders per CFG:", "", md_table(lab.reset_index(), ["cfg", "labelled_ext", "labelled_strict"]), "",
        "Detector coverage on base renders: " + ", ".join(f"{k} {fmt(v)}" for k, v in det.items()), "",
        "## Square-image studies (all but the title studies)", "",
        md_table(corr_sq, cols), "",
        "## Primary study only", "", md_table(corr_th, cols), "",
        "## Title study (OCR)", "", md_table(corr_ti, cols), "",
    ]
    if corr_lora is not None:
        txt += ["## LoRA stats per save vs verdict at strength 1.0", "",
                md_table(corr_lora, ["metric", "spearman_ext", "n", "auc_bad_vs_best", "n_best", "n_bad"]), ""]
    txt += ["## Plots", ""] + [f"- {f.name}" for f in files]
    (rep / "phase2-tables.md").write_text("\n".join(txt) + "\n")
    df.drop(columns=["ocr_text"], errors="ignore").to_parquet(rep / "labelled_renders.parquet", index=False)
    log(f"analyze: wrote {rep}/phase2-tables.md and {len(files)} plots")
