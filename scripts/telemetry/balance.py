"""Dataset balance: cluster the training images by style (CSD) and content (DINOv2).

Uses the embedding caches the images pass already filled (run `images` first). Features: CSD
style embedding, DINOv2 CLS (centre view), and both concatenated (each L2-normalised, then
scaled by 1/sqrt(2)). K-means for k in 4..12 scored by cosine silhouette; agglomerative (Ward)
at the chosen k beside it, with the adjusted Rand index between the two.

Outputs go to the config's balance_out folder, which is PRIVATE (never the repo): one contact
sheet per cluster, clusters.csv (file name -> cluster per method), summary.md (shares).
The operator labels the clusters; this script never names artists or sources.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from telemetry.config import Config
from telemetry.embed import Cache, log
from telemetry.images import load_memo, train_images


def contact_sheet(paths, out: Path, thumb=192, cols=10, title=""):
    from PIL import Image, ImageDraw, ImageOps
    rows = (len(paths) + cols - 1) // cols
    cap = 22
    sheet = Image.new("RGB", (cols * thumb, rows * thumb + cap), (18, 18, 18))
    ImageDraw.Draw(sheet).text((6, 4), title, fill=(230, 230, 230))
    for i, p in enumerate(paths):
        im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        im.thumbnail((thumb - 4, thumb - 4))
        x, y = (i % cols) * thumb, (i // cols) * thumb + cap
        sheet.paste(im, (x + (thumb - im.width) // 2, y + (thumb - im.height) // 2))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, "JPEG", quality=82)


def main(cfg: Config, k_range=range(4, 13), seed=0):
    import pandas as pd
    from sklearn.cluster import AgglomerativeClustering, KMeans
    from sklearn.metrics import adjusted_rand_score, silhouette_score

    memo = load_memo(cfg.cache_dir / "sha256_memo.json")
    train = train_images(cfg, memo)
    caches = {m: Cache(cfg.cache_dir / "emb" / f"{m}.npz") for m in ("csd", "dinov2")}
    feats = {}
    for m, v in (("csd", "full"), ("dinov2", "center")):
        miss = [t for t in train if f"{t['sha256']}|{v}" not in caches[m]]
        if miss:
            raise SystemExit(f"{len(miss)} training images lack {m} embeddings: run `images` first")
        X = np.stack([caches[m].get(f"{t['sha256']}|{v}") for t in train]).astype(np.float64)
        feats[m] = X / np.linalg.norm(X, axis=1, keepdims=True)
    feats["both"] = np.concatenate([feats["csd"], feats["dinov2"]], 1) / np.sqrt(2)

    sil = {}
    labels = {}
    for name, X in feats.items():
        for k in k_range:
            lab = KMeans(k, n_init=20, random_state=seed).fit_predict(X)
            sil[(name, k)] = float(silhouette_score(X, lab, metric="cosine"))
            labels[(name, k)] = lab
    best_k = {name: max(k_range, key=lambda k: sil[(name, k)]) for name in feats}
    kb = best_k["both"]
    km = labels[("both", kb)]
    ag = AgglomerativeClustering(kb, linkage="ward").fit_predict(feats["both"])
    ari = float(adjusted_rand_score(km, ag))
    # order clusters by size, largest first
    order = {c: i for i, (c, _) in enumerate(pd.Series(km).value_counts().items())}
    km = np.array([order[c] for c in km])

    out = Path(cfg.get("balance_out")).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    names = [Path(t["png"]).name for t in train]
    df = pd.DataFrame({"file": names, "cluster": km, "agglomerative": ag,
                       "csd_only": labels[("csd", best_k["csd"])], "dinov2_only": labels[("dinov2", best_k["dinov2"])]})
    df.to_csv(out / "clusters.csv", index=False)
    # distance to own centroid: show the most typical members first
    X = feats["both"]
    shares = []
    for c in sorted(df["cluster"].unique()):
        idx = np.where(km == c)[0]
        cen = X[idx].mean(0)
        idx = idx[np.argsort(-(X[idx] @ cen))]
        contact_sheet([train[i]["png"] for i in idx], out / f"cluster-{c:02d}.jpg",
                      title=f"cluster {c}: {len(idx)} images ({len(idx) / len(train):.0%}), most typical first")
        shares.append((c, len(idx)))
    sil_tab = pd.DataFrame([{"features": n, "k": k, "silhouette": round(s, 4)} for (n, k), s in sil.items()])
    sil_tab.to_csv(out / "silhouette.csv", index=False)
    lines = ["# Dataset balance (private)", "",
             f"{len(train)} training images. Features: CSD style + DINOv2 content (concatenated). "
             f"K-means k chosen by cosine silhouette in {k_range.start}..{k_range.stop - 1}: k = {kb} "
             f"(silhouette {sil[('both', kb)]:.3f}); best k for CSD only = {best_k['csd']}, DINOv2 only = "
             f"{best_k['dinov2']}. Agglomerative (Ward) at k = {kb}: adjusted Rand index vs k-means {ari:.2f}.",
             "", "| cluster | images | share | label (operator) |", "|---|---|---|---|"]
    lines += [f"| {c} | {n} | {n / len(train):.0%} | |" for c, n in shares]
    lines += ["", "Silhouette by k (both / csd / dinov2):", ""]
    for k in k_range:
        lines.append(f"- k={k}: {sil[('both', k)]:.3f} / {sil[('csd', k)]:.3f} / {sil[('dinov2', k)]:.3f}")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    (out / "summary.json").write_text(json.dumps({"k": kb, "shares": shares, "ari_agglomerative": ari,
                                                  "best_k": best_k}, default=int))
    log(f"balance: k={kb}, shares {[n for _, n in shares]}, ARI {ari:.2f}; wrote {out}")
