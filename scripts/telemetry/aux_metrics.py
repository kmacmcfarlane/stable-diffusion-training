"""Face (insightface buffalo_l) and OCR (PaddleOCR) pass, run in the separate aux venv.

Reads a JSON list [{"sha256", "path", "ocr": bool}], appends one row per new image to the aux
cache parquet (keyed by sha256 + AUX_VERSION):

  face_n, face_det_score, face_area_frac, face_emb (512 floats, largest face; None if none)
  ocr_text (recognised lines joined in reading order), ocr_n, ocr_score_mean (OCR images only)
  aux_errors

  <aux_python> aux_metrics.py --items items.json --cache <data_root>/cache/aux.parquet
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

AUX_VERSION = "2"


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True, type=Path)
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--face-providers", default="CPUExecutionProvider",
                    help="onnxruntime-gpu needs cuDNN on the library path; CPU is fast enough here")
    ap.add_argument("--det-size", type=int, default=640)
    a = ap.parse_args(argv)

    import cv2
    import numpy as np
    import pandas as pd

    items = json.loads(a.items.read_text())
    old = pd.read_parquet(a.cache) if a.cache.is_file() else pd.DataFrame()
    done = set()
    if len(old):
        done = set(old.loc[old["aux_version"] == AUX_VERSION, "sha256"])
    todo = [it for it in items if it["sha256"] not in done]
    log(f"aux: {len(todo)} new of {len(items)}")
    if not todo:
        return

    import insightface
    from insightface.app import FaceAnalysis
    fa = FaceAnalysis(name="buffalo_l", providers=a.face_providers.split(","),
                      allowed_modules=["detection", "recognition"])
    fa.prepare(ctx_id=0, det_size=(a.det_size, a.det_size))
    ocr = None
    if any(it.get("ocr") for it in todo):
        from paddleocr import PaddleOCR
        ocr = PaddleOCR(use_doc_orientation_classify=False, use_doc_unwarping=False,
                        use_textline_orientation=False, lang="en",
                        enable_mkldnn=False)  # paddle 3.3 CPU oneDNN fails on PP-OCRv6
    versions = {"insightface": insightface.__version__}
    try:
        import paddleocr
        versions["paddleocr"] = paddleocr.__version__
    except Exception:
        pass

    rows, t0 = [], time.time()
    for n, it in enumerate(todo, 1):
        r = dict(sha256=it["sha256"], aux_version=AUX_VERSION, face_n=None, face_det_score=np.nan,
                 face_area_frac=np.nan, face_emb=None, ocr_text=None, ocr_n=None,
                 ocr_score_mean=np.nan, aux_errors="[]", aux_versions=json.dumps(versions))
        errs = []
        try:
            img = cv2.imread(it["path"], cv2.IMREAD_COLOR)
            faces = fa.get(img)
            r["face_n"] = len(faces)
            if faces:
                f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                r["face_det_score"] = float(f.det_score)
                r["face_area_frac"] = float((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])
                                            / (img.shape[0] * img.shape[1]))
                e = f.normed_embedding
                r["face_emb"] = [float(x) for x in e]
        except Exception as e:  # noqa: BLE001
            errs.append(f"face: {e}")
        if it.get("ocr") and ocr is not None:
            try:
                res = list(ocr.predict(it["path"]))[0]
                texts, scores = list(res["rec_texts"]), list(res["rec_scores"])
                boxes = [list(map(float, b)) for b in res["rec_boxes"]]
                lines = sorted(zip(boxes, texts, scores), key=lambda t: (round(t[0][1] / 40), t[0][0]))
                r["ocr_text"] = " ".join(t for _, t, _ in lines)
                r["ocr_n"] = len(lines)
                r["ocr_score_mean"] = float(np.mean(scores)) if scores else np.nan
            except Exception as e:  # noqa: BLE001
                errs.append(f"ocr: {e}")
        r["aux_errors"] = json.dumps(errs)
        rows.append(r)
        if n % 50 == 0:
            log(f"  {n}/{len(todo)} ({time.time() - t0:.0f}s)")
    new = pd.DataFrame(rows)
    out = pd.concat([old[~old["sha256"].isin(new["sha256"])] if len(old) else old, new], ignore_index=True)
    a.cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.cache.with_name(a.cache.stem + ".tmp.parquet")
    out.to_parquet(tmp, index=False)
    tmp.replace(a.cache)
    log(f"aux: wrote {len(new)} rows to {a.cache}")


if __name__ == "__main__":
    main()
