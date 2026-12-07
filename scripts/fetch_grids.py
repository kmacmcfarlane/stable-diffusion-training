#!/usr/bin/env python3
"""Mirror LoRA training runs' evaluation grids from the GPU server as JPEG, for grid_review_page.py.

Runs on the workstation and drives the server over ssh (no rsync needed). Two ssh calls:

1. A small Python program, sent on stdin to the server's Python (one with Pillow), converts
   every finished grid PNG that has no up-to-date JPEG into <run>/review-jpg/<tag>/<stem>.jpg
   (RGB, longest side 1024, quality 88), and prints a manifest: per run the JPEGs, the
   grid.json files, e1-prompts.json, and a summary parsed from run.log (the "===" lines and the
   latest step / average loss). PNGs written in the last 30 s are skipped as still in progress.
   It writes nothing else on the server.
2. Only the files that are new or changed (size or mtime) are streamed back in one tar.

Local layout (OUT_DIR, e.g. the spike's lora-runs/ folder):

  OUT_DIR/<run>/e1-prompts.json   OUT_DIR/<run>/summary.json
  OUT_DIR/<run>/<tag>/<prompt>__s<seed>__<preset>.jpg   OUT_DIR/<run>/<tag>/grid.json

Tags: "base" (the run's grid-base link, or the shared base grid named in run.log while the link
does not exist yet), then every folder under <run>/grids/ (step00500 ... final).

  fetch_grids.py --host <server> --remote-root <runs_dir> --remote-python <python_with_pillow> \
      --out <out_dir> [RUN ...]

Re-running fetches only what is new. Read-only on the server apart from review-jpg/.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path

REMOTE = r'''
import json, os, re, sys, time, tarfile
from pathlib import Path
REQ = json.loads(__REQ__)
root = Path(os.path.expanduser(REQ["root"]))

def summary(rd):
    s = {"events": [], "step": None, "total_steps": None, "loss": None, "done": (rd / "DONE").exists()}
    log = rd / "run.log"
    if not log.is_file():
        return s
    text = log.read_text(errors="replace")
    for line in re.split(r"[\r\n]+", text):
        if line.startswith("==="):
            s["events"].append(line[3:].strip()[:500])
    # musubi/accelerate progress bar: "steps: ..| 480/4000 [.., avr_loss=0.0912]"
    for m in re.finditer(r"steps:[^\r\n]*?(\d+)/(\d+) \[[^\]\r\n]*?avr_loss=([0-9.eE+-]+)", text):
        s["step"], s["total_steps"], s["loss"] = int(m.group(1)), int(m.group(2)), float(m.group(3))
    trained = any(re.search(r"\bgrid step \d+|\bDONE\b", e) for e in s["events"])
    s["final_loss"] = s["loss"] if trained else None
    return s

def tags(rd):
    out = []
    base = rd / "grid-base"
    if not base.is_dir():
        log = rd / "run.log"
        hs = re.findall(r"base grid \(phrase ([0-9a-f]+)\)", log.read_text(errors="replace")) if log.is_file() else []
        base = root / "base-grids" / hs[-1] / "base" if hs else None
    if base is not None and base.is_dir():
        out.append(("base", base))
    g = rd / "grids"
    if g.is_dir():
        out += [(d.name, d) for d in sorted(g.iterdir()) if d.is_dir()]
    return out

def convert(png, jpg):
    from PIL import Image
    with Image.open(png) as im:
        im = im.convert("RGB")
        im.thumbnail((REQ["max_side"], REQ["max_side"]), Image.LANCZOS)
        tmp = jpg.with_name(jpg.name + ".tmp")
        im.save(tmp, "JPEG", quality=REQ["quality"], optimize=True)
    os.replace(tmp, jpg)

def scan():
    now, man = time.time(), {}
    for rd in sorted(p for p in root.iterdir() if p.is_dir()):
        if not (rd / "e1-prompts.json").is_file() or (REQ["runs"] and rd.name not in REQ["runs"]):
            continue
        files, pending, made = [], 0, 0
        files.append(["e1-prompts.json", str(rd / "e1-prompts.json")])
        for tag, src in tags(rd):
            od = rd / "review-jpg" / tag
            for png in sorted(src.glob("*.png")):
                st = png.stat()
                if now - st.st_mtime < REQ["settle"]:
                    pending += 1
                    continue
                jpg = od / (png.stem + ".jpg")
                if not (jpg.exists() and jpg.stat().st_mtime >= st.st_mtime):
                    od.mkdir(parents=True, exist_ok=True)
                    convert(png, jpg)
                    made += 1
                files.append([f"{tag}/{jpg.name}", str(jpg)])
            if (src / "grid.json").is_file():
                files.append([f"{tag}/grid.json", str(src / "grid.json")])
        out = []
        for rel, path in files:
            st = os.stat(path)
            out.append([rel, path, st.st_size, int(st.st_mtime)])
        man[rd.name] = {"files": out, "summary": summary(rd), "pending": pending, "converted": made}
    return man

if REQ["mode"] == "scan":
    sys.stdout.write(json.dumps(scan()))
else:
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as tf:
        for arc, path in REQ["send"]:
            tf.add(path, arcname=arc, recursive=False)
'''


def remote(a, req: dict) -> bytes:
    prog = REMOTE.replace("__REQ__", repr(json.dumps(req)))
    cmd = ["ssh", "-o", "BatchMode=yes", a.host, f"{a.remote_python} -"]
    p = subprocess.run(cmd, input=prog.encode(), capture_output=True)
    if p.returncode:
        sys.exit(f"remote step failed ({p.returncode}):\n{p.stderr.decode(errors='replace')}")
    return p.stdout


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--host", required=True, help="ssh destination of the GPU server")
    ap.add_argument("--remote-root", required=True, help="runs directory on the server (~ allowed)")
    ap.add_argument("--remote-python", required=True, help="python with Pillow on the server (~ allowed)")
    ap.add_argument("--out", required=True, help="local mirror directory (e.g. <spike>/lora-runs)")
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--quality", type=int, default=88)
    ap.add_argument("--settle", type=int, default=30, help="skip PNGs modified in the last N seconds")
    ap.add_argument("runs", nargs="*", help="run names (default: every run with an e1-prompts.json)")
    a = ap.parse_args()
    if any(c in a.remote_python for c in ";|&$`\n"):
        sys.exit("--remote-python must be a plain path")
    out = Path(a.out)
    base = {"root": a.remote_root, "runs": a.runs, "max_side": a.max_side, "quality": a.quality, "settle": a.settle}
    man = json.loads(remote(a, {**base, "mode": "scan"}))

    send, want = [], {}
    for run, info in man.items():
        rdir = out / run
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "summary.json").write_text(json.dumps({"run": run, **info["summary"]}, indent=1))
        for rel, path, size, mtime in info["files"]:
            if rel.startswith("/") or ".." in Path(rel).parts:
                continue
            local = rdir / rel
            if local.exists() and local.stat().st_size == size and int(local.stat().st_mtime) == mtime:
                continue
            arc = f"{run}/{rel}"
            send.append([arc, path])
            want[arc] = (local, mtime)
        print(f"{run}: {len(info['files'])} files on server, {len([k for k in want if k.startswith(run + '/')])} new, "
              f"{info['converted']} converted now, {info['pending']} PNG(s) still being written; "
              f"step {info['summary']['step']}/{info['summary']['total_steps']} loss {info['summary']['loss']}")
    if not send:
        print("nothing new")
        return
    data = remote(a, {**base, "mode": "send", "send": send})
    got = 0
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tf:
        for m in tf:
            if m.name not in want or not m.isfile():  # only the files asked for, at paths computed here
                continue
            local, mtime = want[m.name]
            local.parent.mkdir(parents=True, exist_ok=True)
            tmp = local.with_name(local.name + ".part")
            with tf.extractfile(m) as src, open(tmp, "wb") as dst:
                dst.write(src.read())
            os.utime(tmp, (mtime, mtime))
            os.replace(tmp, local)
            got += 1
    print(f"fetched {got}/{len(send)} files into {out}")


if __name__ == "__main__":
    main()
