#!/usr/bin/env python3
"""Run one ai-toolkit job with sdtrain's additions, leaving ai-toolkit's files untouched.

Started by the unit `python3 -m sdtrain render` prints, with ai-toolkit's venv python and ai-toolkit's
directory as the working directory:

  <ai-toolkit>/venv/bin/python <repo>/sdtrain/backends/ai_toolkit_entry.py --run-dir <run dir> \\
      [--refuse-if-active <system unit>]... <run dir>/job.yaml

What it adds before handing over to ai-toolkit's own run.py (same process, so every patch applies):

1. LR schedules: `train.lr_scheduler: sdtrain_cosine_restarts_warmup_min_lr | sdtrain_constant` map to
   sdtrain/core/lr_schedules.py (warm-up + cosine with hard restarts + floor; step_offset). It wraps
   toolkit.scheduler.get_lr_scheduler before jobs.process.BaseSDTrainProcess imports it by name; every
   other scheduler name goes to ai-toolkit unchanged. Stock run.py rejects these names (no silent fallback).
2. Grad metrics: ai-toolkit discards accelerator.clip_grad_norm_'s result. The wrapper logs musubi's
   --log_grad_metrics keys (grad/norm = total L2 before clipping, grad/mean_norm, grad/max) to W&B on the
   same step as ai-toolkit's learning_rate and loss/loss.
3. Timestep sampling: `train.timestep_type: sdtrain_ideogram4_shift` (musubi's ideogram4_shift) and
   `sdtrain_ideogram46_official` (Ideogram 4.6's own LoRA recipe), both in sdtrain/core/timesteps.py: it wraps
   CustomFlowMatchEulerDiscreteScheduler.set_train_timesteps, which BaseSDTrainProcess calls every step with
   the batch latents, and fills the scheduler's 1000 train timesteps with fresh draws of 1000·t,
   t = sigmoid(base_mean + 0.5·ln(pixels/512²) + std·z), pixels from the latent grid (16 px per token);
   base_mean/std 0/1.5 (musubi) or 1.0/1.0 (official). The `balanced` index sampler then picks one of them: a
   draw from that distribution. Other timestep types go to ai-toolkit unchanged; stock ai-toolkit raises on ours.
4. Run bookkeeping like the musubi launcher: run.log in the run dir (an old one is moved aside), lines
   `=== <time> start|train|DONE|FAILED <name>`, a DONE or FAILED file, the W&B key from ~/.netrc for
   WANDB_BASE_URL's host (never printed), and an optional refusal while a GPU-sharing unit is active.
   DONE needs the final LoRA file; a stopped or crashed job is FAILED.

Exit codes: 0 done; 1 training failed; 2 bad arguments or job file; 3 a refused unit is active; 7 no W&B key.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import netrc
import os
import runpy
import subprocess
import sys
import traceback
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if sys.path and os.path.abspath(sys.path[0] or os.getcwd()) == HERE:
    sys.path.pop(0)  # never shadow ai-toolkit modules with this folder's files

SCHEDULERS = ("sdtrain_cosine_restarts_warmup_min_lr", "sdtrain_constant")
TIMESTEP_TYPES = ("sdtrain_ideogram4_shift", "sdtrain_ideogram46_official")  # sdtrain_ + timesteps.DISTS key


def say(msg: str) -> None:
    print(f"=== {datetime.datetime.now().astimezone().isoformat(timespec='seconds')} {msg}", flush=True)


def wandb_key_from_netrc() -> bool:
    """Set WANDB_API_KEY from ~/.netrc for WANDB_BASE_URL's host unless it is set. False when none is found."""
    if os.environ.get("WANDB_API_KEY"):
        return True
    host = urllib.parse.urlparse(os.environ.get("WANDB_BASE_URL", "https://api.wandb.ai")).netloc
    try:
        auth = netrc.netrc().authenticators(host)
    except (FileNotFoundError, netrc.NetrcParseError):
        auth = None
    if not auth or not auth[2]:
        return False
    os.environ["WANDB_API_KEY"] = auth[2]
    return True


def register_schedulers() -> None:
    import toolkit.scheduler as ts

    if REPO not in sys.path:
        sys.path.append(REPO)  # after ai-toolkit's own paths
    from sdtrain.core import lr_schedules as L

    original = ts.get_lr_scheduler

    def get_lr_scheduler(name, optimizer, **kwargs):
        if name not in SCHEDULERS:
            return original(name, optimizer, **kwargs)
        kwargs.pop("total_iters", None)  # BaseSDTrainProcess adds it for its own schedulers
        if name == "sdtrain_constant":
            return L.ConstantOffsetLR(optimizer, **kwargs)
        return L.CosineRestartsWarmupMinLR(optimizer, **kwargs)

    ts.get_lr_scheduler = get_lr_scheduler
    loaded = sys.modules.get("jobs.process.BaseSDTrainProcess")
    if loaded is not None:  # imported early by something: patch its by-name copy too
        loaded.get_lr_scheduler = get_lr_scheduler


def register_timesteps() -> None:
    """Teach ai-toolkit's flow-match scheduler our timestep types (see the module docstring, point 3)."""
    import toolkit.samplers.custom_flowmatch_sampler as cfs

    if REPO not in sys.path:
        sys.path.append(REPO)
    from sdtrain.core import timesteps as T

    cls = cfs.CustomFlowMatchEulerDiscreteScheduler
    original = cls.set_train_timesteps
    if getattr(original, "sdtrain", False):
        return
    first = []

    def set_train_timesteps(self, num_timesteps, device, timestep_type="linear", latents=None, patch_size=1):
        if timestep_type not in TIMESTEP_TYPES:
            return original(self, num_timesteps, device, timestep_type=timestep_type, latents=latents,
                            patch_size=patch_size)
        import torch

        if latents is None:
            raise ValueError(f"{timestep_type} needs the batch latents to size its distribution")
        if getattr(self, "fixed_train_sigmas", None) is not None:
            raise ValueError(f"{timestep_type} cannot be used with fixed_train_sigmas")
        grid_h, grid_w = int(latents.shape[-2]), int(latents.shape[-1])
        pixels = T.pixels_for_grid(grid_h, grid_w)
        dist = T.DISTS[timestep_type[len("sdtrain_"):]]
        u = torch.rand((num_timesteps,), dtype=torch.float64)  # seeded like the rest of training
        t = dist.torch_t(u, pixels).float()
        timesteps, _ = torch.sort(t * 1000.0, descending=True)
        self.timestep_type = timestep_type
        self.timesteps = timesteps.to(device=device)
        if not first:  # once: the first batch's grid
            first.append(True)
            print(f"timestep_type {timestep_type}: grid {grid_h}x{grid_w} -> {pixels} px, logit mean "
                  f"{dist.mean(pixels):.3f}, std {dist.std}, share t>0.5 {dist.share(pixels, above=0.5):.3f}, "
                  f"t<0.2 {dist.share(pixels, below=0.2):.4f}", flush=True)
        return self.timesteps

    set_train_timesteps.sdtrain = True
    cls.set_train_timesteps = set_train_timesteps


def grad_metrics(params) -> dict:
    """musubi's collect_grad_metrics: total L2 norm, mean per-parameter norm, max |element|."""
    import torch

    grads = [p.grad.detach() for p in params if p.grad is not None]
    if not grads:
        return {}
    per_norm = torch.stack([g.float().norm() for g in grads])
    return {"grad/norm": per_norm.norm().item(), "grad/mean_norm": per_norm.mean().item(),
            "grad/max": torch.stack([g.abs().max().float() for g in grads]).max().item()}


def add_grad_logging() -> None:
    import accelerate
    import torch

    original = accelerate.Accelerator.clip_grad_norm_

    def clip_grad_norm_(self, parameters, max_norm, norm_type=2):
        params = [parameters] if isinstance(parameters, torch.Tensor) else list(parameters)
        metrics = grad_metrics(params)
        if metrics:
            try:
                import wandb
                if wandb.run is not None:
                    wandb.log(metrics, commit=False)  # ai-toolkit commits the step after logging its own keys
            except ImportError:
                pass
        return original(self, params, max_norm, norm_type)

    accelerate.Accelerator.clip_grad_norm_ = clip_grad_norm_


def read_job(path: str) -> dict:
    import yaml

    with open(path, encoding="utf-8") as fh:
        job = yaml.safe_load(fh)
    proc = job["config"]["process"][0]
    return {"name": job["config"]["name"], "save_root": os.path.join(proc["training_folder"], job["config"]["name"]),
            "scheduler": proc.get("train", {}).get("lr_scheduler"),
            "timestep_type": proc.get("train", {}).get("timestep_type"),
            "arch": proc.get("model", {}).get("arch", "")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job", help="the rendered job YAML")
    ap.add_argument("--run-dir", required=True, help="run.log, DONE / FAILED and the job live here")
    ap.add_argument("--refuse-if-active", action="append", default=[], metavar="UNIT",
                    help="abort when this system unit is active (GPU sharing)")
    args = ap.parse_args(argv)

    os.makedirs(args.run_dir, exist_ok=True)
    log_path = os.path.join(args.run_dir, "run.log")
    if os.path.exists(log_path) and os.path.getsize(log_path):  # one attempt per log
        os.rename(log_path, f"{log_path}.{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}")
    for marker in ("DONE", "FAILED"):
        if os.path.exists(os.path.join(args.run_dir, marker)):
            os.remove(os.path.join(args.run_dir, marker))
    fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    sys.stdout = os.fdopen(1, "w", buffering=1, closefd=False)
    sys.stderr = os.fdopen(2, "w", buffering=1, closefd=False)

    def fail(code: int, why: str, name: str = "") -> int:
        print(why, flush=True)
        say(f"FAILED {name}".rstrip())
        open(os.path.join(args.run_dir, "FAILED"), "w").close()
        return code

    try:
        job = read_job(args.job)
    except Exception as e:  # noqa: BLE001 - report any unreadable job the same way
        return fail(2, f"cannot read job {args.job}: {e}")
    name = job["name"]
    with open(args.job, "rb") as fh:
        md5 = hashlib.md5(fh.read()).hexdigest()
    say(f"start {name} job={args.job} md5={md5[:8]} cwd={os.getcwd()}")
    if os.path.basename(os.path.normpath(args.run_dir)) != name:
        return fail(2, f"run dir {args.run_dir} is not named after the job ({name})", name)
    if job["scheduler"] in SCHEDULERS:
        print(f"lr_scheduler {job['scheduler']}: sdtrain schedule (sdtrain/core/lr_schedules.py)", flush=True)
    if job["timestep_type"] in TIMESTEP_TYPES:
        if not str(job["arch"]).startswith("ideogram4"):
            return fail(2, f"timestep_type {job['timestep_type']} is defined for Ideogram 4 latents, not arch "
                           f"{job['arch']!r}", name)
        print(f"timestep_type {job['timestep_type']}: sdtrain sampling (sdtrain/core/timesteps.py)", flush=True)
    for unit in args.refuse_if_active:
        try:
            state = subprocess.run(["systemctl", "is-active", unit], capture_output=True, text=True).stdout.strip()
        except OSError as e:
            return fail(3, f"cannot check {unit} ({e}), abort", name)
        if state == "active":
            return fail(3, f"{unit} is active, abort (GPU sharing)", name)
    if not wandb_key_from_netrc():
        return fail(7, f"no W&B credential for {os.environ.get('WANDB_BASE_URL', 'the default host')} in "
                       f"~/.netrc, abort", name)

    # run.py's own environment defaults, set before our early torch / diffusers imports.
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "0")
    os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
    os.environ["DISABLE_TELEMETRY"] = "YES"
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    sys.path.insert(0, os.getcwd())
    run_py = os.path.join(os.getcwd(), "run.py")
    if not os.path.exists(run_py):
        return fail(2, f"no run.py in {os.getcwd()}: the working directory must be ai-toolkit's", name)

    say(f"train {name}")
    try:
        register_schedulers()
        register_timesteps()
        add_grad_logging()
        sys.argv = [run_py, args.job]
        runpy.run_path(run_py, run_name="__main__")
    except SystemExit as e:
        if e.code not in (0, None):
            return fail(1, f"TRAIN EXIT {e.code}", name)
    except BaseException:  # noqa: BLE001 - any failure (incl. KeyboardInterrupt) marks the run FAILED
        traceback.print_exc()
        return fail(1, "TRAIN EXIT 1", name)
    final = os.path.join(job["save_root"], f"{name}.safetensors")
    if not os.path.exists(final):
        return fail(1, f"no final LoRA {final}: the job stopped before the end", name)
    say(f"DONE {name}")
    open(os.path.join(args.run_dir, "DONE"), "w").close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
