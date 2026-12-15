"""Sample and training telemetry: python -m telemetry <command> --config <paths.json> [...]

  images    per-render metrics for the configured runs/studies (idempotent by sha256)
  training  per-save LoRA stats for the configured runs
  analyze   join with the operator verdicts, correlations, plots, report
  wandb     upload LoRA stats and per-checkpoint image means into each run's W&B run
  balance   dataset-balance clustering of the training images (private outputs)
  all       images + training + analyze

Run from the directory that contains the telemetry package (scripts/ in the repo).
"""
from __future__ import annotations

import argparse
import sys

from telemetry.config import Config


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m telemetry", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["images", "training", "analyze", "wandb", "balance", "all"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs", nargs="*", help="override the config's run list")
    ap.add_argument("--studies", nargs="*", help="override the config's study list")
    ap.add_argument("--skip-aux", action="store_true", help="images: skip the face/OCR pass")
    ap.add_argument("--dry-run", action="store_true", help="wandb: print what would be logged")
    a = ap.parse_args(argv)
    cfg = Config(a.config)
    runs = a.runs if a.runs is not None else cfg.get("runs", [])
    studies = a.studies if a.studies is not None else cfg.get("studies", [])

    if a.command in ("images", "all"):
        from telemetry import images
        images.main(cfg, runs, studies, skip_aux=a.skip_aux)
    if a.command in ("training", "all"):
        from telemetry import lora_stats
        for run in runs:
            lora_stats.main(["--lora-dir", str(cfg.p("lora_root") / run),
                             "--out", str(cfg.data_root / "training" / f"{run}.parquet")])
    if a.command in ("analyze", "all"):
        from telemetry import analyze
        analyze.main(cfg, runs)
    if a.command == "wandb":
        from telemetry import wandb_upload
        wandb_upload.main(cfg, runs, dry_run=a.dry_run)
    if a.command == "balance":
        from telemetry import balance
        balance.main(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
