#!/bin/bash
# Watch a training run on a remote host (standard practice: every run is watched).
#   watch_run.sh startup HOST RUN_DIR UNIT [musubi|ai_toolkit]
#       eager: poll every 20 s until training has visibly taken steps (prints s/it, loss, VRAM) or failed
#   watch_run.sh done    HOST RUN_DIR UNIT [musubi|ai_toolkit]
#       poll every 4 min until RUN_DIR/DONE, RUN_DIR/FAILED or the unit stops
# The backend defaults to ai_toolkit when RUN_DIR holds a job.yaml (sdtrain's ai-toolkit runs), else musubi.
# Run it as a background command so the session is woken when it exits. Exit 0 = healthy/done,
# 1 = failed or stopped early, 2 = timed out (still running).
#
# Startup is confirmed by:
#   musubi      a progress line `steps: … k/total [` with k >= 20
#   ai_toolkit  the entry's `=== <time> train <run>` marker, then a progress line `<run>: N%|…| k/total`
#               with k >= 10, or ai-toolkit's `Saving at step`
# Failure: a FAILED file, the unit inactive without DONE, or in the log `Traceback`, `TRAIN EXIT`, `abort`,
# `Error running job:` (ai-toolkit run.py).
set -u
MODE=$1 HOST=$2 R=$3 UNIT=$4 BACKEND=${5:-}
if [ -z "$BACKEND" ]; then
  if ssh "$HOST" "test -f $R/job.yaml" 2>/dev/null; then BACKEND=ai_toolkit; else BACKEND=musubi; fi
fi
case "$BACKEND" in musubi|ai_toolkit) ;; *) echo "unknown backend $BACKEND (musubi | ai_toolkit)"; exit 2 ;; esac
NAME=$(basename "$R")
ERRORS='Traceback|TRAIN EXIT|abort|Error running job:'
if [ "$BACKEND" = ai_toolkit ]; then
  # tqdm line, e.g. "r18-…-ds-v0.3:   1%|▏     | 12/1651 [00:40<1:31:00, …]" (k >= 10)
  STARTED="^=== .* train $NAME\$"
  PROGRESS="(^|[^0-9])$NAME: +[0-9]+%\|.*\| *[1-9][0-9]+/[0-9]+|Saving at step"
else
  STARTED='.'
  PROGRESS='^steps: .* (2[0-9]|[3-9][0-9]|[0-9]{3,})/[0-9]+ \['
fi
st() { ssh "$HOST" "test -f $R/FAILED && echo failed || test -f $R/DONE && echo done || (systemctl --user is-active -q $UNIT && echo running || echo stopped)" 2>/dev/null; }
summary() { ssh "$HOST" "grep -E '^===|FAILED|TRAIN EXIT|abort|Traceback|Error|wandb: (Syncing|View)' $R/run.log | tail -8; tail -c 400 $R/run.log | tr '\r' '\n' | grep -E '[0-9]+/[0-9]+ \[' | tail -1; nvidia-smi --query-gpu=memory.used --format=csv,noheader"; }
if [ "$MODE" = startup ]; then
  for i in $(seq 1 180); do   # up to 60 min (latent / text caching and base grids come first)
    s=$(st)
    if [ "$s" != running ] && [ -n "$s" ]; then echo "state=$s (before training was confirmed)"; summary; exit 1; fi
    if ssh "$HOST" "grep -qE '$ERRORS' $R/run.log" 2>/dev/null; then echo "error in log"; summary; exit 1; fi
    if ssh "$HOST" "grep -qE '$STARTED' $R/run.log && tail -c 4000 $R/run.log | tr '\r' '\n' | grep -qE '$PROGRESS'" 2>/dev/null; then
      echo "training running ($BACKEND)"; summary; exit 0
    fi
    sleep 20
  done
  echo "timeout: training not confirmed"; summary; exit 2
fi
for i in $(seq 1 120); do      # up to 8 h
  s=$(st); [ "$s" = running ] || [ -z "$s" ] || break; sleep 240
done
echo "state=$s"; summary
[ "$s" = done ] && exit 0; [ "$s" = running ] && exit 2; exit 1
