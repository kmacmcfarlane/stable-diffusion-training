#!/bin/bash
# Watch a training run on a remote host (standard practice: every run is watched).
#   watch_run.sh startup HOST RUN_DIR UNIT   # eager: poll every 20 s until training has taken
#                                            # >= 20 steps (prints s/it, loss, VRAM) or failed
#   watch_run.sh done    HOST RUN_DIR UNIT   # poll every 4 min until RUN_DIR/DONE or the unit stops
# Run it as a background command so the session is woken when it exits. Exit 0 = healthy/done,
# 1 = failed or stopped early, 2 = timed out (still running).
set -u
MODE=$1 HOST=$2 R=$3 UNIT=$4
st() { ssh "$HOST" "test -f $R/FAILED && echo failed || test -f $R/DONE && echo done || (systemctl --user is-active -q $UNIT && echo running || echo stopped)" 2>/dev/null; }
summary() { ssh "$HOST" "grep -E '^===|FAILED|TRAIN EXIT|abort|Traceback|Error|wandb: (Syncing|View)' $R/run.log | tail -8; tail -c 400 $R/run.log | tr '\r' '\n' | grep -E '[0-9]+/[0-9]+ \[' | tail -1; nvidia-smi --query-gpu=memory.used --format=csv,noheader"; }
if [ "$MODE" = startup ]; then
  for i in $(seq 1 180); do   # up to 60 min (caching + base grid come first)
    s=$(st)
    if [ "$s" != running ] && [ -n "$s" ]; then echo "state=$s (before training was confirmed)"; summary; exit 1; fi
    if ssh "$HOST" "grep -qE 'Traceback|TRAIN EXIT|abort' $R/run.log" 2>/dev/null; then echo "error in log"; summary; exit 1; fi
    if ssh "$HOST" "tail -c 2000 $R/run.log | tr '\r' '\n' | grep -qE '^steps: .* (2[0-9]|[3-9][0-9]|[0-9]{3,})/[0-9]+ \['" 2>/dev/null; then echo "training running"; summary; exit 0; fi
    sleep 20
  done
  echo "timeout: training not confirmed"; summary; exit 2
fi
for i in $(seq 1 120); do      # up to 8 h
  s=$(st); [ "$s" = running ] || [ -z "$s" ] || break; sleep 240
done
echo "state=$s"; summary
[ "$s" = done ] && exit 0; [ "$s" = running ] && exit 2; exit 1
