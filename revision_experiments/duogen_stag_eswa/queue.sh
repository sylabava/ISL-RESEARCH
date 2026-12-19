#!/bin/bash
# Run every line of a command file with W parallel workers, one GPU per worker (round robin).
# Usage: queue.sh <command file> <workers> <first core>
# Each worker is pinned to 2 CPU cores. Progress: logs/q_<name>/worker*.log, status in logs/q_<name>.status
# Commands must be resumable (duogen_exp.py skips finished jobs), so the queue can be restarted safely.
CMDS=$1; W=$2; CORE0=$3
GPUS=(${GPU_LIST:-0 1 2 4 5 6 7})   # GPU 3 is left out: it is nearly full
NAME=$(basename "$CMDS" .txt)
LOGDIR=logs/q_$NAME; mkdir -p "$LOGDIR"
echo RUNNING > logs/q_$NAME.status
N=$(wc -l < "$CMDS")
for w in $(seq 0 $((W-1))); do
  (
    i=$w
    while [ $i -lt $N ]; do
      cmd=$(sed -n "$((i+1))p" "$CMDS")
      echo "### $cmd" >> "$LOGDIR/worker$w.log"
      CUDA_VISIBLE_DEVICES=${GPUS[$((w % ${#GPUS[@]}))]} taskset -c $((CORE0 + 2*w))-$((CORE0 + 2*w + 1)) $cmd >> "$LOGDIR/worker$w.log" 2>&1 \
        || echo "FAILED: $cmd" >> "$LOGDIR/failed.txt"
      i=$((i + W))
    done
  ) &
done
wait
if [ -s "$LOGDIR/failed.txt" ]; then echo FAILED > logs/q_$NAME.status; else echo DONE > logs/q_$NAME.status; fi
