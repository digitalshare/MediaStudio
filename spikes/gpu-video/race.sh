#!/bin/sh
# The model race: every candidate from the same re-lit still of each shot.
# Usage: race.sh "fun hunyuan ltx i2v vace" sh_x=still.png ...
# Runs one after another on the GPU lab (ComfyUI queues); a failure does not stop the rest.
models=$1; shift
B="uv run -q python spikes/gpu-video/bake.py"
for pair in "$@"; do
  s=${pair%%=*}; still=${pair#*=}
  for m in $models; do
    case $m in
      vace) $B vace "$s" --control pose --still "$still" ;;
      *) $B "$m" "$s" --still "$still" ;;
    esac 2>&1 | tail -1 | sed "s/^/[$s $m] /"
  done
done
