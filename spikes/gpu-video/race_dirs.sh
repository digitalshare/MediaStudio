#!/bin/sh
# Gather the race clips into out/race/<model>/<shot>.mp4 (newest clip of each), for score_clips.py.
cd "$(dirname "$0")/../.." || exit 1
for m in luma:luma_still ltx:ltx_i2v_7__clip fun:fun_7__clip hunyuan:hunyuan_7__clip \
         wan_i2v:i2v_still_7__clip vace:vace_pose_ref_first_7__clip \
         layout:ltx_layout-to-render-1.0_clay_7__clip \
         ingredients:ltx_ingredients-0.9_ref_7__clip stack:ltx_stack_7__clip \
         stack_i0.75:ltx_stack_i0.75_7__clip; do
  name=${m%%:*}; pat=${m#*:}; mkdir -p "out/race/$name"
  for d in out/bake2/sh_*; do
    s=$(basename "$d"); c=$(ls -t "$d/${s}_${pat}"*.mp4 2>/dev/null | head -1)
    [ -n "$c" ] && ln -sfn "$(realpath "$c")" "out/race/$name/$s.mp4"
  done
done
for m in out/race/*; do echo "$(basename "$m"): $(ls "$m" | sed 's/.mp4//' | tr '\n' ' ')"; done
