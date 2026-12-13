#!/usr/bin/env bash
# The race reel: six models from the same still, a 3x2 grid per shot (each panel 640x360,
# 1920x720 in all), 24 fps, as long as the longest clip of the shot (shorter clips hold their
# last frame). Needs out/race/<model>/<shot>.mp4 (race_dirs.sh).
#   bash spikes/gpu-video/race_reel.sh out/race/reel.mp4 sh_001_020 sh_002_040 ...
# Other line-ups: MODELS="layout ingredients stack" NAMES="A|B|C" (three panels in one row,
# four make a 2x2 grid);
# MAXDUR=5.04 cuts every shot to its first 5.04 s.
set -euo pipefail
out=$1; shift
font=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
models=(luma ltx hunyuan wan_i2v vace fun)
names=("Luma Ray 2 (Bedrock)" "LTX-2.5 i2v" "HunyuanVideo 1.5" "Wan 2.2 I2V" "Wan VACE + pose" "Wan Fun Control + pose")
if [ -n "${MODELS:-}" ]; then
  read -ra models <<< "$MODELS"; IFS='|' read -ra names <<< "$NAMES"
fi
tmp=$(mktemp -d)
: > "$tmp/list.txt"
dur() { ffprobe -v error -show_entries format=duration -of csv=p=0 "$1"; }
for s in "$@"; do
  longest=0
  for m in "${models[@]}"; do
    d=$(dur "out/race/$m/$s.mp4"); longest=$(python3 -c "print(max($longest, $d))")
  done
  [ -n "${MAXDUR:-}" ] && longest=$(python3 -c "print(min($longest, $MAXDUR))")
  inputs=(); f=""
  for k in "${!models[@]}"; do
    inputs+=(-i "out/race/${models[$k]}/$s.mp4")
    t="${names[$k]}"; [ "$k" = 0 ] && t="$s   $t"
    f+="[$k:v]fps=24,scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:-1:-1,setsar=1,"
    f+="tpad=stop_mode=clone:stop_duration=20,trim=duration=$longest,"
    f+="drawtext=fontfile=$font:text='$t':x=10:y=10:fontsize=18:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=5[p$k];"
  done
  if [ "${#models[@]}" = 3 ]; then
    f+="[p0][p1][p2]hstack=3[v]"
  elif [ "${#models[@]}" = 4 ]; then
    f+="[p0][p1]hstack=2[top];[p2][p3]hstack=2[bot];[top][bot]vstack=2[v]"
  else
    f+="[p0][p1][p2]hstack=3[top];[p3][p4][p5]hstack=3[bot];[top][bot]vstack=2[v]"
  fi
  ffmpeg -v error -y "${inputs[@]}" -filter_complex "$f" -map "[v]" -an \
    -c:v libx264 -crf 20 -pix_fmt yuv420p "$tmp/$s.mp4"
  echo "file '$tmp/$s.mp4'" >> "$tmp/list.txt"
done
ffmpeg -v error -y -f concat -safe 0 -i "$tmp/list.txt" -c copy "$out"
echo "$out"
