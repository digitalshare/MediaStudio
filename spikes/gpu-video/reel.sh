#!/usr/bin/env bash
# Side-by-side reel: Luma Ray 2 | Wan 2.2 I2V (same inputs) | VACE with the Blender control,
# finished at 1080p 24 fps. Each panel 640x360, 5 s per shot.
#   bash spikes/gpu-video/reel.sh out/bake/reel.mp4
set -euo pipefail
out=${1:-out/bake/reel.mp4}
V=out/bake/variants
font=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
tmp=$(mktemp -d)
parts=()
for s in sh_001_020 sh_002_040 sh_002_060 sh_002_110; do
  fin=$(ls out/bake/$s/*_x1080_24fps.mp4 | head -1)
  label() { echo "fps=24,scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:-1:-1,setsar=1,drawtext=fontfile=$font:text='$1':x=12:y=12:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.5:boxborderw=6"; }
  ffmpeg -v error -y -t 5 -i "$V/luma/$s.mp4" -t 5 -i "$V/wan_i2v/$s.mp4" -t 5 -i "$fin" \
    -filter_complex "[0:v]$(label "Luma Ray 2  $s")[a];[1:v]$(label 'Wan 2.2 I2V')[b];[2:v]$(label 'Wan VACE + Blender control, SeedVR2 1080p')[c];[a][b][c]hstack=3,trim=duration=5[v]" \
    -map "[v]" -an -c:v libx264 -crf 18 -pix_fmt yuv420p "$tmp/$s.mp4"
  parts+=("file '$tmp/$s.mp4'")
done
printf '%s\n' "${parts[@]}" > "$tmp/list.txt"
ffmpeg -v error -y -f concat -safe 0 -i "$tmp/list.txt" -c copy "$out"
echo "$out"
