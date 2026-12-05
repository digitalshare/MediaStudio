#!/bin/bash
# Runs on the spike machine: installs Blender (bpy), fetches a real splat scene, renders, uploads.
# usage: run_on_instance.sh s3://bucket [--gpu]
set -x
B=$1; shift; EXTRA="$*"
curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH=/root/.local/bin:$PATH
uv venv -q --python 3.11 /opt/venv && uv pip install -q --python /opt/venv/bin/python bpy numpy pillow
PY=/opt/venv/bin/python
nproc; free -g; nvidia-smi || true

# 1. synthetic check at a larger size than the local run
$PY run_compare.py --n 200000 --res 768 --samples 16 --out out/compare
aws s3 sync out $B/results --only-show-errors

# 2. a real captured scene: first source that downloads wins
mkdir -p data
for u in \
  https://huggingface.co/cakewalk/splat-data/resolve/main/garden.splat \
  https://huggingface.co/cakewalk/splat-data/resolve/main/bicycle.splat \
  https://huggingface.co/cakewalk/splat-data/resolve/main/train.splat \
  https://huggingface.co/datasets/dylanebert/3dgs/resolve/main/bonsai/point_cloud/iteration_7000/point_cloud.ply ; do
  f=data/$(basename $u)
  if curl -fL --retry 2 -o $f "$u" && [ $(stat -c %s $f) -gt 1000000 ]; then echo "SCENE $u" | tee out/scene_source.txt; SCENE=$f; break; fi
  rm -f $f
done
if [ -n "$SCENE" ]; then
  $PY run_real.py $SCENE --res 640 --samples 8 --views 4 --out out/real $EXTRA
else
  echo "no real scene could be downloaded" | tee out/scene_source.txt
fi
aws s3 sync out $B/results --only-show-errors

# 3. the mixed splat + CG shot at full HD
$PY run_hero.py --n 200000 --res 1920x1080 --samples 32 --out out/hero $EXTRA
aws s3 sync out $B/results --only-show-errors
echo DONE > out/DONE && aws s3 cp out/DONE $B/results/DONE
