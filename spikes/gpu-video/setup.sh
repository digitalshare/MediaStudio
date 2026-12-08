#!/bin/bash
# Runs on the GPU lab machine as root: installs ComfyUI as a service on 127.0.0.1:8188.
# Idempotent: safe to run again after a stop and start.
set -euxo pipefail
export HOME=/root DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y git ffmpeg unzip libgl1 libglib2.0-0 python3-venv
command -v aws || { curl -sS https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip -o /tmp/awscli.zip && unzip -qo /tmp/awscli.zip -d /tmp && /tmp/aws/install; }
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=/root/.local/bin:$PATH

C=/opt/comfy
mkdir -p $C && cd $C
[ -d ComfyUI ] || git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git
[ -d venv ] || uv venv -q --python 3.12 venv
PY=$C/venv/bin/python
uv pip install -q --python $PY torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
uv pip install -q --python $PY -r ComfyUI/requirements.txt
uv pip install -q --python $PY "huggingface_hub[hf_xet]" opencv-python-headless imageio-ffmpeg

cd ComfyUI/custom_nodes
for repo in Kosinkadink/ComfyUI-VideoHelperSuite kijai/ComfyUI-KJNodes Fannovel16/ComfyUI-Frame-Interpolation numz/ComfyUI-SeedVR2_VideoUpscaler; do
  d=$(basename $repo)
  [ -d $d ] || git clone --depth 1 https://github.com/$repo.git
  [ -f $d/requirements.txt ] && uv pip install -q --python $PY -r $d/requirements.txt || true
done
cd $C

cat > /etc/systemd/system/comfy.service <<EOF
[Unit]
Description=ComfyUI
After=network-online.target
[Service]
WorkingDirectory=$C/ComfyUI
ExecStart=$PY main.py --listen 127.0.0.1 --port 8188 --output-directory $C/out --input-directory $C/in
Restart=on-failure
[Install]
WantedBy=multi-user.target
EOF
mkdir -p $C/out $C/in
systemctl daemon-reload
systemctl enable --now comfy
systemctl restart comfy
for i in $(seq 1 60); do curl -sf http://127.0.0.1:8188/system_stats >/dev/null && break; sleep 5; done
curl -s http://127.0.0.1:8188/system_stats | head -c 600
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
