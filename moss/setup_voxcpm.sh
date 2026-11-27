#!/bin/bash
# VoxCPM2 (OpenBMB, Apache-2.0) on GPU 1 for the E77-moss side-by-side; own venv, nothing system-wide
set -euo pipefail
cd /root/tts-moss/voxcpm
export HF_HOME=/root/tts-moss/hf
[ -d .venv ] || uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python --torch-backend cu128 voxcpm==2.0.3 soundfile librosa
.venv/bin/python -c 'from huggingface_hub import snapshot_download;print(snapshot_download("openbmb/VoxCPM2"))'
.venv/bin/python -c 'import torch;print(torch.__version__, torch.cuda.is_available())'
echo VOX_SETUP_DONE
