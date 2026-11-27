#!/bin/bash
# MOSS-TTS (OpenMOSS, Apache-2.0) teacher setup on GPU 1 only; everything under /root/tts-moss
set -euo pipefail
cd /root/tts-moss
export HF_HOME=/root/tts-moss/hf CUDA_VISIBLE_DEVICES=1
[ -d MOSS-TTS ] || git clone https://github.com/OpenMOSS/MOSS-TTS.git
cd MOSS-TTS && git log -1 --format="%h %ci"
[ -d .venv ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --torch-backend cu128 -e ".[torch-runtime]" soundfile librosa
.venv/bin/python - <<"PY"
from huggingface_hub import snapshot_download
for r in ["OpenMOSS-Team/MOSS-TTS-v1.5", "OpenMOSS-Team/MOSS-Audio-Tokenizer", "OpenMOSS-Team/MOSS-VoiceGenerator"]:
    print(r, snapshot_download(r), flush=True)
PY
.venv/bin/python -c "import torch;print(torch.__version__, torch.cuda.get_device_name(0))"
du -sh /root/tts-moss/hf
echo MOSS_SETUP_DONE
