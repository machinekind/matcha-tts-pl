#!/usr/bin/env bash
# Idempotentny setup Matcha-TTS: clone + venv (torch cu130, matcha -e --no-deps, requirements_min).
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
source "$HERE/scripts/setup_python.sh"
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu130}
cd "$HERE"
[ -d Matcha-TTS ] || git clone https://github.com/shivammehta25/Matcha-TTS.git
if [ ! -f Matcha-TTS/.venv/.ok ]; then
  ( cd Matcha-TTS \
    && make_venv .venv && source .venv/bin/activate \
    && pip install -q -U pip wheel setuptools \
    && pip install -q torch torchaudio --index-url "$TORCH_INDEX" \
    && pip install -q Cython numpy \
    && pip install -q -e . --no-deps --no-build-isolation \
    && pip install -q -r "$HERE/matcha_patch/requirements_min.txt" \
    && touch .venv/.ok )
fi
source Matcha-TTS/.venv/bin/activate
python3 -c "import torch;assert torch.cuda.is_available(),'torch bez CUDA';print('torch',torch.__version__,torch.cuda.get_device_name(0))"
python3 -c "import matcha, lightning, phonemizer, diffusers, librosa, datasets; print('matcha env OK; lightning', lightning.__version__, 'diffusers', diffusers.__version__, 'datasets', datasets.__version__)"
