#!/bin/bash
# Matcha-TTS training env for the v4 overnight run (own venv; uses the system libespeak-ng.so.1, no packages installed)
set -euo pipefail
cd /root/tts-matcha
[ -d .venv ] || uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python --torch-backend cu128 torch torchaudio
uv pip install --python .venv/bin/python -r tts-pl/matcha_patch/requirements_min.txt "setuptools<81"
cd Matcha-TTS && ../.venv/bin/python -m pip --version >/dev/null 2>&1 || true
uv pip install --python ../.venv/bin/python --no-deps --no-build-isolation -e .
../.venv/bin/python ../tts-pl/scripts/patch_matcha.py ../tts-pl
export PHONEMIZER_ESPEAK_LIBRARY=/usr/lib/x86_64-linux-gnu/libespeak-ng.so.1 ESPEAK_DATA_PATH=/usr/lib/x86_64-linux-gnu/espeak-ng-data
../.venv/bin/python -c "import torch;print(torch.__version__, torch.cuda.is_available())"
../.venv/bin/python -c "from matcha.text.cleaners import polish_mixed_cleaners as c; print(c(\"Po {meeting}u wyślę ci {feedback}, a w {weekend} zrobię {update}.\"))"
echo MATCHA_SETUP_DONE
