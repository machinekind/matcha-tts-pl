#!/bin/bash
# VoxCPM2 (OpenBMB, Apache-2.0, 2B, 30 languages incl. Polish, 48 kHz) ; arm64 Python 3.11 on a Mac (on Linux use any CPython 3.11)
set -euo pipefail
cd "$(dirname "$0")"
UV=${UV:-uv}   # on Apple silicon ask explicitly for the arm64 Python
$UV venv --python cpython-3.11-macos-aarch64-none .venv
$UV pip install --python .venv/bin/python voxcpm soundfile huggingface_hub
.venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
print(snapshot_download("openbmb/VoxCPM2", local_dir="models/VoxCPM2"))
PY
du -sh models/VoxCPM2
.venv/bin/pip show voxcpm 2>/dev/null | head -3 || .venv/bin/python -c "import voxcpm,sys;print(voxcpm.__file__)"
echo VOXCPM_SETUP_DONE
