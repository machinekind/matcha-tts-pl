#!/usr/bin/env bash
# Źródło (source) dla setup_*_env.sh: zapewnia funkcję make_venv DIR, która tworzy venv z Pythonem 3.12
# MAJĄCYM nagłówki (Python.h). Systemowy python3.12 na DGX nie ma python3.12-dev (brak sudo) ->
# używamy uv (pip --user) i jego standalone CPython, który nagłówki ma.
export PATH="$HOME/.local/bin:$PATH"
_has_headers() { "$1" -c 'import sysconfig,os,sys; sys.exit(0 if os.path.exists(os.path.join(sysconfig.get_paths()["include"],"Python.h")) else 1)' 2>/dev/null; }
make_venv() {
  local dir=$1
  if _has_headers python3; then
    python3 -m venv "$dir"
  else
    command -v uv >/dev/null || pip3 install --user -q --break-system-packages uv  # PEP 668: tylko ~/.local
    uv python install 3.12 -q
    uv venv --seed -q -p 3.12 "$dir"
  fi
  _has_headers "$dir/bin/python" || { echo "venv $dir: brak Python.h"; return 1; }
  echo "venv $dir: $("$dir/bin/python" --version) ($("$dir/bin/python" -c 'import sys;print(sys.base_prefix)'))"
}
