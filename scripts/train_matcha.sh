#!/usr/bin/env bash
# Matcha-TTS: setup venv, patch PL, statystyki mel, warm-start z VCTK (weights-only), trening.
# Użycie: DATA=/abs/path/dataset scripts/train_matcha.sh
# Env:
#   N_SPKS       (domyślnie: len(speakers.json))
#   RUN          katalog wyników (domyślnie runs/matcha)
#   WARM_CKPT    checkpoint do warm-startu weights-only (domyślnie checkpoints/matcha_vctk.ckpt, auto-download)
#   RESUME_CKPT  pełny resume (ckpt_path=, ze stanem optymizatora) – wyłącza WARM_CKPT
#   EXTRA        dodatkowe override'y Hydry, np. EXTRA="trainer.max_steps=200 callbacks.model_checkpoint.every_n_epochs=1"
#   TORCH_INDEX  (domyślnie cu130 – działa na GB10 / CUDA 13)
set -euo pipefail

export DATA=${DATA:?ustaw DATA=/abs/path/do/dataset (z prepare_dataset.py)}
HERE=$(cd "$(dirname "$0")/.." && pwd)
export PATH="$HOME/.local/bin:$PATH"
export N_SPKS=${N_SPKS:-$(python3 -c "import json;print(len(json.load(open('$DATA/speakers.json'))))")}
RUN=${RUN:-$HERE/runs/matcha}
MATCHA_DIR=${MATCHA_DIR:-$HERE/Matcha-TTS}   # klon Matcha-TTS (na klastrze: na trwałym storage)
SKIP_VENV=${SKIP_VENV:-}                     # 1: użyj aktywnego venv (dispatcher), nie twórz Matcha-TTS/.venv
START_ARGS=${START_ARGS:-}                   # gotowe override'y startu (payload), zamiast WARM_CKPT/RESUME_CKPT
WARM_CKPT=${WARM_CKPT:-$HERE/checkpoints/matcha_vctk.ckpt}
RESUME_CKPT=${RESUME_CKPT:-}
EXTRA=${EXTRA:-}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu130}
cd "$HERE"
mkdir -p "$RUN" checkpoints

# ---------------------------------------------------------------- setup (raz)
if [ -z "$SKIP_VENV" ]; then
  "$HERE/scripts/setup_matcha_env.sh"
  cd "$MATCHA_DIR" && source .venv/bin/activate
else
  cd "$MATCHA_DIR"
fi
# phonemizer szuka libespeak-ng.so przez ctypes; na Ubuntu bez pakietu -dev jest tylko .so.1
export PHONEMIZER_ESPEAK_LIBRARY=${PHONEMIZER_ESPEAK_LIBRARY:-$(ldconfig -p 2>/dev/null | awk '/libespeak-ng\.so/{print $NF; exit}')}
[ -n "$PHONEMIZER_ESPEAK_LIBRARY" ] || unset PHONEMIZER_ESPEAK_LIBRARY  # phonemizer sam poszuka (np. macOS/homebrew)

# ---------------------------------------------------------------- patch: cleaner + symbols + configi
python3 "$HERE/scripts/patch_matcha.py" "$HERE"
N_VOCAB=$(python3 -c "from matcha.text.symbols import symbols;print(len(symbols))")
echo "n_vocab=$N_VOCAB n_spks=$N_SPKS"
python3 -c "from matcha.text.cleaners import polish_cleaners as c; print(c('Cześć Maciek, nr 5 działa? Wąż i gęś w 2020 r.'))"
python3 "$HERE/scripts/check_phonemes.py" "$DATA/matcha_train.txt" "$DATA/matcha_val.txt" --max "${CHECK_MAX:-5000}"

# ---------------------------------------------------------------- statystyki mel (raz per zbiór)
STATS="$DATA/mel_stats.json"
if [ ! -f "$STATS" ]; then
  rm -f polish_ms.json
  python3 -m matcha.utils.generate_data_statistics -i polish_ms.yaml -b 64 -f
  mv polish_ms.json "$STATS"
fi
MEAN=$(python3 -c "import json;print(json.load(open('$STATS'))['mel_mean'])")
STD=$(python3 -c "import json;print(json.load(open('$STATS'))['mel_std'])")
echo "mel_mean=$MEAN mel_std=$STD"

# ---------------------------------------------------------------- wokoder (uniwersalny, bez treningu)
[ -f "$HERE/checkpoints/g_02500000" ] || wget -q -O "$HERE/checkpoints/g_02500000" \
  https://github.com/shivammehta25/Matcha-TTS-checkpoints/releases/download/v1.0/g_02500000

# ---------------------------------------------------------------- warm-start / resume
if [ -n "$START_ARGS" ]; then
  :
elif [ -n "$RESUME_CKPT" ]; then
  START_ARGS="ckpt_path=$RESUME_CKPT"
else
  [ -f "$WARM_CKPT" ] || wget -q -O "$WARM_CKPT" \
    https://github.com/shivammehta25/Matcha-TTS-checkpoints/releases/download/v1.0/matcha_vctk.ckpt
  START_ARGS="+warm_ckpt=$WARM_CKPT"
fi

# ---------------------------------------------------------------- trening
# Plan: 1) pretrain multi-speaker do ~40-60k kroków (val loss plateau ~2.9-3.2)
#       2) fine-tune docelowego głosu: DATA=<jego zbiór>, N_SPKS=ten sam, WARM_CKPT=<najlepszy z 1)>, 5-10k kroków
# shellcheck disable=SC2086
MATCHA_ROOT=$(pwd) python3 "$HERE/scripts/train_matcha_warm.py" \
  experiment=polish_ms \
  model.n_vocab="$N_VOCAB" \
  data.data_statistics.mel_mean="$MEAN" data.data_statistics.mel_std="$STD" \
  hydra.run.dir="$RUN" \
  $START_ARGS $EXTRA 2>&1 | tee -a "$RUN/train.log"
