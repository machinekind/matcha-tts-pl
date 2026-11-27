#!/usr/bin/env bash
# fav2 distillation fine-tune on vast.ai: Matcha v3 target (released model) -> one synthetic VoxCPM2 voice (speaker 20, new
# row initialised from Sasak), 13 h incl. multi-sentence passages up to 25 s, English spans via polish_mixed_cleaners.
# Only training here (checkpoint every CKPT_EVERY steps); samples and metrics are made on the Mac from pulled checkpoints
# (scripts/fav2_watch.sh). No tokens on the instance (data/code by rsync).
# Env: WORK (/workspace/tts), BATCH (64), ACC (1), STEPS (30000), CKPT_EVERY (2500), LR (5e-5), DATA_NAME (fav2: data/<name>)
set -euo pipefail
WORK=${WORK:-/workspace/tts}; BATCH=${BATCH:-64}; STEPS=${STEPS:-30000}; CKPT_EVERY=${CKPT_EVERY:-2500}; LR=${LR:-5e-5}
WARM=${WARM:-matcha_v3_fav2init.ckpt}; RUN_NAME=${RUN_NAME:-matcha_fav2}
mkdir -p "$WORK" && cd "$WORK"
log(){ echo "== $(date -Is) $*"; }

if ! command -v espeak-ng >/dev/null; then log "apt"; apt-get update -qq && apt-get install -y -qq espeak-ng espeak-ng-data libsndfile1 git tmux rsync build-essential >/dev/null; fi
[ -d Matcha-TTS ] || git clone -q https://github.com/shivammehta25/Matcha-TTS.git
if [ ! -f .venv/.ok ]; then
  log "venv"; python3 -m venv .venv; . .venv/bin/activate
  pip install -q -U pip wheel setuptools Cython numpy
  python -c "import torch" 2>/dev/null || pip install -q torch torchaudio --index-url https://download.pytorch.org/whl/cu124
  (cd Matcha-TTS && pip install -q -e . --no-deps --no-build-isolation)
  pip install -q -r tts-pl/matcha_patch/requirements_min.txt librosa soundfile phonemizer tensorboard
  touch .venv/.ok
fi
. .venv/bin/activate
export PHONEMIZER_ESPEAK_LIBRARY=$(ldconfig -p | awk '/libespeak-ng\.so/{print $NF; exit}') MATCHA_ROOT=$WORK/Matcha-TTS HF_HUB_OFFLINE=1 PHON_CLEANER=polish_mixed_cleaners
(cd Matcha-TTS && python ../tts-pl/scripts/patch_matcha.py ../tts-pl >/dev/null)
python -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory/2**30),'GB')"
python -c "from matcha.text.cleaners import polish_mixed_cleaners as c; print(c('Po {meeting}u wyślę ci {feedback}, a w {weekend} zrobię {update}.'))"
DATA=$WORK/data/${DATA_NAME:-fav2}
if [ ! -f "$DATA/.ok" ]; then
  for f in "$DATA"/matcha_*.txt; do sed -i "s#^audio/#$DATA/audio/#" "$f"; done
  touch "$DATA/.ok"
fi
mkdir -p checkpoints runs
[ -f checkpoints/g_02500000 ] || wget -q -O checkpoints/g_02500000 https://github.com/shivammehta25/Matcha-TTS-checkpoints/releases/download/v1.0/g_02500000
RUN=$WORK/runs/$RUN_NAME

train(){ # batch accumulate
  local b=$1 acc=$2
  log "train fav2: $STEPS steps, batch $b × accumulate $acc, lr $LR, ckpt every $CKPT_EVERY"
  MATCHA_DIR=$MATCHA_ROOT DATA=$DATA RUN=$RUN SKIP_VENV=1 CHECK_MAX=0 N_SPKS=21 START_ARGS="+warm_ckpt=$WORK/checkpoints/$WARM" \
  EXTRA="data.batch_size=$b trainer.accumulate_grad_batches=$acc data.num_workers=8 trainer.precision=bf16-mixed trainer.max_steps=$STEPS \
callbacks.model_checkpoint.every_n_train_steps=$CKPT_EVERY callbacks.model_checkpoint.every_n_epochs=null callbacks.model_checkpoint.filename='step_{step:06d}' \
callbacks.model_checkpoint.monitor=step callbacks.model_checkpoint.save_top_k=-1 trainer.check_val_every_n_epoch=5 \
data.train_filelist_path=$DATA/matcha_train_style.txt data.valid_filelist_path=$DATA/matcha_val_style.txt +model.n_styles=18 model.optimizer.lr=$LR \
data.cleaners=[polish_mixed_cleaners]" \
  bash tts-pl/scripts/train_matcha.sh > "$RUN.log" 2>&1
}
mkdir -p "$RUN"
if [ ! -f "$RUN/checkpoints/final.ckpt" ]; then
  if ! train "$BATCH" "${ACC:-1}"; then
    if grep -q "CUDA out of memory\|OutOfMemoryError" "$RUN.log"; then
      log "OOM at batch $BATCH -> batch $((BATCH / 2)) × 2"; mv "$RUN.log" "$RUN.oom.log"; rm -rf "$RUN"; mkdir -p "$RUN"
      train $((BATCH / 2)) 2 || { echo "TRAIN FAILED"; tail -40 "$RUN.log"; exit 1; }
    else
      echo "TRAIN FAILED"; tail -40 "$RUN.log"; exit 1
    fi
  fi
fi
log "ALL DONE"
