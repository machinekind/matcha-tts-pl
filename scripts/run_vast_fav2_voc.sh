#!/usr/bin/env bash
# fav2 vocoder fine-tune (after the Matcha fine-tune, same instance): teacher-forced mels of MATCHA_CKPT for all fav2 training
# clips (English spans via polish_mixed_cleaners) paired with the VoxCPM2 audio (= real ground truth for this voice), then
# HiFi-GAN universal v1 fine-tune, generator checkpoints every FT_CKPT_EVERY steps (pulled and listened to on the Mac).
# Env: WORK, MATCHA_CKPT (required), DATA_NAME (fav2), MAXCLIPS (7000), FT_EPOCHS (75 ≈ 30k steps at batch 16 on ~6.4k clips), FT_LR (2e-5), FT_CKPT_EVERY (5000)
set -euo pipefail
WORK=${WORK:-/workspace/tts}; : "${MATCHA_CKPT:?set MATCHA_CKPT}"; FT_EPOCHS=${FT_EPOCHS:-75}
export FT_LR=${FT_LR:-2e-5} FT_CKPT_EVERY=${FT_CKPT_EVERY:-5000} FT_BATCH=${FT_BATCH:-16} FT_WARMUP=${FT_WARMUP:-2000}
cd "$WORK"; . .venv/bin/activate
VOC_DATA=${VOC_DATA:-vocoder_fav2}; VOC_RUN=${VOC_RUN:-hifigan_fav2}
export PHONEMIZER_ESPEAK_LIBRARY=$(ldconfig -p | awk '/libespeak-ng\.so/{print $NF; exit}') MATCHA_ROOT=$WORK/Matcha-TTS HF_HUB_OFFLINE=0
log(){ echo "== $(date -Is) $*"; }
pip install -q huggingface_hub >/dev/null 2>&1 || true
log "teacher-forced mels from $MATCHA_CKPT"
[ -s $VOC_DATA/train.txt ] || python tts-pl/scripts/gen_mels_tf.py --ckpt "$MATCHA_CKPT" --filelist data/${DATA_NAME:-fav2}/matcha_train.txt --out $VOC_DATA \
  --max-clips ${MAXCLIPS:-7000} --device cuda --cleaner polish_mixed_cleaners 2>&1 | tail -2
log "HiFi-GAN fine-tune ($FT_EPOCHS epochs, lr $FT_LR)"
bash tts-pl/scripts/finetune_hifigan.sh "$WORK/$VOC_DATA" "$WORK/runs/$VOC_RUN" "$FT_EPOCHS" > runs/$VOC_RUN.log 2>&1 || { echo "HIFIGAN FT FAILED"; tail -20 runs/$VOC_RUN.log; exit 1; }
log "ALL DONE"
