#!/usr/bin/env bash
# One voice: export (datagen-style syn/ -> 22.05 kHz Matcha set, styles), init ckpt (row 20 from reader ROW), Matcha
# fine-tune (polish_ms, 32x2 bf16, lr 5e-5, STEPS) on GPU $GPU_M. Same recipe as the published v2 voices.
# Env: RUN (/root/e90/ds/<voice>), ROW (1 = Faszczewska for female voices), STEPS (7500), GPU_M (0), INIT (fav2init)
set -euo pipefail
RUN=${RUN:?}; ROW=${ROW:-1}; STEPS=${STEPS:-7500}; GPU_M=${GPU_M:-0}; INIT=${INIT:-/root/e90/tts/checkpoints/matcha_v3_fav2init.ckpt}
source /root/e90/tts/env.sh; cd /root/e90/tts
log(){ echo "== $(date -Is) $*"; }
DATA=$RUN/matcha
if [ ! -f $DATA/.ok ]; then
  log export; python voxcpm/export_matcha.py --set $RUN/syn --out $DATA --spk 0
  for f in $DATA/matcha_train.txt $DATA/matcha_val.txt $DATA/matcha_train_style.txt $DATA/matcha_val_style.txt; do grep -v "[()]" $f > $f.tmp; mv $f.tmp $f; done  # drop texts with symbols Matcha lacks
  for s in train val; do sed "s/|0|/|20|/" $DATA/matcha_${s}_style.txt > $DATA/matcha_${s}_style_spk20.txt; done
  echo "{\"mel_mean\": -4.867227554321289, \"mel_std\": 2.5092928409576416}" > $DATA/mel_stats.json
  touch $DATA/.ok
fi
CK=$RUN/init_row$ROW.ckpt
[ -f $CK ] || python -c "
import torch,sys; c=torch.load(\"$INIT\",map_location=\"cpu\",weights_only=False); w=c[\"state_dict\"][\"spk_emb.weight\"]; w[20]=w[$ROW].clone(); torch.save(c,\"$CK\"); print(\"init row\",$ROW)"
log "train $STEPS steps on GPU $GPU_M"
CUDA_VISIBLE_DEVICES=$GPU_M MATCHA_DIR=/root/e90/tts/Matcha-TTS MATCHA_ROOT=/root/e90/tts/Matcha-TTS DATA=$DATA RUN=$RUN/train SKIP_VENV=1 CHECK_MAX=0 N_SPKS=21 \
 PHON_CLEANER=polish_mixed_cleaners HF_HUB_OFFLINE=1 START_ARGS="+warm_ckpt=$CK" \
 EXTRA="data.batch_size=32 trainer.accumulate_grad_batches=2 data.num_workers=8 trainer.precision=bf16-mixed trainer.max_steps=$STEPS \
callbacks.model_checkpoint.every_n_train_steps=2500 callbacks.model_checkpoint.every_n_epochs=null callbacks.model_checkpoint.filename='step_{step:06d}' \
callbacks.model_checkpoint.monitor=step callbacks.model_checkpoint.save_top_k=-1 trainer.check_val_every_n_epoch=5 \
data.train_filelist_path=$DATA/matcha_train_style_spk20.txt data.valid_filelist_path=$DATA/matcha_val_style_spk20.txt +model.n_styles=18 model.optimizer.lr=5e-5 \
data.cleaners=[polish_mixed_cleaners]" \
 bash scripts/train_matcha.sh > $RUN/train.log 2>&1 && log "MATCHA DONE" || { log "MATCHA FAILED"; tail -30 $RUN/train.log; exit 1; }
