#!/bin/bash
# v4 Matcha (male_voxcpm_2): production recipe (E49) on the v4 conversational data. Warm start = the same v3 init the
# production voice used; lr 5e-5, bf16, 18 style tokens, 21 speakers (row 20); effective batch 64 = BATCH x GPUs x ACC.
set -uo pipefail
W=/root/tts-matcha; cd $W
source .venv/bin/activate
export PHONEMIZER_ESPEAK_LIBRARY=/usr/lib/x86_64-linux-gnu/libespeak-ng.so.1 ESPEAK_DATA_PATH=/usr/lib/x86_64-linux-gnu/espeak-ng-data HF_HUB_OFFLINE=1 PHON_CLEANER=polish_mixed_cleaners MATCHA_ROOT=/root/tts-matcha/Matcha-TTS
DATA=${DATA:-$W/data/matcha_v4_male_voxcpm_2}; RUN=${RUN:-$W/runs/matcha_v4_male_voxcpm_2}
DEVICES=${DEVICES:-[0,1]}; BATCH=${BATCH:-16}; ACC=${ACC:-2}; STEPS=${STEPS:-20000}; CKPT_EVERY=${CKPT_EVERY:-2500}
# MAX_TIME (seconds, optional): Lightning stops cleanly and saves when it runs out (timeout alone would orphan DDP ranks)
[ -z "${MAX_TIME:-}" ] && [ -f $W/train_end ] && MAX_TIME=$(( $(cat $W/train_end) - $(date +%s) ))   # deadline file (epoch)
MT=""; [ -n "${MAX_TIME:-}" ] && MT="+trainer.max_time='$(python3 -c "import sys;s=int(sys.argv[1]);print(f'00:{s//3600:02d}:{s%3600//60:02d}:00')" $MAX_TIME)'"
NDEV=$(python3 -c "print(len($DEVICES))"); STRAT=""; [ "$NDEV" -gt 1 ] && STRAT="+trainer.strategy=ddp"
mkdir -p $RUN
MATCHA_DIR=$W/Matcha-TTS DATA=$DATA RUN=$RUN SKIP_VENV=1 CHECK_MAX=0 N_SPKS=21 \
START_ARGS="+warm_ckpt=$W/checkpoints/matcha_v3_male_voxcpm_2init.ckpt" \
EXTRA="$MT data.batch_size=$BATCH trainer.accumulate_grad_batches=$ACC trainer.devices=$DEVICES $STRAT data.num_workers=6 trainer.precision=bf16-mixed \
trainer.max_steps=$STEPS callbacks.model_checkpoint.every_n_train_steps=$CKPT_EVERY callbacks.model_checkpoint.every_n_epochs=null \
callbacks.model_checkpoint.filename='step_{step:06d}' callbacks.model_checkpoint.monitor=step callbacks.model_checkpoint.save_top_k=-1 \
trainer.check_val_every_n_epoch=5 data.train_filelist_path=$DATA/matcha_train_style.txt data.valid_filelist_path=$DATA/matcha_val_style.txt \
+model.n_styles=18 model.optimizer.lr=5e-5 data.cleaners=[polish_mixed_cleaners]" \
bash tts-pl/scripts/train_matcha.sh
echo "TRAIN_EXIT $?"
