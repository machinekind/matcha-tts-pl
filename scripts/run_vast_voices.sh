#!/usr/bin/env bash
# Three synthetic voices on one vast.ai GPU, v2 recipe per voice: Matcha fine-tune (STEPS, batch 32 x 2 = 64 like v2, from
# checkpoints/matcha_v3_<voice>init.ckpt) -> HiFi-GAN fine-tune on its teacher-forced mels (FT_EPOCHS ~ 15k steps). Matcha
# runs one voice at a time (v2 used ~46 GB at batch 64); each vocoder fine-tune runs alongside the next voice's Matcha.
# A voice starts when its data has arrived (data/<voice>/.uploaded). Ends with "ALL DONE voices". Log: run_voices.log
set -uo pipefail
cd /workspace/tts
VOICES=${VOICES:-"female_voxcpm_1 male_voxcpm_2 female_voxcpm_2"}
log(){ echo "== $(date -Is) $*"; }
for v in $VOICES; do
  until [ -f data/$v/.uploaded ]; do sleep 30; done
  log "matcha $v"
  if STEPS=${STEPS:-7500} CKPT_EVERY=2500 RUN_NAME=matcha_$v WARM=matcha_v3_${v}init.ckpt DATA_NAME=$v BATCH=32 ACC=2 bash tts-pl/scripts/run_vast_fav2.sh > runs/run_$v.log 2>&1; then
    CK=$(ls runs/matcha_$v/checkpoints/step_*.ckpt | sort | tail -1); cp "$CK" checkpoints/matcha_${v}_final.ckpt
    log "matcha $v done ($CK); vocoder in the background"
    ( MATCHA_CKPT=/workspace/tts/checkpoints/matcha_${v}_final.ckpt VOC_DATA=vocoder_$v VOC_RUN=hifigan_$v DATA_NAME=$v MAXCLIPS=9000 FT_EPOCHS=${FT_EPOCHS:-32} FT_CKPT_EVERY=5000 \
        bash tts-pl/scripts/run_vast_fav2_voc.sh > runs/voc_$v.log 2>&1 && log "vocoder $v done" || log "vocoder $v FAILED" ) &
  else
    log "matcha $v FAILED"; tail -5 runs/run_$v.log
  fi
done
wait
log "ALL DONE voices"
