#!/usr/bin/env bash
# E95-v2r: new voices on the PUBLISHED v2 recipe (listener 17.11), while f01x06_a05 finishes as the closest-reader experiment (E93).
# Per voice, the 8,015 shared male_voxcpm_2 sentences: up to 3 attempts (datagen.py --max-attempts 3), the first take passing the
# gate is kept. Changes vs v2: no pitch rule; UTMOS threshold per voice from its first-attempt takes (select_v2.py --auto-thr).
# Generation: gen_batch.py in ref_continuation (the published voices' mode), one round per attempt over the sentences still pending.
# Then Matcha (GPU0, blocking ~30 min) and the small vocoder (GPU1, background, one at a time) while the next voice generates.
# Last: f01x06_a05 on this recipe too = the A/B against its closest-reader model.
# Disk: non-selected takes and the vocoder's TF mels / optimizer states are deleted (reproducible); selected takes, last Matcha
# checkpoint and vocoder generator stay.
set -uo pipefail
W=/root/e90/work; PY=/root/e90/.venv/bin/python; SRC=/root/e90/ds/f01x06
log(){ echo "== $(date -Is) $*"; }
# name | VoxCPM voice | gate anchor | Matcha row | Matcha init
VOICES="d2_s09|vlm_d2_s09|$W/voxcpm/picks/voicelab_male/d2_s09.wav|2|/root/e90/tts/checkpoints/matcha_v3_male_voxcpm_2init.ckpt
d3_s10|vlm_d3_s10|$W/voxcpm/picks/voicelab_male/d3_s10.wav|2|/root/e90/tts/checkpoints/matcha_v3_male_voxcpm_2init.ckpt
d4_s05|vlm_d4_s05|$W/voxcpm/picks/voicelab_male/d4_s05.wav|2|/root/e90/tts/checkpoints/matcha_v3_male_voxcpm_2init.ckpt
f01x06|f01x06_a05|$W/voxcpm/picks/f01x06_a05_barista_tourguide/anchor.wav|1|/root/e90/tts/checkpoints/matcha_v3_fav2init.ckpt"
gate(){  # $1 run, $2 anchor; resumable, up to 3 tries when a shard died (OOM)
  for t in 1 2 3; do
    cd $W; for g in 0 1 2 3 4 5 6 7; do HOME=/root/e90/home HF_HOME=/root/e90/hf CUDA_VISIBLE_DEVICES=$((g%2)) $PY voxcpm/vq/gate_ds.py --run $1 \
      --anchor $2 --shard $g/8 >> /root/e90/logs/v2r_gate_$g.log 2>&1 & sleep 5; done
    while pgrep -f "gate_ds.py --run $1 " >/dev/null; do sleep 20; done
    [ $(cat $1/gate_*.jsonl | wc -l) -ge $(ls $1/takes | wc -l) ] && return 0
    log "$1 gate incomplete ($(cat $1/gate_*.jsonl | wc -l)/$(ls $1/takes | wc -l)), retry $t"
  done
}
clean_voc(){  # $1 run: after its vocoder finished
  rm -rf $1/tf; ls -1 $1/voc/do_* 2>/dev/null | xargs -r rm -f
  ls -1 $1/voc/g_* 2>/dev/null | sort | head -n -1 | xargs -r rm -f
  ls -1 $1/train/checkpoints/*.ckpt 2>/dev/null | sort | head -n -1 | xargs -r rm -f
}
( until grep -q "VOCODER DONE\|FAILED" /root/e90/logs/voc_f01.log 2>/dev/null; do sleep 120; done; clean_voc $SRC ) &   # E93's leftovers
until grep -q "MATCHA DONE\|MATCHA FAILED" /root/e90/logs/train_f01.log 2>/dev/null; do sleep 60; done
log "f01x06 Matcha finished, starting"
echo "$VOICES" | while IFS='|' read -r N VV ANCHOR ROW INIT; do
  R=/root/e90/ds/v2r_$N; mkdir -p $R
  [ -f $R/manifest_all.jsonl ] || cat $SRC/c{0,1,2,3,4,5}/manifest.jsonl > $R/manifest_all.jsonl
  if [ ! -f $R/syn/.done ]; then
    THR=$(cat $R/utmos_min 2>/dev/null || echo "")
    for j in 0 1 2; do
      if [ $j -eq 0 ]; then cp $R/manifest_all.jsonl $R/manifest.jsonl
      else $PY $W/voxcpm/vq/select_v2.py --run $R --utmos-min $THR --pending $R/manifest.jsonl; fi
      log "$N attempt $j: $(wc -l < $R/manifest.jsonl) sentences"
      [ -s $R/manifest.jsonl ] || break
      until [ $(df --output=avail -B1G / | tail -1) -gt 6 ]; do log "waiting for disk"; sleep 120; done
      cd $W; for g in 0 1; do TORCHDYNAMO_DISABLE=1 HOME=/root/e90/home HF_HOME=/root/e90/hf CUDA_VISIBLE_DEVICES=$g \
        $PY voxcpm/vq/gen_batch.py --run $R --voice $VV --shard $g/2 --extra 6 --max-pass $((j+1)) --sr 24000 --batch 128 >> /root/e90/logs/v2r_gen_${N}_$g.log 2>&1 & done
      sleep 60; while pgrep -f "gen_batch.py --run $R " >/dev/null; do sleep 20; done
      log "$N attempt $j generated: $(ls $R/takes | wc -l) takes"
      gate $R $ANCHOR
      if [ -z "$THR" ]; then THR=$($PY $W/voxcpm/vq/select_v2.py --run $R --auto-thr); echo $THR > $R/utmos_min; log "$N UTMOS threshold $THR"; fi
    done
    cp $R/manifest_all.jsonl $R/manifest.jsonl
    $PY $W/voxcpm/vq/select_v2.py --run $R --utmos-min $THR > /root/e90/logs/v2r_select_$N.log 2>&1
    $PY -c "import json,os,sys;R=sys.argv[1];k={json.loads(l)['take']+'.wav' for l in open(R+'/selection.jsonl')};[os.remove(R+'/takes/'+f) for f in os.listdir(R+'/takes') if f not in k]" $R
    touch $R/syn/.done; log "$N selected $(wc -l < $R/selection.jsonl) (UTMOS >= $THR); $(df -h / | tail -1)"
  fi
  while pgrep -f "^bash /root/e90/tts/voc_voice.sh" >/dev/null; do sleep 60; done   # one vocoder at a time on GPU1
  RUN=$R GPU_V=1 STEPS_V=50000 setsid nohup /root/e90/tts/voc_voice.sh > /root/e90/logs/voc_v2r_$N.log 2>&1 < /dev/null &   # waits for Matcha step 2500
  ( while sleep 300; do ls -1 $R/voc/do_* 2>/dev/null | sort | head -n -1 | xargs -r rm -f
      if grep -q "VOCODER DONE\|FAILED" /root/e90/logs/voc_v2r_$N.log 2>/dev/null; then clean_voc $R; break; fi; done ) &
  RUN=$R ROW=$ROW GPU_M=0 STEPS=7500 INIT=$INIT /root/e90/tts/train_voice.sh > /root/e90/logs/train_v2r_$N.log 2>&1
  log "$N Matcha exit $?"
done
wait
log "v2r chain done"
