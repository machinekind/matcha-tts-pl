#!/usr/bin/env bash
# f01x06_a05, chain3: UTMOS >= 2.9 (listener 17.11), resumes chain2 (no restarts of running gen / gate). Was: resumed without pitch rules (listener 17.11: the takes the pitch gate and the 28 st limit reject are the most natural).
# Per chunk: gen (resumable; waits for a gen already running) -> gate -> reader renders -> scores + selection with --no-pitch-rules
# -> marker .scored. No takes are deleted here: the Mac pulls every take of a scored chunk (archive) and then removes the takes that
# were not selected (f01x06_archive.sh), so any later re-selection (other rules) stays possible from the archive + scores/gate files.
set -uo pipefail
R=/root/e90/ds/f01x06; W=/root/e90/work; PY=/root/e90/.venv/bin/python; NC=6
ANCHOR=$W/voxcpm/picks/f01x06_a05_barista_tourguide/anchor.wav
log(){ echo "== $(date -Is) $*"; }
refs(){ cd /root/e90/refs; for s in $(seq 0 15); do $PY ref_render.py --ids $R/c$1/ids.json --onnx matcha_pl_t4.onnx --voices voices.json \
  --out $R/c$1 --readers Pro,Mas,Sew,Gło,Pan,Kop,Krz,Sta --shard $s/16 > /root/e90/logs/f01_ref$1_$s.log 2>&1 & done; wait; }
finish(){
  while pgrep -f "ref_render.py --ids $R/c$1/" >/dev/null; do sleep 30; done
  [ -f $R/c$1/.scored ] || refs $1; C=$R/c$1; log "c$1 refs $(find $C/ref -name '*.wav' | wc -l)"
  cd $W && OMP_NUM_THREADS=1 HOME=/root/e90/home $PY voxcpm/vq/select_ds.py --run $C --voice f01x06_a05 --jobs 24 --no-pitch-rules --utmos-min 2.9 > /root/e90/logs/f01_select$1.log 2>&1 || { log "c$1 select failed"; return 1; }
  rm -rf $C/ref; touch $C/.scored $C/.sel29; log "c$1 selected $(wc -l < $C/selection.jsonl); $(df -h / | tail -1)"
}
for k in $(seq 0 $((NC-1))); do
  C=$R/c$k; cd $W
  if [ ! -f $C/.gen_done ] && ! pgrep -f "gen_batch.py --run $C " >/dev/null; then
    for g in 0 1; do TORCHDYNAMO_DISABLE=1 HOME=/root/e90/home HF_HOME=/root/e90/hf CUDA_VISIBLE_DEVICES=$g \
      $PY voxcpm/vq/gen_batch.py --run $C --voice f01x06_a05 --shard $g/2 --extra 6 --max-pass 8 --sr 24000 --batch 128 >> /root/e90/logs/f01_gen${k}_$g.log 2>&1 & done
    sleep 60
  fi
  [ -f $C/.scored ] || pgrep -f "ref_render.py --ids $C/" >/dev/null || refs $k > /dev/null 2>&1 &
  while pgrep -f "gen_batch.py --run $C " >/dev/null; do sleep 30; done
  touch $C/.gen_done; log "c$k gen done: $(ls $C/takes | wc -l) takes"
  until [ $(df --output=avail -B1G / | tail -1) -gt 6 ]; do log "waiting for disk (archive)"; sleep 120; done
  if ! pgrep -f "gate_ds.py --run $C " >/dev/null; then cd $W; for g in 0 1 2 3 4 5 6 7; do HOME=/root/e90/home HF_HOME=/root/e90/hf CUDA_VISIBLE_DEVICES=$((g%2)) $PY voxcpm/vq/gate_ds.py --run $C \
    --anchor $ANCHOR --shard $g/8 >> /root/e90/logs/f01_gate${k}_$g.log 2>&1 & sleep 10; done; fi
  while pgrep -f "gate_ds.py --run $C " >/dev/null; do sleep 30; done
  log "c$k gate $(cat $C/gate_*.jsonl | wc -l) lines"
  finish $k &
done
wait
until [ $(ls $R/c*/.archived 2>/dev/null | wc -l) -ge $NC ]; do sleep 60; done
mkdir -p $R/syn/wav48; echo -e "id\tcat\ttext\tenglish" > $R/syn/texts.tsv; : > $R/syn/checks.jsonl; : > $R/selection.jsonl
for k in $(seq 0 $((NC-1))); do C=$R/c$k
  tail -n +2 $C/syn/texts.tsv >> $R/syn/texts.tsv; cat $C/syn/checks.jsonl >> $R/syn/checks.jsonl; cat $C/selection.jsonl >> $R/selection.jsonl
  cp -P $C/syn/wav48/* $R/syn/wav48/; done
log "dataset: $(wc -l < $R/selection.jsonl) sentences, $(ls $R/syn/wav48 | wc -l) links"
RUN=$R GPU_V=1 STEPS_V=50000 setsid nohup /root/e90/tts/voc_voice.sh > /root/e90/logs/voc_f01.log 2>&1 < /dev/null &
( while sleep 300; do ls -1 $R/voc/do_* 2>/dev/null | sort | head -n -1 | xargs -r rm -f; pgrep -f "^bash /root/e90/tts/voc_voice.sh" >/dev/null || [ ! -d $R/voc ] || break; done ) &
RUN=$R ROW=1 GPU_M=0 STEPS=7500 /root/e90/tts/train_voice.sh > /root/e90/logs/train_f01.log 2>&1
log "f01 train_voice exit $?"
wait
log "f01 chain done"
