#!/bin/bash
# v4 overnight pipeline (male_voxcpm_2): finish generation pass 0 (cutoff 02:50), retakes, export, train (hard stop 07:20), eval.
# Started after gen_v4.sh 0 (tmux v4gen) and the gate (tmux v4gate) are running.
set -uo pipefail
M=/root/tts-moss; W=/root/tts-matcha; D=$M/data/syn_v4_male_voxcpm_2; OUT=$W/data/matcha_v4_male_voxcpm_2
L=$M/logs/v4_all.log; log(){ echo "== $(date +%T) $*" >> $L; }
EV=$M/evalrepo/.venv/bin/python
ts(){ date -d "$1" +%s; }; now(){ date +%s; }
CUT0=$(ts "02:50"); CUT1=$(ts "03:20"); TRAIN_END=$(ts "07:20")
[ $CUT0 -lt $(now) ] && CUT0=$((CUT0 + 86400)) CUT1=$((CUT1 + 86400)) TRAIN_END=$((TRAIN_END + 86400))
export PHONEMIZER_ESPEAK_LIBRARY=/usr/lib/x86_64-linux-gnu/libespeak-ng.so.1
export_v4(){ (cd $W && $EV tts-pl/voxcpm/export_matcha.py --set $D --out $OUT --spk 20 > $M/logs/v4_export.log 2>&1); }
gen_running(){ pgrep -f "^voxcpm/.venv/bin/python datagen_gpu.py" > /dev/null; }
kill_gen(){ for p in $(pgrep -f "^voxcpm/.venv/bin/python datagen_gpu.py"); do kill $p; done; }
n_gen(){ cat $D/gen_a*_s*.jsonl 2>/dev/null | wc -l; }
n_chk(){ wc -l < $D/checks.jsonl; }
wait_gate(){ local lim=$1; while [ "$(n_chk)" -lt "$(n_gen)" ] && [ $(now) -lt $lim ]; do sleep 30; done; }
log "start; cutoffs pass0 $(date -d @$CUT0 +%T), retakes $(date -d @$CUT1 +%T), train end $(date -d @$TRAIN_END +%T)"
# 1. pass 0, exporting every 20 min to warm the conversion cache
while gen_running && [ $(now) -lt $CUT0 ]; do export_v4; log "pre-export: $(grep -o '^[0-9]* clips, [0-9.]* h' $OUT/report.md)"; for i in $(seq 40); do gen_running || break; [ $(now) -ge $CUT0 ] && break; sleep 30; done; done
gen_running && { log "cutoff: stopping pass 0 at $(n_gen) takes"; kill_gen; sleep 5; }
wait_gate $CUT1; log "pass 0 gated: $(n_chk) verdicts"
# 2. retakes (attempt 1, 2) for generated texts without a passing take
for A in 1 2; do
  [ $(now) -ge $CUT1 ] && break
  $EV - "$D" $A > $D/retake_a$A.ids <<'PY'
import json, sys
from pathlib import Path
d, a = Path(sys.argv[1]), int(sys.argv[2])
c = [json.loads(l) for l in (d / "checks.jsonl").read_text().splitlines() if l.strip()]
ok = {x["id"] for x in c if x["ok"]}; tried = {x["id"] for x in c if x["attempt"] == a - 1}
print("\n".join(sorted(tried - ok)))
PY
  n=$(wc -l < $D/retake_a$A.ids); log "retake attempt $A: $n texts"
  [ "$n" -eq 0 ] && break
  (cd $M && bash gen_v4.sh $A $D/retake_a$A.ids) &
  GP=$!
  while kill -0 $GP 2>/dev/null; do [ $(now) -ge $CUT1 ] && { log "retake cutoff"; kill_gen; break; }; sleep 20; done
  wait $GP 2>/dev/null; wait_gate $((CUT1 + 600)); log "attempt $A gated: $(n_chk) verdicts"
done
# 3. final export
touch $D/gate.stop; sleep 30
for p in $(pgrep -f "datacheck_gpu.py --dir ../data/syn_v4_male_voxcpm_2"); do kill $p; done
export_v4; cp $W/data/v4_test/mel_stats.json $OUT/mel_stats.json
log "export: $(head -3 $OUT/report.md | tail -1)"
# 4. train on both GPUs until TRAIN_END
SECS=$((TRAIN_END - $(now)))
log "train for up to $((SECS / 60)) min"
(cd $W && DATA=$OUT RUN=$W/runs/matcha_v4_male_voxcpm_2 STEPS=20000 BATCH=16 CKPT_EVERY=2500 timeout $SECS bash run_train_v4.sh > $W/runs/train_v4.log 2>&1)
log "train finished (exit $?): $(ls $W/runs/matcha_v4_male_voxcpm_2/checkpoints | tr '\n' ' ')"
# 5. eval
[ -x $W/eval_v4.sh ] && bash $W/eval_v4.sh >> $L 2>&1
log "ALL DONE"
