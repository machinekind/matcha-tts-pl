#!/bin/zsh
# Distillation dataset: generator (VoxCPM2, Apple GPU) + quality checker (CPU) side by side, both resumable.
#   voxcpm/datagen.sh start [voice] [dir]    e.g. voxcpm/datagen.sh start male_voxcpm_1 data_v3/syn_fav2
#   voxcpm/datagen.sh status [dir]
#   voxcpm/datagen.sh stop [dir]
# After a reboot just run start again: finished takes and verdicts are kept. caffeinate keeps the Mac awake meanwhile.
cd "$(dirname "$0")/.."
cmd=${1:-status}
if [[ $cmd == start ]]; then voice=${2:-male_voxcpm_1}; dir=${3:-data_v3/syn_${voice}}; else dir=${2:-data_v3/syn_fav2}; fi
mkdir -p $dir
case $cmd in
  start)
    for n in gen check; do
      [[ -f $dir/$n.pid ]] && kill -0 $(cat $dir/$n.pid) 2>/dev/null && { echo "$n already running (pid $(cat $dir/$n.pid))"; continue; }
      if [[ $n == gen ]]; then
        nohup caffeinate -is voxcpm/.venv/bin/python voxcpm/datagen.py --voice $voice --dir $dir >> $dir/gen.log 2>&1 &
      else
        HF_HUB_OFFLINE=1 nohup caffeinate -is .venv-mac/bin/python voxcpm/datacheck.py --voice $voice --dir $dir >> $dir/check.log 2>&1 &
      fi
      echo $! > $dir/$n.pid; echo "started $n (pid $!)"
    done ;;
  stop)
    for n in gen check; do [[ -f $dir/$n.pid ]] && kill $(cat $dir/$n.pid) 2>/dev/null && echo "stopped $n"; rm -f $dir/$n.pid; done ;;
  status)
    python3 voxcpm/datagen_status.py $dir ;;
esac
