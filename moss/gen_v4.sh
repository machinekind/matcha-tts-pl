#!/bin/bash
# v4 dataset, male_voxcpm_2, VoxCPM2 refcont CFG 2.5: one generator per GPU for attempt $1 (default 0), optional id list $2
cd /root/tts-moss
export HF_HOME=/root/tts-moss/hf HF_HUB_OFFLINE=1
D=data/syn_v4_male_voxcpm_2; A=${1:-0}; IDS=${2:+--ids $2}
for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g voxcpm/.venv/bin/python datagen_gpu.py --dir $D --voice male_voxcpm_2 --refs refs --cfg 2.5 --attempt $A $IDS --shard $g/2 > logs/v4_gen_a${A}_g$g.log 2>&1 &
done
wait
echo "GEN_DONE attempt $A $(date +%T)" >> logs/v4_gen.log
