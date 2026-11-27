#!/bin/bash
# v4 gate: two disjoint shards (GPU 0 and GPU 1) appending to checks.jsonl, polling until data/syn_v4_male_voxcpm_2/gate.stop exists
cd /root/tts-moss/evalrepo
export HF_HOME=/root/tts-moss/hf
SP=$(.venv/bin/python -c "import site;print(site.getsitepackages()[0])")
export LD_LIBRARY_PATH=$SP/nvidia/cublas/lib:$SP/nvidia/cudnn/lib
for k in 0 1; do
  CUDA_VISIBLE_DEVICES=$k .venv/bin/python datacheck_gpu.py --dir ../data/syn_v4_male_voxcpm_2 --voice male_voxcpm_2 --refs ../refs --loop --shard $k/2 > ../logs/v4_gate_s$k.log 2>&1 &
done
wait
