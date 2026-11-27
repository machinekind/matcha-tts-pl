#!/bin/bash
# after v4 training: synthesise prod / v4_7.5k / v4_last on the held-out texts (GPU 0), score them (GPU 1)
cd /root/tts-matcha
echo "== $(date +%T) eval: synthesis"
CUDA_VISIBLE_DEVICES=0 .venv/bin/python eval_v4.py 2>&1 | tail -4
cd /root/tts-moss/evalrepo
export CUDA_VISIBLE_DEVICES=1 HF_HOME=/root/tts-moss/hf
SP=$(.venv/bin/python -c "import site;print(site.getsitepackages()[0])")
export LD_LIBRARY_PATH=$SP/nvidia/cublas/lib:$SP/nvidia/cudnn/lib
.venv/bin/python screen_eval.py ../out/eval_v4 --refs ../refs > ../logs/v4_eval_score.log 2>&1
echo "== $(date +%T) eval: scored $(wc -l < ../out/eval_v4/scores.jsonl) takes"
