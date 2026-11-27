#!/bin/bash
# E64 stochastic duration predictor on the frozen v4 model (final.ckpt, 20k steps): extract MAS targets, train 20k steps (CPU)
cd /root/tts-matcha/tts-pl
source /root/tts-matcha/.venv/bin/activate
export PHONEMIZER_ESPEAK_LIBRARY=/usr/lib/x86_64-linux-gnu/libespeak-ng.so.1 ESPEAK_DATA_PATH=/usr/lib/x86_64-linux-gnu/espeak-ng-data MATCHA_ROOT=/root/tts-matcha/Matcha-TTS CUDA_VISIBLE_DEVICES=""
python scripts/sdp_extract.py --ckpt /root/tts-matcha/runs/matcha_v4_male_voxcpm_2/checkpoints/final.ckpt --data data_v4 --suffix _style --out /root/tts-matcha/runs/sdp_v4 && \
python scripts/train_sdp.py --cache /root/tts-matcha/runs/sdp_v4 --steps 20000
echo "SDP_EXIT $?"
