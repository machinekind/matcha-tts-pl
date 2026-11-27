#!/bin/bash
# v4 vocoders (male_voxcpm_2): teacher-forced mels of the v4 Matcha (final.ckpt, data statistics = "fixed" mel level) on GPU 0, then
#   GPU 0: HiFi-GAN v1 fine-tune from universal (production recipe, 15k steps, ckpt every 2.5k)       -> runs/hifigan_v1_v4
#   GPU 1: small HiFi-GAN V2 from production male V2 70k + universal discriminators (20k steps, 5k)  -> /root/tts-smallvoc/runs/hifigan_v2_v4
set -uo pipefail
W=/root/tts-matcha; SV=/root/tts-smallvoc; TF=$SV/tf_v4_male_voxcpm_2
log(){ echo "== $(date +%T) $*"; }
cd $W && source .venv/bin/activate
export PHONEMIZER_ESPEAK_LIBRARY=/usr/lib/x86_64-linux-gnu/libespeak-ng.so.1 ESPEAK_DATA_PATH=/usr/lib/x86_64-linux-gnu/espeak-ng-data MATCHA_ROOT=$W/Matcha-TTS
_L="import torch; _l=torch.load; torch.load=lambda *a,**k: _l(*a, **{**k, \"weights_only\": False})"
if [ ! -s $TF/train.txt ]; then
  log "teacher-forced mels"
  CUDA_VISIBLE_DEVICES=0 python -c "$_L; import runpy, sys; sys.argv=[\"gen_mels_tf.py\",\"--ckpt\",\"$W/runs/matcha_v4_male_voxcpm_2/checkpoints/final.ckpt\",\"--filelist\",\"$W/data/matcha_v4_male_voxcpm_2/matcha_train_style.txt\",\"--out\",\"$TF\",\"--max-clips\",\"9700\",\"--device\",\"cuda\",\"--cleaner\",\"polish_mixed_cleaners\",\"--stats\",\"data\"]; runpy.run_path(\"tts-pl/scripts/gen_mels_tf.py\", run_name=\"__main__\")" > $W/runs/tf_v4.log 2>&1 || { log "TF MELS FAILED"; tail -20 $W/runs/tf_v4.log; exit 1; }
  touch $TF/.uploaded
fi
log "mels: $(ls $TF/mels | wc -l), train $(wc -l < $TF/train.txt), val $(wc -l < $TF/val.txt)"
# GPU 1: small V2
( cd $SV && . venv/bin/activate && python patch_hifigan_train.py hifi-gan > /dev/null
  OUT=$SV/runs/hifigan_v2_v4; mkdir -p $OUT
  python - "$OUT" <<"PY"
import json, os, sys, torch
from huggingface_hub import hf_hub_download as h
out = sys.argv[1]
if not os.path.exists(f"{out}/do_02570000"):
    c = json.load(open("/root/tts-smallvoc/init_v2_male/config.json")); c.update({"learning_rate": 5e-5, "batch_size": 16, "num_workers": 8, "fine_tuning": True})
    json.dump(c, open(f"{out}/config.json", "w"), indent=2)
    g = torch.load("/root/tts-smallvoc/init_v2_male/g_02570000", map_location="cpu", weights_only=False)
    torch.save(g, f"{out}/g_02570000")
    sys.path.insert(0, "hifi-gan"); from env import AttrDict; from models import Generator
    gen = Generator(AttrDict(c)); gen.load_state_dict(g["generator"])
    do = torch.load(h("niobures/HiFi-GAN", "hifigan_for_sherpa/pretrained/UNIVERSAL_V1/do_02500000"), map_location="cpu", weights_only=False)
    og = torch.optim.AdamW(gen.parameters(), 5e-5, betas=(c["adam_b1"], c["adam_b2"])).state_dict()
    for pg in og["param_groups"]: pg["initial_lr"] = 5e-5
    do["optim_g"] = og; do["steps"] = 2570000; torch.save(do, f"{out}/do_02570000"); print("V2 init from production male 70k")
PY
  E0=$(python -c "import torch,sys;print(int(torch.load(sys.argv[1],map_location=\"cpu\",weights_only=False)[\"epoch\"]))" "$OUT/do_02570000")
  cd hifi-gan && CUDA_VISIBLE_DEVICES=1 FT_WARMUP=500 FT_DISC_LR_SCALE=0.5 python -u train.py --fine_tuning True --config $OUT/config.json \
    --input_wavs_dir $TF/wavs --input_mels_dir $TF/mels --input_training_file $TF/train.txt --input_validation_file $TF/val.txt \
    --checkpoint_path $OUT --training_epochs $((E0 + 34)) --checkpoint_interval 5000 --validation_interval 5000 --summary_interval 200 --stdout_interval 200 \
    > $SV/runs/train_v2_v4.log 2>&1; echo "V2_EXIT $?" >> $SV/runs/train_v2_v4.log ) &
# GPU 0: HiFi-GAN v1 (production recipe)
log "HiFi-GAN v1 fine-tune"
CUDA_VISIBLE_DEVICES=0 FT_CKPT_EVERY=2500 bash tts-pl/scripts/finetune_hifigan.sh $TF $W/runs/hifigan_v1_v4 25 > $W/runs/hifigan_v1_v4.log 2>&1; echo "V1_EXIT $?" >> $W/runs/hifigan_v1_v4.log
wait
log "VOC_ALL_DONE"
