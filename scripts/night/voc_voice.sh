#!/usr/bin/env bash
# Small HiFi-GAN V2 for one voice (recipe of run_white_smallvoc.sh): TF mels from the first Matcha checkpoint (step 2500)
# of $RUN/train, VCTK V2 generator + universal V1 discriminators, lr 1e-4, batch 16, FT_WARMUP 2000, ~STEPS_V steps on GPU_V.
set -uo pipefail
RUN=${RUN:?}; GPU_V=${GPU_V:-1}; STEPS_V=${STEPS_V:-50000}
source /root/e90/tts/env.sh; cd /root/e90/tts; log(){ echo "== $(date -Is) $*"; }
until ls $RUN/train/checkpoints/step_*.ckpt >/dev/null 2>&1; do sleep 30; done
CK=$(ls $RUN/train/checkpoints/step_*.ckpt | head -1); log "TF mels from $CK"
[ -f $RUN/tf/val.txt ] || CUDA_VISIBLE_DEVICES=$GPU_V MATCHA_ROOT=/root/e90/tts/Matcha-TTS python scripts/gen_mels_tf.py --ckpt $CK \
  --filelist $RUN/matcha/matcha_train_style_spk20.txt --out $RUN/tf --max-clips 9000 --val 60 --cleaner polish_mixed_cleaners --stats data --device cuda \
  > $RUN/tf.log 2>&1 || { log "TF FAILED"; tail -20 $RUN/tf.log; exit 1; }
N=$(wc -l < $RUN/tf/train.txt); EPOCHS=$(( STEPS_V * 16 / N + 1 )); log "tf clips $N -> $EPOCHS epochs"
[ -d hifi-gan ] || git clone -q https://github.com/jik876/hifi-gan.git
python scripts/patch_hifigan_train.py hifi-gan
OUT=$RUN/voc; mkdir -p $OUT
HF_HUB_OFFLINE=0 python - "$OUT" <<'PY'
import json, os, sys, torch
from huggingface_hub import hf_hub_download as h
out, V, lr = sys.argv[1], "V2", 1e-4
if os.path.exists(f"{out}/do_02500000"): sys.exit(0)
sys.path.insert(0, "hifi-gan")
from env import AttrDict
from models import Generator
p = "hifigan_for_sherpa/pretrained"
c = json.load(open(h("niobures/HiFi-GAN", f"{p}/VCTK_{V}/config.json")))
c.update({"learning_rate": lr, "batch_size": 16, "num_workers": 8, "fine_tuning": True, "fmax_for_loss": c.get("fmax_loss")})
json.dump(c, open(f"{out}/config.json", "w"), indent=2)
gen = Generator(AttrDict(c)); gen.load_state_dict(torch.load(h("niobures/HiFi-GAN", f"{p}/VCTK_{V}/generator_{V.lower()}"), map_location="cpu", weights_only=False)["generator"])
torch.save({"generator": gen.state_dict()}, f"{out}/g_02500000")
do = torch.load(h("niobures/HiFi-GAN", f"{p}/UNIVERSAL_V1/do_02500000"), map_location="cpu", weights_only=False)
og = torch.optim.AdamW(gen.parameters(), lr, betas=(c["adam_b1"], c["adam_b2"])).state_dict()
for pg in og["param_groups"]: pg["initial_lr"] = lr
do["optim_g"] = og; torch.save(do, f"{out}/do_02500000"); print("init ok")
PY
E0=$(python -c "import torch,sys;print(int(torch.load(sys.argv[1],map_location='cpu',weights_only=False)['epoch']))" "$OUT/do_02500000")
log "vocoder train on GPU $GPU_V"
cd hifi-gan && CUDA_VISIBLE_DEVICES=$GPU_V FT_WARMUP=2000 FT_DISC_LR_SCALE=0.5 nice -n 5 python -u train.py --fine_tuning True --config $OUT/config.json \
  --input_wavs_dir $RUN/tf/wavs --input_mels_dir $RUN/tf/mels --input_training_file $RUN/tf/train.txt --input_validation_file $RUN/tf/val.txt \
  --checkpoint_path $OUT --training_epochs $((E0 + EPOCHS)) --checkpoint_interval 10000 --validation_interval 10000 \
  --summary_interval 200 --stdout_interval 200 > $RUN/voc.log 2>&1 && log "VOCODER DONE" || { log "VOCODER FAILED"; tail -20 $RUN/voc.log; }
