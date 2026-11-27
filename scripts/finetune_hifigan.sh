#!/usr/bin/env bash
# Fine-tune HiFi-GAN universal v1 (generator + dyskryminatory) na melach Matchy (gen_mels_tf.py). Oficjalny kod jik876/hifi-gan
# + łatka scripts/patch_hifigan_train.py (lr po wznowieniu, warm-up generatora, kompatybilność torch/librosa).
# Użycie: scripts/finetune_hifigan.sh <vocoder_ft_dir z gen_mels_tf.py> <out_dir> [epochs]
# Env: FT_LR (2e-5), FT_BATCH (16), FT_WARMUP (2000 kroków tylko strata mel), FT_DISC_LR_SCALE (0.5), FT_CKPT_EVERY (5000)
#   wagi startowe: g_02500000 + do_02500000 (HF: AlexAlexBabarika/hifigan-universal-v1, identyczne z wydaniem Matchy; ta sama siatka mel)
set -euo pipefail
FT=${1:?katalog z wavs/ mels/ train.txt val.txt}; OUT=${2:?katalog wyjściowy}; EPOCHS=${3:-60}
FT_LR=${FT_LR:-2e-5}; FT_BATCH=${FT_BATCH:-16}; export FT_WARMUP=${FT_WARMUP:-2000} FT_DISC_LR_SCALE=${FT_DISC_LR_SCALE:-0.5}; FT_CKPT_EVERY=${FT_CKPT_EVERY:-5000}
HERE=$(cd "$(dirname "$0")/.." && pwd)
[ -d hifi-gan ] || git clone -q https://github.com/jik876/hifi-gan.git
python "$HERE/scripts/patch_hifigan_train.py" hifi-gan
mkdir -p "$OUT"
python - "$OUT" <<'PY'
import sys, shutil, os
from huggingface_hub import hf_hub_download
out = sys.argv[1]
for f in ("g_02500000", "do_02500000", "config.json"):
    if not os.path.exists(f"{out}/{f}"):
        shutil.copy(hf_hub_download("AlexAlexBabarika/hifigan-universal-v1", f), f"{out}/{f}")
PY
python - "$OUT/config.json" "$FT_LR" "$FT_BATCH" <<'PY'
import json, sys
c = json.load(open(sys.argv[1])); c.update({"learning_rate": float(sys.argv[2]), "batch_size": int(sys.argv[3]), "num_workers": 8, "fine_tuning": True}); json.dump(c, open(sys.argv[1], "w"), indent=2)
print("config:", {k: c[k] for k in ("learning_rate", "batch_size", "segment_size", "lr_decay")})
PY
(cd hifi-gan && python -c "import torch; from meldataset import mel_spectrogram; print('meldataset ok', mel_spectrogram(torch.randn(1,22050),1024,80,22050,256,1024,0,8000).shape)")
# train.py wznawia licznik epok z do_02500000 (epoch >> EPOCHS) -> liczymy epoki docelowe jako epoch_z_ckpt + EPOCHS
E0=$(python -c "import torch,sys;print(int(torch.load(sys.argv[1],map_location='cpu',weights_only=False)['epoch']))" "$OUT/do_02500000")
TOTAL=$((E0 + EPOCHS)); echo "hifi-gan: epoch w ckpt=$E0 -> training_epochs=$TOTAL (+$EPOCHS); lr=$FT_LR batch=$FT_BATCH warmup=$FT_WARMUP disc_scale=$FT_DISC_LR_SCALE"
cd hifi-gan
python train.py --fine_tuning True --config "$OUT/config.json" \
  --input_wavs_dir "$FT/wavs" --input_mels_dir "$FT/mels" \
  --input_training_file "$FT/train.txt" --input_validation_file "$FT/val.txt" \
  --checkpoint_path "$OUT" --training_epochs "$TOTAL" --checkpoint_interval "$FT_CKPT_EVERY" --validation_interval "$FT_CKPT_EVERY" --summary_interval 200 --stdout_interval 100
ls -la "$OUT" | grep -E "g_|do_"
