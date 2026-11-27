#!/usr/bin/env python3
"""
Mel level fix. The voice checkpoints (all fine-tuned from matcha_v3_fav2init) carry the base model's mel_mean / mel_std buffers
(-6.6306 / 2.4829) while their training data was normalised with the voice data's statistics (-4.8672 / 2.5093, the
hyper-parameters' data_statistics). The model learned the data normalisation, but synthesise() denormalises with the buffers, so
every Matcha mel comes out ~1.7 log units (~15 dB) too quiet. The voices' own HiFi-GANs were fine-tuned on those quiet mels and
compensate; any other vocoder (Vocos, universal HiFi-GAN) gets out-of-range input. The fix is the exact linear map
mel_fixed = (mel - b_mean) / b_std * d_std + d_mean.

  fix_mel_level.py tf-dir <gen_mels_tf dir> <out dir>      rescale mels/*.npy (wavs and file lists symlinked) -- NOT for teacher-forced
                                                          mels made with --stats buffers: their alignment used the wrong normalisation
                                                          too, so they are only ~0.87 low and this map over-corrects them by ~0.9;
                                                          regenerate them with gen_mels_tf.py --stats data instead
  fix_mel_level.py ckpt <in.ckpt> <out.ckpt>               set the buffers to the data statistics
"""
import shutil
import sys
from pathlib import Path

import numpy as np

B_MEAN, B_STD = -6.630575180053711, 2.4829139709472656     # inherited buffers
D_MEAN, D_STD = -4.867227554321289, 2.5092928409576416     # data statistics the model was trained with


def fix(m):
    y = (m - B_MEAN) / B_STD * D_STD + D_MEAN   # numpy array or torch tensor
    return y.astype(m.dtype) if isinstance(y, np.ndarray) else y


if __name__ == "__main__":
    mode, src, dst = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    if mode == "tf-dir":
        (dst / "mels").mkdir(parents=True, exist_ok=True)
        for f in (src / "mels").glob("*.npy"):
            np.save(dst / "mels" / f.name, fix(np.load(f)))
        if not (dst / "wavs").exists():
            (dst / "wavs").symlink_to((src / "wavs").resolve())
        for f in ("train.txt", "val.txt"):
            shutil.copy(src / f, dst / f)
        print("fixed", len(list((dst / "mels").glob("*.npy"))), "mels ->", dst)
    elif mode == "ckpt":
        import torch
        c = torch.load(src, map_location="cpu", weights_only=False)
        c["state_dict"]["mel_mean"] = torch.tensor(D_MEAN); c["state_dict"]["mel_std"] = torch.tensor(D_STD)
        torch.save(c, dst); print("buffers set to data statistics ->", dst)
