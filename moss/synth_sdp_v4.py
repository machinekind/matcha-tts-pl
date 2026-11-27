#!/usr/bin/env python3
"""
v4 model (final.ckpt) + the E64 stochastic duration predictor trained on it (runs/sdp_v4/sdp_best.pt), on the same 92
held-out texts and chain as moss/eval_v4.py (production HiFi-GAN 5k, speaker 20, style 8, 4 ODE steps, decoder T 0.8).
The SDP length is calibrated on the cached validation features so the mean utterance length equals the deterministic
path's at length scale 1.0 (E64 method): the column differs in rhythm, not in average tempo.
  CUDA_VISIBLE_DEVICES=0 /root/tts-matcha/.venv/bin/python synth_sdp_v4.py [--dur-temp 0.667]
Output: out/eval_v4/male_voxcpm_2/v4_last_sdp/<id>.wav + manifest rows (then evalrepo/screen_eval.py scores the new rows).
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

_load = torch.load   # torch >= 2.6 defaults to weights_only=True; Lightning / SDP checkpoints are trusted local files
torch.load = lambda *a, **k: _load(*a, **{**k, "weights_only": False})   # Lightning passes weights_only=None explicitly
W = Path("/root/tts-matcha"); M = Path("/root/tts-moss")
os.environ.setdefault("PHONEMIZER_ESPEAK_LIBRARY", "/usr/lib/x86_64-linux-gnu/libespeak-ng.so.1")
os.environ.setdefault("ESPEAK_DATA_PATH", "/usr/lib/x86_64-linux-gnu/espeak-ng-data")
sys.path.insert(0, str(W / "tts-pl/voxcpm"))
from english_detect import mark_english  # noqa: E402
from matcha.cli import load_vocoder  # noqa: E402
from matcha.models.components.duration_predictors import load_sdp  # noqa: E402
from matcha.models.matcha_tts import MatchaTTS  # noqa: E402
from matcha.text import text_to_sequence  # noqa: E402
from matcha.utils.utils import intersperse  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dur-temp", type=float, default=0.667)
ap.add_argument("--name", default="v4_last_sdp")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
cache = W / "runs/sdp_v4"
sdp = load_sdp(cache / "sdp_best.pt")


@torch.no_grad()
def calibrate(T, seeds=3):
    """deterministic mean length (ceil) / stochastic mean length (round) on the validation features (as scripts/eval_sdp.py)"""
    val = torch.load(cache / "val.pt", weights_only=False)
    det = np.mean([float(torch.ceil(v.exp()).sum()) for v in val["logw_det"]])
    tot = []
    for s in range(seeds):
        g = torch.Generator().manual_seed(s)
        for h in val["hidden"]:
            h = h.float()[None]; m = torch.ones(1, 1, h.shape[-1])
            tot.append(float(torch.clamp_min(sdp.sample(h, m, temperature=T, generator=g).exp().round(), 1).sum()))
    return det / np.mean(tot)


sdp.length_factor = float(calibrate(a.dur_temp))
print(f"length factor {sdp.length_factor:.4f} at T {a.dur_temp}", flush=True)
model = MatchaTTS.load_from_checkpoint(W / "runs/matcha_v4_male_voxcpm_2/checkpoints/final.ckpt", map_location="cpu").eval().attach_sdp(sdp).to(dev)
voc = load_vocoder("hifigan_univ_v1", str(W / "prod/g_02505000"), dev)[0]
vd = M / "out/eval_v4/male_voxcpm_2"
rows = [(Path(f).stem, t) for f, g, t, *_ in csv.reader((vd / "manifest.csv").open(encoding="utf-8"), delimiter="|") if g == "prod"]
od = vd / a.name; od.mkdir(exist_ok=True)
out_rows = []
for i, (tid, text) in enumerate(rows):
    x = torch.tensor(intersperse(text_to_sequence(mark_english(text), ["polish_mixed_cleaners"])[0], 0), device=dev)[None]
    torch.manual_seed(1234 + i)
    with torch.inference_mode():
        o = model.synthesise(x, torch.tensor([x.shape[1]], device=dev), n_timesteps=4, temperature=0.8, spks=torch.tensor([20], device=dev),
                             length_scale=1.0, styles=torch.tensor([8], device=dev), duration_mode="stochastic", dur_seed=i, dur_temperature=a.dur_temp)
        wav = voc(o["mel"]).clamp(-1, 1).squeeze().float().cpu().numpy()
    sf.write(od / f"{tid}.wav", wav, 22050)
    out_rows.append([f"{a.name}/{tid}.wav", a.name, text, "0", f"{len(wav) / 22050:.2f}"])
with (vd / "manifest.csv").open("a", encoding="utf-8", newline="") as f:
    csv.writer(f, delimiter="|").writerows(out_rows)
print(a.name, "synthesised", len(out_rows), flush=True)
