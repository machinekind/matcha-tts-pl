#!/usr/bin/env python3
"""
Vocoder checkpoint choice for a v4 voice (E79-v4 method): the v4 Matcha with its stochastic durations renders the 12 eval
sentences once (one seed per sentence, data-statistics mel level), every candidate generator vocodes the SAME mels;
UTMOS22 mean / min per candidate. Mac CPU.
  MATCHA_ROOT=... PYTHONPATH=... .venv-mac/bin/python moss/pick_voc_v2.py --voice female_voxcpm_2
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "moss")); sys.path.insert(0, str(REPO / "voxcpm"))
import build_edge_v4 as B  # noqa: E402  (VOICE_CFG, length_factor, D_MEAN / D_STD, torch.load patch)
from build_model_v2 import ids  # noqa: E402
from matcha.cli import load_vocoder  # noqa: E402
from matcha.hifigan.env import AttrDict  # noqa: E402
from matcha.hifigan.models import Generator  # noqa: E402
from matcha.models.components.duration_predictors import load_sdp  # noqa: E402
from matcha.models.matcha_tts import MatchaTTS  # noqa: E402

CAND = {"female_voxcpm_2": {"v1": [REPO / f"runs_v4/hifigan_v1_v4f/g_0{s}" for s in (2505000, 2510000, 2512500, 2515000)],
                            "v2": [REPO / f"runs_v4/hifigan_v2_v4f/g_0{s}" for s in (2575000, 2580000, 2585000, 2590000)]},
        "male_voxcpm_2": {"v1": [REPO / f"runs_v4/hifigan_v1_v4/g_0{s}" for s in (2505000, 2510000, 2512500)],
                          "v2": [REPO / f"runs_v4/hifigan_v2_v4/g_0{s}" for s in (2575000, 2580000, 2590000)]}}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--voice", default="female_voxcpm_2"); a = ap.parse_args()
    import librosa
    utmos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).eval()
    cfg = B.VOICE_CFG[a.voice]
    sdp = load_sdp(cfg["sdp"] / "sdp_best.pt"); sdp.length_factor = B.length_factor(cfg["sdp"])
    m = MatchaTTS.load_from_checkpoint(cfg["ckpt"], map_location="cpu").eval().attach_sdp(sdp)
    m.mel_mean.fill_(B.D_MEAN); m.mel_std.fill_(B.D_STD)
    S = [l.strip() for l in open(REPO / "samples/sentences_fav2_eval.txt", encoding="utf-8") if l.strip()]
    mels = []
    for i, t in enumerate(S):
        x = torch.from_numpy(ids(t))[None]; torch.manual_seed(1234 + i)
        with torch.inference_mode():
            o = m.synthesise(x, torch.tensor([x.shape[1]]), 4, 0.8, spks=torch.tensor([20]), length_scale=0.8, styles=torch.tensor([8]),
                             duration_mode="stochastic", dur_seed=i, dur_temperature=B.DUR_T)
        mels.append(o["mel"])
    res = {}
    for kind, gs in CAND[a.voice].items():
        for g in gs:
            if kind == "v1":
                voc = load_vocoder("hifigan_univ_v1", str(g), "cpu")[0]
            else:   # small V2: the generator config next to the checkpoint (as build_edge_v4.vocoder)
                voc = Generator(AttrDict(json.loads((g.parent / "config.json").read_text())))
                voc.load_state_dict(torch.load(g, map_location="cpu", weights_only=False)["generator"]); voc.eval(); voc.remove_weight_norm()
            u = []
            for mel in mels:
                with torch.inference_mode():
                    w = voc(mel).clamp(-1, 1).squeeze().numpy()
                    u.append(float(utmos(torch.from_numpy(librosa.resample(w, orig_sr=22050, target_sr=16000))[None], 16000)))
            res[f"{kind}/{g.name}"] = {"utmos": round(float(np.mean(u)), 3), "min": round(float(np.min(u)), 2)}
            print(a.voice, kind, g.name, res[f"{kind}/{g.name}"], flush=True)
    (REPO / f"runs_v4/voc_pick_{a.voice}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
