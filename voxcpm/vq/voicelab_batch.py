#!/usr/bin/env python3
"""Voice Lab round in a batch (the recipe behind female_voxcpm_2, 30.09): VoxCPM2 voice design = "(description)" + the expressive
anchor sentence, cfg 2.0, 10 steps, many seeds per description; each candidate gets UTMOS and median F0, the listener picks by ear,
the pick is frozen later (anchor wav + text -> ref+continuation prompt).

  HOME=/root/e90/home python voxcpm/vq/voicelab_batch.py --descs descs.json --seeds 12 --out /root/e90/ds/voicelab_male
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
REPO_ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]

ANCHOR = ("Dzień dobry. Jestem asystentem, który pomaga w codziennych sprawach: przypominam o spotkaniach, odpowiadam na pytania "
          "i opowiadam, jaka będzie pogoda. Wszystko jasne?")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--descs", required=True); ap.add_argument("--seeds", type=int, default=12); ap.add_argument("--out", required=True)
    ap.add_argument("--text", default=ANCHOR); ap.add_argument("--cfg", type=float, default=2.0); ap.add_argument("--steps", type=int, default=10)
    a = ap.parse_args()
    import librosa
    import soundfile as sf
    import torch
    sys.path.insert(0, str(REPO_ROOT / "voxcpm"))
    import datacheck as DC
    from voxcpm import VoxCPM
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    descs = json.load(open(a.descs))
    tm = VoxCPM.from_pretrained(str(REPO_ROOT / "voxcpm/models/VoxCPM2"), load_denoiser=False, device="cuda",
                                optimize=False).tts_model
    utmos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).eval().cuda()
    log = out / "log.jsonl"
    done = {json.loads(l)["id"] for l in open(log)} if log.exists() else set()
    rng = random.Random(17)
    for di, d in enumerate(descs):
        for s in range(a.seeds):
            seed = rng.randrange(1, 10 ** 6)
            cid = f"d{di}_s{s:02d}"
            if cid in done:
                continue
            torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
            t0 = time.perf_counter()
            wav, _, _ = tm.generate_with_prompt_cache(target_text=f"({d})" + a.text, prompt_cache=None, inference_timesteps=a.steps,
                                                      cfg_value=a.cfg, retry_badcase=True)
            ms = round((time.perf_counter() - t0) * 1000)
            sr = tm.sample_rate; y = wav.squeeze(0).float().cpu().numpy()
            _, (b, e) = librosa.effects.trim(y, top_db=40, frame_length=2048, hop_length=256); p = int(0.08 * sr)
            y = y[max(0, b - p):min(len(y), e + p)]
            sf.write(out / f"{cid}.wav", y, sr)
            y16 = librosa.resample(y, orig_sr=sr, target_sr=16000)
            with torch.no_grad():
                mos = float(utmos(torch.from_numpy(y16)[None].cuda(), 16000).item())
            rec = {"id": cid, "desc_i": di, "description": d, "seed": seed, "cfg": a.cfg, "steps": a.steps, "dur": round(len(y) / sr, 2),
                   "utmos": round(mos, 2), "f0": round(DC.f0_median(y16)), "ms": ms, "text": a.text}
            with open(log, "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(cid, rec["utmos"], rec["f0"], rec["dur"], flush=True)


if __name__ == "__main__":
    main()
