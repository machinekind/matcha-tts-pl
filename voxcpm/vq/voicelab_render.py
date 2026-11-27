#!/usr/bin/env python3
"""Freeze Voice Lab picks as ref+continuation voices (as server.py /freeze does: anchor clip = both the reference and the prompt,
its transcript = prompt text) and render the listening texts with each, one seed per text, cfg 2.0, 10 steps.
Existing frozen voices (voxcpm/voices/<name>.pt) can be rendered alongside as references (--ref).

  HOME=/root/e90/home python voxcpm/vq/voicelab_render.py --lab /root/e90/ds/voicelab_male --picks d0_s04,... \
      --ref female_voxcpm_2,male_voxcpm_2 --texts texts.txt --out /root/e90/ds/voicelab_male/render --shard 0/2
"""
import argparse
import json
import random
import sys
import zlib
from pathlib import Path

import numpy as np
REPO_ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lab", required=True); ap.add_argument("--picks", required=True); ap.add_argument("--ref", default="")
    ap.add_argument("--texts", required=True); ap.add_argument("--out", required=True); ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    import librosa
    import soundfile as sf
    import torch
    from voxcpm import VoxCPM
    si, sn = map(int, a.shard.split("/"))
    lab, out = Path(a.lab), Path(a.out); (out / "voices").mkdir(parents=True, exist_ok=True)
    L = {r["id"]: r for r in map(json.loads, open(lab / "log.jsonl"))}
    T = [l.rstrip("\n").split("\t") for l in open(a.texts, encoding="utf-8") if l.strip()]
    tm = VoxCPM.from_pretrained(str(REPO_ROOT / "voxcpm/models/VoxCPM2"), load_denoiser=False, device="cuda",
                                optimize=False).tts_model
    C = {}
    for p in a.picks.split(","):
        wav = str(lab / f"{p}.wav")
        C[p] = tm.build_prompt_cache(prompt_text=L[p]["text"], prompt_wav_path=wav, reference_wav_path=wav)
        if si == 0:   # one shard writes the frozen voices
            torch.save({"cache": C[p], "anchor_text": L[p]["text"], "anchor_wav": wav, "meta": L[p]}, out / "voices" / f"{p}.pt")
    for r in filter(None, a.ref.split(",")):
        C[r] = torch.load(REPO_ROOT / f"voxcpm/voices/{r}.pt", weights_only=False)["cache"]
    jobs = [(v, tid, text) for v in C for tid, text in T]
    for v, tid, text in jobs[si::sn]:
        o = out / v / f"{tid}.wav"
        if o.exists():
            continue
        o.parent.mkdir(exist_ok=True)
        cache = C[v]
        seed = zlib.crc32(f"{tid}".encode()) % 10 ** 6   # the same seed for a text across voices
        torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
        wav, _, _ = tm.generate_with_prompt_cache(target_text=text, prompt_cache=cache, inference_timesteps=10, cfg_value=2.0,
                                                  retry_badcase=True)
        sr = tm.sample_rate; y = wav.squeeze(0).float().cpu().numpy()
        _, (b, e) = librosa.effects.trim(y, top_db=40, frame_length=2048, hop_length=256); p = int(0.08 * sr)
        sf.write(o, y[max(0, b - p):min(len(y), e + p)], sr)
        print(v, tid, flush=True)


if __name__ == "__main__":
    main()
