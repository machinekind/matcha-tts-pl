#!/usr/bin/env python3
"""
Dataset generation for the new recipe (docs/final_dataset_recipe.md), resumable and extendable.

<run>/manifest.jsonl   one sentence per line: {"sid", "text", "src", "qt", "prio"}  (prio: lower = earlier)
<run>/takes/<sid>_s<j>.wav, <run>/gen.jsonl   one line per finished take
Attempt plan: pass j = 0, 1, ... over all sentences in prio order (breadth first, so stopping early still covers every
sentence); a sentence takes part in pass j only if j < want(qt): statements 2, questions / exclamations 4 (--extra adds
attempts to every type later). Seeds are a hash of (sid, j), so re-running or adding passes never repeats a take.
Sharding: --shard i/n takes sentences with crc32(sid) % n == i.

  CUDA_VISIBLE_DEVICES=0 python voxcpm/vq/gen_ds.py --run <run> --voice fav_f_scene_06_r4 --shard 0/2
"""
import argparse
import json
import random
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WANT = {"st": 2, "yn": 4, "wh": 4, "ex": 4}


def load_voice(voice):
    import torch
    import melody as M
    kind, p = M.VOICES[voice] if voice in M.VOICES else ("cache", M.MAIN / f"voxcpm/voices/{voice}.pt")
    d = torch.load(p, weights_only=False)
    return d["cache"] if kind == "cache" else {"prompt_text": d["prompt_text"], "audio_feat": d["audio_feat"].float(), "mode": d["mode"]}


def main():
    import sys
    sys.path.insert(0, str(HERE))
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--voice", required=True); ap.add_argument("--shard", default="0/1")
    ap.add_argument("--extra", type=int, default=0); ap.add_argument("--max-pass", type=int, default=99)
    ap.add_argument("--sr", type=int, default=0, help="resample takes before writing (0 = VoxCPM2 native 48 kHz); 24000 halves disk use")
    a = ap.parse_args()
    import librosa
    import soundfile as sf
    import torch
    from voxcpm import VoxCPM
    import melody as M
    run = Path(a.run); od = run / "takes"; od.mkdir(parents=True, exist_ok=True)
    si, sn = map(int, a.shard.split("/"))
    tm = VoxCPM.from_pretrained(str(M.MAIN / "voxcpm/models/VoxCPM2"), load_denoiser=False, device="cuda").tts_model
    cache = load_voice(a.voice)
    for j in range(a.max_pass):
        man = [json.loads(l) for l in open(run / "manifest.jsonl", encoding="utf-8")]   # re-read: sentences can be added while running
        man = sorted((m for m in man if zlib.crc32(m["sid"].encode()) % sn == si), key=lambda m: (m.get("prio", 5), zlib.crc32(m["sid"].encode())))
        todo = [m for m in man if j < WANT.get(m["qt"], 2) + a.extra]
        if not todo:
            break
        n = 0
        with open(run / f"gen_{si}.jsonl", "a") as fo:
            for m in todo:
                f = od / f"{m['sid']}_s{j}.wav"
                if f.exists():
                    continue
                s = zlib.crc32(f"{m['sid']}|{j}".encode()) & 0x7FFFFFFF
                torch.manual_seed(s); np.random.seed(s % 2**32); random.seed(s)
                y, _, _ = tm.generate_with_prompt_cache(target_text=m["text"], prompt_cache=cache, inference_timesteps=10, cfg_value=2.0, retry_badcase=True)
                y = y.squeeze(0).float().cpu().numpy()
                _, (b0, b1) = librosa.effects.trim(y, top_db=40, frame_length=2048, hop_length=256)
                pad = int(0.08 * tm.sample_rate)
                y, sr = y[max(0, b0 - pad):min(len(y), b1 + pad)], tm.sample_rate
                if a.sr and a.sr != sr:
                    y, sr = librosa.resample(y, orig_sr=sr, target_sr=a.sr), a.sr
                sf.write(f, y, sr)
                fo.write(json.dumps({"id": f.stem, "sid": m["sid"], "j": j, "seed": s}) + "\n"); fo.flush()
                n += 1
        print("pass", j, "done", n, flush=True)


if __name__ == "__main__":
    main()
