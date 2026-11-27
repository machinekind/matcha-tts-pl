#!/usr/bin/env python3
"""
voxcpm/datagen.py on a CUDA GPU, sharded: several processes (per GPU) generate one attempt for the texts given to them.
Same seeds as datagen.py (md5(id) + 1000003 * attempt), same trimming, wav48/<id>_a<k>.wav; one gen_<shard>.jsonl per
process (no concurrent appends). The quality gate (moss/datacheck_gpu.py) writes checks.jsonl; a retake pass runs this
again with --attempt k for the ids whose takes all failed.
  CUDA_VISIBLE_DEVICES=0 voxcpm/.venv/bin/python datagen_gpu.py --dir data/syn_v4_male_voxcpm_2 --voice male_voxcpm_2 \
      --refs refs --cfg 2.5 --attempt 0 --shard 0/4
Conditioning: anchor + continuation (refcont, the prompt cache built from refs/<voice>.wav and its anchor_text).
"""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--dir", type=Path, required=True)
ap.add_argument("--voice", required=True)
ap.add_argument("--refs", type=Path, required=True)
ap.add_argument("--cfg", type=float, default=2.5)
ap.add_argument("--steps", type=int, default=10)
ap.add_argument("--attempt", type=int, default=0)
ap.add_argument("--ids", type=Path, help="file with one id per line (retake pass); default: every text")
ap.add_argument("--shard", default="0/1")
a = ap.parse_args()
k, n = map(int, a.shard.split("/"))
texts = list(csv.DictReader((a.dir / "texts.tsv").open(encoding="utf-8"), delimiter="\t"))
if a.ids:
    want = set(a.ids.read_text().split())
    texts = [r for r in texts if r["id"] in want]
texts = [r for i, r in enumerate(texts) if i % n == k]
(a.dir / "wav48").mkdir(parents=True, exist_ok=True)
log = a.dir / f"gen_a{a.attempt}_s{k}.jsonl"
# every shard log of this attempt counts: texts.tsv may grow between runs, which reshuffles the shards
done = {json.loads(l)["id"] for p in a.dir.glob(f"gen_a{a.attempt}_s*.jsonl") for l in p.read_text().splitlines() if l.strip()}

from huggingface_hub import snapshot_download  # noqa: E402
from voxcpm import VoxCPM  # noqa: E402

tm = VoxCPM.from_pretrained(snapshot_download("openbmb/VoxCPM2"), load_denoiser=False, device="cuda").tts_model
sr = tm.sample_rate
meta = json.loads((a.refs / f"{a.voice}.json").read_text(encoding="utf-8"))
anchor = str(a.refs / f"{a.voice}.wav")
cache = tm.build_prompt_cache(prompt_text=meta["anchor_text"], prompt_wav_path=anchor, reference_wav_path=anchor)
(a.dir / "config.json").write_text(json.dumps({"voice": a.voice, "steps": a.steps, "cfg": a.cfg, "cond": "refcont",
                                               "generator": "moss/datagen_gpu.py"}, indent=1))
print(f"shard {k}/{n}: {len(texts)} texts, attempt {a.attempt}, {len(done)} already done", flush=True)
t_start, m = time.perf_counter(), 0
with log.open("a", encoding="utf-8") as f:
    for r in texts:
        if r["id"] in done:
            continue
        seed = int(hashlib.md5(r["id"].encode()).hexdigest()[:6], 16) + 1000003 * a.attempt
        torch.manual_seed(seed); np.random.seed(seed % 2 ** 32)
        t0 = time.perf_counter()
        wav, _, _ = tm.generate_with_prompt_cache(target_text=r["text"], prompt_cache=cache, inference_timesteps=a.steps,
                                                  cfg_value=a.cfg, retry_badcase=True)
        ms = round((time.perf_counter() - t0) * 1000)
        wav = wav.squeeze(0).float().cpu().numpy()
        _, (s, e) = librosa.effects.trim(wav, top_db=40, frame_length=2048, hop_length=256)
        p = int(0.08 * sr)
        wav = wav[max(0, s - p):min(len(wav), e + p)]
        sf.write(a.dir / "wav48" / f"{r['id']}_a{a.attempt}.wav", wav, sr)
        f.write(json.dumps({"id": r["id"], "attempt": a.attempt, "seed": seed, "dur": round(len(wav) / sr, 2), "ms": ms}) + "\n")
        f.flush()
        m += 1
        if m % 50 == 0:
            el = time.perf_counter() - t_start
            print(f"{time.strftime('%H:%M')} shard {k}: {m} takes ({el / m:.1f} s each)", flush=True)
print(f"SHARD_DONE {k}", flush=True)
