#!/usr/bin/env python3
"""
Generate the distillation dataset with one frozen VoxCPM2 voice (Apple GPU). Resumable: re-running skips what exists.
Works together with datacheck.py (CPU, run alongside): every clip gets a verdict; a rejected sentence is generated again
with a new seed, up to --max-attempts takes in total.

  voxcpm/.venv/bin/python voxcpm/datagen.py --voice fav2 --dir data_v3/syn_fav2     (or: voxcpm/datagen.sh start)

<dir>/texts.tsv (build_texts.py) -> <dir>/wav48/<id>_a<k>.wav + <dir>/gen.jsonl; verdicts come from <dir>/checks.jsonl.
Conditioning: anchor + continuation (steadiest), 10 diffusion steps (no gain above, see NOTES), cfg 2.0, silence trimmed.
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

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def jsonl(p):
    out = []
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass   # a line cut by a crash
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", required=True)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--max-attempts", type=int, default=3)
    a = ap.parse_args()
    d = a.dir if a.dir.is_absolute() else REPO / a.dir
    (d / "wav48").mkdir(parents=True, exist_ok=True)
    texts = list(csv.DictReader((d / "texts.tsv").open(encoding="utf-8"), delimiter="\t"))
    (d / "config.json").write_text(json.dumps({"voice": a.voice, "steps": a.steps, "cfg": a.cfg, "cond": "refcont", "max_attempts": a.max_attempts}, indent=1))
    (d / "gen.done").unlink(missing_ok=True)

    from voxcpm import VoxCPM
    tm = VoxCPM.from_pretrained(str(HERE / "models/VoxCPM2"), load_denoiser=False, device="mps" if torch.backends.mps.is_available() else "cpu").tts_model
    cache = torch.load(HERE / f"voices/{a.voice}.pt", weights_only=False)["cache"]
    sr = tm.sample_rate
    gen_log = d / "gen.jsonl"
    print(f"{len(texts)} sentences, voice {a.voice}", flush=True)

    def generate(r, k):
        seed = int(hashlib.md5(r["id"].encode()).hexdigest()[:6], 16) + 1000003 * k
        torch.manual_seed(seed); np.random.seed(seed % 2 ** 32)
        t0 = time.perf_counter()
        wav, _, _ = tm.generate_with_prompt_cache(target_text=r["text"], prompt_cache=cache, inference_timesteps=a.steps, cfg_value=a.cfg, retry_badcase=True)
        ms = round((time.perf_counter() - t0) * 1000)
        wav = wav.squeeze(0).float().cpu().numpy()
        _, (s, e) = librosa.effects.trim(wav, top_db=40, frame_length=2048, hop_length=256)
        p = int(0.08 * sr)
        wav = wav[max(0, s - p):min(len(wav), e + p)]
        sf.write(d / "wav48" / f"{r['id']}_a{k}.wav", wav, sr)
        with gen_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"id": r["id"], "attempt": k, "seed": seed, "dur": round(len(wav) / sr, 2), "ms": ms}) + "\n")

    t_start, n_done = time.perf_counter(), 0
    while True:
        gen = {(g["id"], g["attempt"]) for g in jsonl(gen_log)}
        checks = {}
        for c in jsonl(d / "checks.jsonl"):
            checks[(c["id"], c["attempt"])] = c["ok"]
        todo, pending = [], 0
        for r in texts:
            ks = sorted(k for (i, k) in gen if i == r["id"])
            if any(checks.get((r["id"], k)) for k in ks):
                continue                                   # accepted
            if not ks:
                todo.append((r, 0)); continue
            last = ks[-1]
            if (r["id"], last) not in checks:
                pending += 1; continue                     # waiting for the checker
            if last + 1 < a.max_attempts:
                todo.append((r, last + 1))                 # rejected: another take
        if not todo:
            if pending == 0:
                break
            time.sleep(20); continue
        for r, k in todo:
            if (d / "wav48" / f"{r['id']}_a{k}.wav").exists() and (r["id"], k) in gen:
                continue
            generate(r, k); n_done += 1
            if n_done % 25 == 0:
                el = time.perf_counter() - t_start
                print(f"{time.strftime('%H:%M')} generated {n_done} takes this run ({el / n_done:.1f} s each)", flush=True)
    (d / "gen.done").write_text(time.strftime("%Y-%m-%d %H:%M"))
    print("all sentences accepted or out of attempts", flush=True)


if __name__ == "__main__":
    main()
