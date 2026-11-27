#!/usr/bin/env python3
"""
voxcpm/datacheck.py on a CUDA GPU (Whisper large-v3 fp16 instead of large-v3-turbo int8 on the CPU; same criteria, same
checks.jsonl records, so voxcpm/export_matcha.py reads the result unchanged). Scores every take listed in gen_*.jsonl that
has no verdict yet; with --loop it keeps polling until <dir>/<stop file> exists.
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python datacheck_gpu.py --dir ../data/syn_v4_male_voxcpm_2 --voice male_voxcpm_2 --refs ../refs --loop
A take passes when: letters-only CER <= 8 % (or <= 3 edits for lines <= 40 letters), length ratio 0.8-1.25, UTMOS22 >= 3.2,
similarity to the anchor >= 0.80 (>= 0.65 under 2.5 s), 7-22 letters/s, median F0 0.6-1.75 x the anchor's, <= 25 s.
"""
import argparse
import csv
import zlib
import json
import re
import time
import unicodedata
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--dir", type=Path, required=True)
ap.add_argument("--voice", required=True)
ap.add_argument("--refs", type=Path, required=True)
ap.add_argument("--loop", action="store_true")
ap.add_argument("--stop", default="gate.stop")
ap.add_argument("--shard", default="0/1", help="k/n: score only takes whose id hashes to k (several gates in parallel, disjoint)")
a = ap.parse_args()
SK, SN = map(int, a.shard.split("/"))


def letters(t):
    t = unicodedata.normalize("NFD", t.lower().replace("ł", "l"))
    return re.sub(r"[^a-z]", "", "".join(c for c in t if not unicodedata.combining(c)))


def edit(x, y):
    prev = list(range(len(y) + 1))
    for i, p in enumerate(x, 1):
        cur = [i]
        for j, q in enumerate(y, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (p != q)))
        prev = cur
    return prev[-1]


def f0_median(y16):
    f0 = librosa.yin(y16, fmin=60, fmax=500, sr=16000, frame_length=1024, hop_length=256)
    rms = librosa.feature.rms(y=y16, frame_length=1024, hop_length=256)[0]
    v = f0[(rms[:len(f0)] > 0.1 * rms.max()) & (f0 < 490)]
    return float(np.median(v)) if len(v) > 10 else 0.0


def jsonl(p):
    out = []
    for line in p.read_text(encoding="utf-8").splitlines() if p.exists() else []:
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


from faster_whisper import WhisperModel  # noqa: E402
from resemblyzer import VoiceEncoder, preprocess_wav  # noqa: E402

asr = WhisperModel("large-v3", device="cuda", compute_type="float16")
no_digits = [i for t, i in asr.hf_tokenizer.get_vocab().items() if not t.startswith("<|") and (any(c.isdigit() for c in t) or any(x in t for x in "%$€£"))]
utmos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).eval().to("cuda")
enc = VoiceEncoder(verbose=False)
anchor = enc.embed_utterance(preprocess_wav(a.refs / f"{a.voice}.wav"))
ya, sra = sf.read(a.refs / f"{a.voice}.wav", dtype="float32")
f0_ref = f0_median(librosa.resample(ya.mean(1) if ya.ndim > 1 else ya, orig_sr=sra, target_sr=16000))
f0_lo, f0_hi = 0.6 * f0_ref, 1.75 * f0_ref
T = {r["id"]: r for r in csv.DictReader((a.dir / "texts.tsv").open(encoding="utf-8"), delimiter="\t")}
out = a.dir / "checks.jsonl"   # shards append to one file: one small write per line (O_APPEND, atomic)
print(f"gate ready: pitch {f0_lo:.0f}-{f0_hi:.0f} Hz, {len(T)} texts", flush=True)
while True:
    T = {r["id"]: r for r in csv.DictReader((a.dir / "texts.tsv").open(encoding="utf-8"), delimiter="\t")}   # may grow
    done = {(c["id"], c["attempt"]) for c in jsonl(out)}
    todo = [g for p in sorted(a.dir.glob("gen_*.jsonl")) for g in jsonl(p) if (g["id"], g["attempt"]) not in done and g["id"] in T
            and zlib.crc32(g["id"].encode()) % SN == SK]
    if not todo:
        if not a.loop or (a.dir / a.stop).exists():
            break
        time.sleep(20); continue
    with out.open("a", encoding="utf-8") as fo:
        for g in todo:
            f = a.dir / "wav48" / f"{g['id']}_a{g['attempt']}.wav"
            y, sr = sf.read(f, dtype="float32")
            y16 = librosa.resample(y, orig_sr=sr, target_sr=16000)
            dur = len(y) / sr
            segs, _ = asr.transcribe(y16, language="pl", beam_size=1, condition_on_previous_text=False, without_timestamps=True,
                                     suppress_tokens=[-1] + no_digits, vad_filter=False)
            hyp = " ".join(s.text for s in segs).strip()
            ref = T[g["id"]]["text"]
            rl, hl = letters(ref), letters(hyp)
            e = edit(rl, hl); cer = e / max(1, len(rl))
            with torch.inference_mode():
                mos = float(utmos(torch.from_numpy(y16)[None].to("cuda"), 16000).item())
            sim = float(np.dot(enc.embed_utterance(preprocess_wav(y16, 16000)), anchor))
            f0m = f0_median(y16)
            lps = len(rl) / max(dur, 1e-3)
            why = []
            if not (cer <= 0.08 or (e <= 3 and len(rl) <= 40)): why.append("text")
            if not 0.8 <= len(hl) / max(1, len(rl)) <= 1.25: why.append("length")
            if mos < 3.2: why.append("utmos")
            if sim < (0.80 if dur >= 2.5 else 0.65): why.append("voice")
            if not 7 <= lps <= 22: why.append("tempo")
            if not f0_lo <= f0m <= f0_hi: why.append("pitch")
            if dur > 25: why.append("long")
            spans = [x for x in (T[g["id"]].get("english") or "").split(",") if x.strip()]
            en_ok = all(letters(s) in hl for s in spans) if spans else None
            fo.write(json.dumps({"id": g["id"], "attempt": g["attempt"], "ok": not why, "why": why, "en_ok": en_ok, "cer": round(cer, 3),
                                 "utmos": round(mos, 2), "sim": round(sim, 3), "f0": round(f0m), "lps": round(lps, 1), "dur": round(dur, 2),
                                 "peak": round(float(np.abs(y).max()), 3), "hyp": hyp}, ensure_ascii=False) + "\n")
            fo.flush()
    print(f"{time.strftime('%H:%M')} scored {len(todo)}", flush=True)
print("GATE_DONE", flush=True)
