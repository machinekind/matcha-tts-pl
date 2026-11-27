#!/usr/bin/env python3
"""
Scores every take of the E78 recipe screen with the dataset's own quality gate (voxcpm/datacheck.py criteria) plus
UTMOSv2 and an intonation measure, on a GPU. Resumable: <root>/scores.jsonl, one line per take.
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python screen_eval.py ../out/screen_moss ../out/screen_vox --refs ../refs
Per take: teacher (moss / vox), voice, recipe (= the group folder), text id, take; gate fields as datacheck.py (letters-only
CER with Whisper large-v3 and digits suppressed, length ratio, UTMOS22 >= 3.2, Resemblyzer similarity to the anchor,
tempo, pitch); utmos2 (UTMOSv2, VoiceMOS 2024 system); f0sd (semitones within the take).
"""
import argparse
import csv
import json
import re
import unicodedata
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

ap = argparse.ArgumentParser()
ap.add_argument("roots", nargs="+")
ap.add_argument("--refs", required=True)
a = ap.parse_args()
DEV = "cuda:0"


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


def f0_track(y16):
    f0 = librosa.yin(y16, fmin=60, fmax=500, sr=16000, frame_length=1024, hop_length=256)
    rms = librosa.feature.rms(y=y16, frame_length=1024, hop_length=256)[0]
    return f0[(rms[:len(f0)] > 0.1 * rms.max()) & (f0 < 490)]


from faster_whisper import WhisperModel  # noqa: E402
from resemblyzer import VoiceEncoder, preprocess_wav  # noqa: E402
import utmosv2  # noqa: E402

asr = WhisperModel("large-v3", device="cuda", compute_type="float16")
no_digits = [i for t, i in asr.hf_tokenizer.get_vocab().items() if not t.startswith("<|") and (any(c.isdigit() for c in t) or any(x in t for x in "%$€£"))]
utmos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).eval().to(DEV)
u2 = utmosv2.create_model(pretrained=True, device=DEV)
enc = VoiceEncoder(verbose=False)
ANCHOR, F0REF = {}, {}

for root in map(Path, a.roots):
    out = root / "scores.jsonl"
    done = {json.loads(l)["file"] for l in out.read_text().splitlines()} if out.exists() else set()
    teacher = "vox" if "vox" in root.name else "moss"
    for vdir in sorted(p for p in root.iterdir() if (p / "manifest.csv").exists()):
        v = vdir.name
        if v not in ANCHOR:
            ANCHOR[v] = enc.embed_utterance(preprocess_wav(Path(a.refs) / f"{v}.wav"))
            ya, sra = sf.read(Path(a.refs) / f"{v}.wav", dtype="float32")
            F0REF[v] = float(np.median(f0_track(librosa.resample(ya.mean(1) if ya.ndim > 1 else ya, orig_sr=sra, target_sr=16000))))
        rows = list(csv.reader((vdir / "manifest.csv").open(encoding="utf-8"), delimiter="|"))
        with out.open("a", encoding="utf-8") as fo:
            for f, group, text, gen_s, dur_s in rows:
                key = f"{v}/{f}"
                if key in done or not (vdir / f).exists():
                    continue
                y, sr = sf.read(vdir / f, dtype="float32")
                y = y.mean(1) if y.ndim > 1 else y
                y16 = librosa.resample(y, orig_sr=sr, target_sr=16000)
                dur = len(y) / sr
                segs, _ = asr.transcribe(y16, language="pl", beam_size=1, condition_on_previous_text=False, without_timestamps=True,
                                         suppress_tokens=[-1] + no_digits, vad_filter=False)
                hyp = " ".join(s.text for s in segs).strip()
                rl, hl = letters(text), letters(hyp)
                e = edit(rl, hl); cer = e / max(1, len(rl))
                with torch.inference_mode():
                    mos = float(utmos(torch.from_numpy(y16)[None].to(DEV), 16000).item())
                mos2 = float(np.asarray(u2.predict(data=y16, sr=16000, device=DEV, verbose=False)).reshape(-1)[0])
                sim = float(np.dot(enc.embed_utterance(preprocess_wav(y16, 16000)), ANCHOR[v]))
                f0 = f0_track(y16)
                f0m = float(np.median(f0)) if len(f0) > 10 else 0.0
                f0sd = float(np.std(12 * np.log2(f0 / f0m))) if len(f0) > 10 else float("nan")
                lps = len(rl) / max(dur, 1e-3)
                why = []
                if not (cer <= 0.08 or (e <= 3 and len(rl) <= 40)): why.append("text")
                if not 0.8 <= len(hl) / max(1, len(rl)) <= 1.25: why.append("length")
                if mos < 3.2: why.append("utmos")
                if sim < (0.80 if dur >= 2.5 else 0.65): why.append("voice")
                if not 7 <= lps <= 22: why.append("tempo")
                if not 0.6 * F0REF[v] <= f0m <= 1.75 * F0REF[v]: why.append("pitch")
                if dur > 25: why.append("long")
                stem = Path(f).stem
                tid, take = (stem.rsplit("_t", 1) + ["0"])[:2]
                fo.write(json.dumps({"file": key, "teacher": teacher, "voice": v, "recipe": group, "id": tid, "take": int(take),
                                     "ok": not why, "why": why, "cer": round(cer, 3), "utmos": round(mos, 3), "utmos2": round(mos2, 3),
                                     "sim": round(sim, 3), "f0sd": round(f0sd, 2), "lps": round(lps, 1), "dur": round(dur, 2),
                                     "gen_s": float(gen_s), "hyp": hyp}, ensure_ascii=False) + "\n")
                fo.flush()
        print(f"{root.name}/{v} scored", flush=True)
print("SCREEN_EVAL_DONE", flush=True)
