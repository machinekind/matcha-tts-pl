#!/usr/bin/env python3
"""
Obiektywne metryki dla paczki syntez (manifest.csv z synth_samples.py):
  - WER/CER Whispera (zrozumiałość) względem zdania wejściowego,
  - UTMOS (SpeechMOS, torch.hub) – predykcja MOS,
  - std F0 w półtonach (librosa.pyin) – proxy ekspresji,
  - tempo: znaki/s i udział ciszy.
Użycie (venv Matcha, GPU): python scripts/eval_synth.py samples/c1/m0 samples/c1/m1 --out samples/c1/metrics.md
"""
import argparse
import csv
import re
import unicodedata
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch


def norm(t):
    t = unicodedata.normalize("NFC", t).lower()
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def edit(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--whisper", default="openai/whisper-large-v3")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    proc = WhisperProcessor.from_pretrained(a.whisper)
    asr = WhisperForConditionalGeneration.from_pretrained(a.whisper, torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
    try:
        utmos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).to(device).eval()
    except Exception as e:  # noqa: BLE001
        print("UTMOS niedostępny:", e)
        utmos = None

    lines = ["| paczka | głos | n | WER | CER | UTMOS | F0 std [półtony] | znaki/s | cisza % |", "|---|---|---|---|---|---|---|---|---|"]
    for d in a.dirs:
        rows = list(csv.reader((d / "manifest.csv").open(encoding="utf-8"), delimiter="|"))
        by_voice = {}
        for fname, voice, text in rows:
            by_voice.setdefault(voice, []).append((fname, text))
        for voice, items in by_voice.items():
            werr = wn = cerr = cn = 0
            mos, f0s, cps, sil = [], [], [], []
            for fname, text in items:
                y, sr = sf.read(d / fname, dtype="float32")
                y16 = librosa.resample(y, orig_sr=sr, target_sr=16000)
                feats = proc(y16, sampling_rate=16000, return_tensors="pt").input_features.to(device, asr.dtype)
                with torch.inference_mode():
                    ids = asr.generate(feats, language="pl", task="transcribe", num_beams=1, max_new_tokens=200)
                hyp = proc.batch_decode(ids, skip_special_tokens=True)[0]
                r, h = norm(text), norm(hyp)
                werr += edit(r.split(), h.split()); wn += len(r.split())
                cerr += edit(r, h); cn += len(r)
                if utmos is not None:
                    with torch.inference_mode():
                        mos.append(float(utmos(torch.from_numpy(y16)[None].to(device), 16000).item()))
                f0, vflag, _ = librosa.pyin(y, fmin=60, fmax=400, sr=sr)
                f0 = f0[~np.isnan(f0)]
                if len(f0) > 10:
                    f0s.append(float(np.std(12 * np.log2(f0 / np.median(f0)))))
                dur = len(y) / sr
                cps.append(len(r.replace(" ", "")) / dur)
                iv = librosa.effects.split(y, top_db=35)
                sil.append(100 * (1 - sum(e - s for s, e in iv) / len(y)))
            lines.append(f"| {d.name} | {voice} | {len(items)} | {werr/max(1,wn):.3f} | {cerr/max(1,cn):.3f} | "
                         f"{np.mean(mos) if mos else float('nan'):.2f} | {np.mean(f0s) if f0s else float('nan'):.2f} | {np.mean(cps):.1f} | {np.mean(sil):.0f} |")
            print(lines[-1], flush=True)
    text = "\n".join(lines)
    if a.out:
        a.out.write_text(text + "\n", encoding="utf-8")
        print("->", a.out)


if __name__ == "__main__":
    main()
