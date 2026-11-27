#!/usr/bin/env python3
"""
Quality gate for datagen.py (CPU, runs alongside it): every generated take gets a verdict in <dir>/checks.jsonl.
Rejected takes are generated again by datagen.py with a new seed.

  HF_HUB_OFFLINE=1 .venv-mac/bin/python voxcpm/datacheck.py --dir data_v3/syn_fav2 --voice male_voxcpm_1

A take passes when:
  - Whisper large-v3-turbo (digits suppressed, so numbers come back as words) reads back the text: letter-level CER ≤ 8 %
    (or ≤ 3 edits for short lines), length ratio 0.8–1.25 (catches dropped or hallucinated words),
  - UTMOS ≥ 3.2,
  - speaker similarity (Resemblyzer) to the frozen voice's anchor ≥ 0.80 (≥ 0.65 under 2.5 s: short clips embed poorly),
  - tempo 7–22 letters/s, median F0 75–220 Hz, duration ≤ 25 s.
"""
import argparse
import json
import re
import time
import unicodedata
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

REPO = Path(__file__).resolve().parent.parent


def letters(t):
    """letters only, diacritics folded: the gate is about missing / extra words, not Whisper's ó-o or foreign-letter slips"""
    t = unicodedata.normalize("NFD", t.lower().replace("ł", "l"))
    return re.sub(r"[^a-z]", "", "".join(c for c in t if not unicodedata.combining(c)))


def edit(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def en_ok(spans, hyp_letters):
    """soft check (not a rejection): every English span comes back verbatim in the transcript. Whisper often spells a
    correctly pronounced loan word the Polish way (summary -> samery), so a miss means "listen", and a take that passes is
    preferred when there are several. None = no English in the sentence."""
    return all(letters(s) in hyp_letters for s in spans) if spans else None


def jsonl(p):
    out = []
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


PITCH_RANGE = (0.6, 1.75)   # × the voice's reference F0 (male_voxcpm_1: 127 Hz -> 76–222 Hz, the former fixed 75–220 Hz gate)


def f0_median(y16):
    """median F0 (Hz) of the voiced, louder frames of a 16 kHz signal; 0 when too little is voiced"""
    f0 = librosa.yin(y16, fmin=60, fmax=500, sr=16000, frame_length=1024)
    rms = librosa.feature.rms(y=y16, frame_length=1024, hop_length=256)[0]
    v = f0[(rms[:len(f0)] > 0.1 * rms.max()) & (f0 < 490)]
    return float(np.median(v)) if len(v) > 10 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--voice", required=True)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    d = a.dir if a.dir.is_absolute() else REPO / a.dir
    torch.set_num_threads(4)
    from faster_whisper import WhisperModel
    from resemblyzer import VoiceEncoder, preprocess_wav
    asr = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8", cpu_threads=a.threads)
    # numbers must come back as words: suppress text tokens with digits / % / currency signs (not the special
    # <|...|> tokens: timestamps contain digits, suppressing them derails decoding into garbage)
    no_digits = [i for t, i in asr.hf_tokenizer.get_vocab().items() if not t.startswith("<|") and (any(c.isdigit() for c in t) or any(x in t for x in "%$€£"))]
    utmos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).eval()
    enc = VoiceEncoder(verbose=False)
    anchor = enc.embed_utterance(preprocess_wav(REPO / f"voxcpm/voices/{a.voice}.wav"))
    ya, sra = sf.read(REPO / f"voxcpm/voices/{a.voice}.wav", dtype="float32")
    f0_ref = f0_median(librosa.resample(ya.mean(1) if ya.ndim > 1 else ya, orig_sr=sra, target_sr=16000))
    f0_lo, f0_hi = PITCH_RANGE[0] * f0_ref, PITCH_RANGE[1] * f0_ref
    print(f"pitch gate {f0_lo:.0f}–{f0_hi:.0f} Hz (voice reference {f0_ref:.0f} Hz)", flush=True)
    texts, english = {}, {}
    for line in (d / "texts.tsv").read_text(encoding="utf-8").splitlines()[1:]:
        i, _c, t, *rest = line.split("\t")
        texts[i] = t; english[i] = [x for x in (rest[0] if rest else "").split(",") if x.strip()]
    out = d / "checks.jsonl"
    print("checker ready", flush=True)
    n = 0
    while True:
        done = {(c["id"], c["attempt"]) for c in jsonl(out)}
        todo = [g for g in jsonl(d / "gen.jsonl") if (g["id"], g["attempt"]) not in done and g["id"] in texts]   # takes of ids no longer in texts.tsv (e.g. replaced by <id>f, voxcpm/gender_mix.py) are skipped
        if not todo:
            if (d / "gen.done").exists():
                break
            time.sleep(15); continue
        for g in todo:
            f = d / "wav48" / f"{g['id']}_a{g['attempt']}.wav"
            y, sr = sf.read(f, dtype="float32")
            y16 = librosa.resample(y, orig_sr=sr, target_sr=16000)
            dur = len(y) / sr
            segs, _ = asr.transcribe(y16, language="pl", beam_size=1, condition_on_previous_text=False, without_timestamps=True, suppress_tokens=[-1] + no_digits, vad_filter=False)
            hyp = " ".join(s.text for s in segs).strip()
            ref = texts[g["id"]]
            rl, hl = letters(ref), letters(hyp)
            e = edit(rl, hl)
            cer = e / max(1, len(rl))
            with torch.inference_mode():
                mos = float(utmos(torch.from_numpy(y16)[None], 16000).item())
            sim = float(np.dot(enc.embed_utterance(preprocess_wav(y16, 16000)), anchor))
            f0m = f0_median(y16)
            lps = len(rl) / max(dur, 1e-3)
            why = []
            if not (cer <= 0.08 or (e <= 3 and len(rl) <= 40)):
                why.append("text")
            if not 0.8 <= len(hl) / max(1, len(rl)) <= 1.25:
                why.append("length")
            if mos < 3.2:
                why.append("utmos")
            if sim < (0.80 if dur >= 2.5 else 0.65):
                why.append("voice")
            if not 7 <= lps <= 22:
                why.append("tempo")
            if not f0_lo <= f0m <= f0_hi:
                why.append("pitch")
            if dur > 25:
                why.append("long")
            rec = {"id": g["id"], "attempt": g["attempt"], "ok": not why, "why": why, "en_ok": en_ok(english[g["id"]], hl), "cer": round(cer, 3), "utmos": round(mos, 2), "sim": round(sim, 3),
                   "f0": round(f0m), "lps": round(lps, 1), "dur": round(dur, 2), "peak": round(float(np.abs(y).max()), 3), "hyp": hyp}
            with out.open("a", encoding="utf-8") as fo:
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
            if n % 50 == 0:
                print(f"{time.strftime('%H:%M')} checked {n}", flush=True)
    print("checker done", flush=True)


if __name__ == "__main__":
    main()
