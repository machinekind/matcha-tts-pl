#!/usr/bin/env python3
"""
v2 quality gate (voxcpm/datacheck.py thresholds, same as clean.gate / ds20.gate) for every take of a dataset run, on GPU.
Appends <run>/gate_<i>.jsonl; resumable; --shard i/n splits takes by crc32(take id).
Extra recipe gates are applied in select_ds.py (BAK, F0 range need DNSMOS / pitch, not here).
  CUDA_VISIBLE_DEVICES=0 HOME=/root/e90/home python voxcpm/vq/gate_ds.py --run /root/e90/ds/barista --anchor <wav> --shard 0/2
"""
import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np
REPO_ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--anchor", required=True); ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    import librosa
    import soundfile as sf
    import torch
    sys.path.insert(0, str(REPO_ROOT / "voxcpm"))
    import datacheck as DC
    from faster_whisper import WhisperModel
    from resemblyzer import VoiceEncoder, preprocess_wav
    run = Path(a.run); si, sn = map(int, a.shard.split("/"))
    T = {m["sid"]: m["text"] for m in map(json.loads, open(run / "manifest.jsonl", encoding="utf-8"))}
    done = set()
    for f in run.glob("gate_*.jsonl"):
        done |= {json.loads(l)["id"] for l in open(f)}
    asr = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")
    no_digits = [i for t, i in asr.hf_tokenizer.get_vocab().items() if not t.startswith("<|") and (any(c.isdigit() for c in t) or any(x in t for x in "%$€£"))]
    utmos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).eval().cuda()
    enc = VoiceEncoder(device="cuda", verbose=False)
    ya, sra = sf.read(a.anchor, dtype="float32"); ya = ya.mean(1) if ya.ndim > 1 else ya
    anchor = enc.embed_utterance(preprocess_wav(ya, source_sr=sra))
    f0_ref = DC.f0_median(librosa.resample(ya, orig_sr=sra, target_sr=16000))
    files = sorted(f for f in (run / "takes").glob("*.wav") if zlib.crc32(f.stem.encode()) % sn == si and f.stem not in done)
    with open(run / f"gate_{si}.jsonl", "a") as fo:
        for f in files:
            sid = f.stem.rsplit("_s", 1)[0]
            if sid not in T:
                continue
            y, sr = sf.read(f, dtype="float32")
            y16 = librosa.resample(y, orig_sr=sr, target_sr=16000); dur = len(y) / sr
            segs, _ = asr.transcribe(y16, language="pl", beam_size=1, condition_on_previous_text=False, without_timestamps=True,
                                     suppress_tokens=[-1] + no_digits, vad_filter=False)
            hyp = " ".join(s.text for s in segs).strip()
            rl, hl = DC.letters(T[sid]), DC.letters(hyp); e = DC.edit(rl, hl); cer = e / max(1, len(rl))
            with torch.inference_mode():
                mos = float(utmos(torch.from_numpy(y16)[None].cuda(), 16000).item())
            sim = float(np.dot(enc.embed_utterance(preprocess_wav(y16, 16000)), anchor))
            f0m = DC.f0_median(y16); lps = len(rl) / max(dur, 1e-3)
            why = [w for w, bad in (("text", not (cer <= 0.08 or (e <= 3 and len(rl) <= 40))), ("length", not 0.8 <= len(hl) / max(1, len(rl)) <= 1.25),
                                    ("utmos", mos < 3.2), ("voice", sim < (0.80 if dur >= 2.5 else 0.65)), ("tempo", not 7 <= lps <= 22),
                                    ("pitch", not DC.PITCH_RANGE[0] * f0_ref <= f0m <= DC.PITCH_RANGE[1] * f0_ref), ("long", dur > 25)) if bad]
            fo.write(json.dumps({"id": f.stem, "ok": not why, "why": why, "cer": round(cer, 3), "utmos": round(mos, 2), "sim": round(sim, 3),
                                 "f0": round(f0m), "lps": round(lps, 1), "dur": round(dur, 2), "hyp": hyp}, ensure_ascii=False) + "\n")
            fo.flush()


if __name__ == "__main__":
    main()
