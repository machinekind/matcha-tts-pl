#!/usr/bin/env python3
"""
Statystyki per klip (Stage 0 planu v2): czas, głośność, cisza, F0 (yin) średnie/std w półtonach, UTMOS.
Wejście: katalog datasetu z piper_metadata.csv (plik|mówca|tekst) i wavs/. Wyjście: CSV (resumowalny).

  python scripts/clip_stats.py dgx-mirror/data/wl --out data_v2/clip_stats_wl.csv --workers 6

Kolumny: file|speaker|dur|rms_db|sil_frac|f0_mean|f0_std_st|voiced_frac|utmos|chars
"""
import argparse
import csv
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")

_utmos = None


def _model():
    global _utmos
    if _utmos is None:
        import torch
        torch.set_num_threads(2)
        _utmos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True, verbose=False).eval()
    return _utmos


def one(args):
    path, spk, text = args
    import numpy as np
    import soundfile as sf
    import librosa
    import torch
    try:
        y, sr = sf.read(path, dtype="float32")
        if y.ndim > 1:
            y = y.mean(1)
        dur = len(y) / sr
        if dur < 0.3:
            return None
        frame = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
        db = 20 * np.log10(np.maximum(frame, 1e-6))
        rms_db = float(20 * np.log10(np.sqrt(np.mean(y**2)) + 1e-9))
        sil = float(np.mean(db < db.max() - 40))
        y16 = librosa.resample(y, orig_sr=sr, target_sr=16000) if sr != 16000 else y
        f0 = librosa.yin(y16, fmin=60, fmax=400, sr=16000, frame_length=1024, hop_length=320)
        db16 = 20 * np.log10(np.maximum(librosa.feature.rms(y=y16, frame_length=1024, hop_length=320)[0], 1e-6))
        voiced = (db16 > db16.max() - 30)[: len(f0)]
        f0v = f0[voiced[: len(f0)]] if voiced.any() else f0
        f0v = f0v[(f0v > 60) & (f0v < 400)]
        if len(f0v) > 10:
            st = 12 * np.log2(f0v / np.median(f0v))
            f0_mean, f0_std = float(np.median(f0v)), float(np.std(st))
        else:
            f0_mean, f0_std = float("nan"), float("nan")
        with torch.inference_mode():
            u = float(_model()(torch.from_numpy(y16)[None], 16000))
        return [Path(path).name, spk, f"{dur:.2f}", f"{rms_db:.1f}", f"{sil:.3f}", f"{f0_mean:.1f}", f"{f0_std:.2f}",
                f"{float(voiced.mean()):.2f}", f"{u:.3f}", len(text)]
    except Exception as e:  # noqa: BLE001
        print("ERR", path, e, file=sys.stderr)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--min-speaker-clips", type=int, default=0, help="licz tylko mówców z >= N klipami w metadata")
    a = ap.parse_args()
    done = set()
    if a.out.exists():
        with open(a.out, encoding="utf-8") as f:
            for row in csv.reader(f, delimiter="|"):
                if row and row[0] != "file":
                    done.add(row[0])
    todo = []
    rows = [r for r in csv.reader(open(a.data_dir / "piper_metadata.csv", encoding="utf-8"), delimiter="|") if len(r) >= 3]
    if a.min_speaker_clips:
        from collections import Counter
        cnt = Counter(r[1] for r in rows)
        rows = [r for r in rows if cnt[r[1]] >= a.min_speaker_clips]
        print(f"mówców >= {a.min_speaker_clips} klipów: {sum(1 for c in cnt.values() if c >= a.min_speaker_clips)}/{len(cnt)}, klipów {len(rows)}")
    for row in rows:
            if row[0] in done:
                continue
            p = a.data_dir / "wavs" / row[0]
            if p.exists():
                todo.append((str(p), row[1], row[2]))
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(done)} done, {len(todo)} to do", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    new = not a.out.exists()
    with open(a.out, "a", encoding="utf-8", newline="") as f, Pool(a.workers) as pool:
        w = csv.writer(f, delimiter="|")
        if new:
            w.writerow(["file", "speaker", "dur", "rms_db", "sil_frac", "f0_mean", "f0_std_st", "voiced_frac", "utmos", "chars"])
        n = 0
        for row in pool.imap_unordered(one, todo, chunksize=8):
            if row:
                w.writerow(row)
                n += 1
                if n % 500 == 0:
                    f.flush()
                    print(f"{n}/{len(todo)}", flush=True)
    print("done", a.out)


if __name__ == "__main__":
    main()
