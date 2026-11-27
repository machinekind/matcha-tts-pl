#!/usr/bin/env python3
"""
Filtr niedopasowania tekst/audio (plan v3, stage 0): faster-whisper na każdym klipie, CER między transkrypcją a etykietą.
Wyjście CSV (resumowalne): file|speaker|cer|words_label|words_asr|asr
Klipy z CER > progu odpadają w build_mix_v3.py.

  python scripts/whisper_check.py --list data_v2/mix_v3_candidates.txt --out data_v2/whisper_check.csv --model large-v3-turbo --workers 4
--list: plik path|speaker|text (jak matcha_train.txt).
"""
import argparse
import csv
import re
import unicodedata
from multiprocessing import Pool
from pathlib import Path

_model = None


def norm(s):
    s = unicodedata.normalize("NFC", s.lower())
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def cer(a, b):
    a, b = norm(a), norm(b)
    if not a and not b:
        return 0.0
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[-1] / max(1, len(a))


DEVICE, COMPUTE = "cpu", "int8"


def _get(model_name):
    global _model
    if _model is None:
        from faster_whisper import WhisperModel
        _model = WhisperModel(model_name, device=DEVICE, compute_type=COMPUTE, cpu_threads=2)
    return _model


def one(args):
    path, spk, text, model_name = args
    try:
        m = _get(model_name)
        segs, _ = m.transcribe(path, language="pl", beam_size=1, vad_filter=False, condition_on_previous_text=False)
        asr = " ".join(s.text.strip() for s in segs)
        return [Path(path).name, spk, f"{cer(text, asr):.3f}", len(norm(text).split()), len(norm(asr).split()), asr]
    except Exception as e:  # noqa: BLE001
        return [Path(path).name, spk, "ERR", 0, 0, str(e)[:80]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="large-v3-turbo")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cpu", help="cpu | cuda (cuda: 1 proces, float16)")
    ap.add_argument("--relocate-root", default=None, help="podmień prefiks ścieżek: wszystko przed /data/<ds>/wavs/ na ROOT/<ds>/wavs/")
    a = ap.parse_args()
    global DEVICE, COMPUTE
    if a.device == "cuda":
        DEVICE, COMPUTE, a.workers = "cuda", "float16", 1
    done = set()
    if a.out.exists():
        for r in csv.reader(open(a.out, encoding="utf-8"), delimiter="|"):
            if r and r[0] != "file":
                done.add(r[0])
    todo = []
    for l in a.list.read_text(encoding="utf-8").splitlines():
        p, spk, text = l.split("|")[:3]
        if a.relocate_root:
            m = re.search(r"/(?:data|tts-data)/([^/|]+)/(wavs/[^|]+)$", p)
            if m:
                p = f"{a.relocate_root}/{m.group(1)}/{m.group(2)}"
        if Path(p).name not in done and Path(p).exists():
            todo.append((p, spk, text, a.model))
    print(f"{len(done)} done, {len(todo)} to do", flush=True)
    new = not a.out.exists()
    with open(a.out, "a", encoding="utf-8", newline="") as f, Pool(a.workers) as pool:
        w = csv.writer(f, delimiter="|")
        if new:
            w.writerow(["file", "speaker", "cer", "words_label", "words_asr", "asr"])
        for i, row in enumerate(pool.imap_unordered(one, todo, chunksize=4), 1):
            w.writerow(row)
            if i % 200 == 0:
                f.flush()
                print(f"{i}/{len(todo)}", flush=True)
    print("done", a.out)


if __name__ == "__main__":
    main()
