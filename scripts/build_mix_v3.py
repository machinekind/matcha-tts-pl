#!/usr/bin/env python3
"""
Plan v3 – zbiór bazowy i docelowy w jednym przebiegu, z wnioskami z v2:
  * tylko spójni lektorzy WL (+ AZON), bez YODAS/MLS
  * filtr niedopasowania tekst/audio: Whisper CER (data_v2/whisper_check.csv) + tempo znaków/s vs mediana lektora
  * etykiety „?” poprawione W BAZIE: rosnące → „?”, opadające kto/co → „?”, opadające inne → „.”
  * tokeny stylu ZAPROJEKTOWANE (nie k-means): zakres F0 (3 poziomy) × tempo (3 poziomy) × pytanie (0/1) = 18 tokenów,
    poziomy = tercyle w obrębie mówcy; `style_map.json` opisuje każdy token słowami
  * próbkowanie ∝ sqrt(h), val per mówca, rosnące pytania ×3
Wyjścia: data_v2/mix_v3 (baza, ~15 lektorów), data_v2/mix_v3_target (top-8), jak w v2 (+ style_map.json).

  python scripts/build_mix_v3.py --candidates data_v2/mix_v3_candidates.txt --whisper data_v2/whisper_check.csv --out data_v2
"""
import argparse
import csv
import json
import math
import random
import re
import shutil
import statistics as st
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
WH = re.compile(r"^\W*(co|kto|kogo|komu|czego|czemu|gdzie|kiedy|dlaczego|jak|jaki|jaka|jakie|jakich|ile|ilu|który|która|które|których|skąd|dokąd|po co|na co|o co|w czym|z kim|o kim|czyj|czyja|czyje)\b", re.I)
RANGE_NAMES = ["flat", "mid", "wide"]
RATE_NAMES = ["slow", "normal", "fast"]


def final_slope(path):
    import librosa
    import soundfile as sf
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)
    y = y[-int(0.9 * sr):]
    y16 = librosa.resample(y, orig_sr=sr, target_sr=16000)
    f0 = librosa.yin(y16, fmin=60, fmax=450, sr=16000, frame_length=1024, hop_length=160)
    db = 20 * np.log10(np.maximum(librosa.feature.rms(y=y16, frame_length=1024, hop_length=160)[0], 1e-6))
    f0 = f0[(db[: len(f0)] > db.max() - 30)]
    f0 = f0[(f0 > 60) & (f0 < 450)]
    if len(f0) < 8:
        return path, None
    n = len(f0)
    return path, float(12 * np.log2(np.median(f0[-n // 3:]) / np.median(f0[: n // 3])))


def tercile(v, lo, hi):
    return 0 if v <= lo else (2 if v >= hi else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", type=Path, default=REPO / "data_v2/mix_v3_candidates.txt")
    ap.add_argument("--whisper", type=Path, default=REPO / "data_v2/whisper_check.csv")
    ap.add_argument("--out", type=Path, default=REPO / "data_v2")
    ap.add_argument("--max-cer", type=float, default=0.15)
    ap.add_argument("--rate-tol", type=float, default=1.4, help="odrzuć klipy z tempem > tol × mediana mówcy")
    ap.add_argument("--top-readers", type=int, default=8)
    ap.add_argument("--q-oversample", type=int, default=3)
    ap.add_argument("--targets", nargs="*", default=["Bartosz Bielenia", "Katarzyna Faszczewska", "Wojciech Masiak", "Bartosz Głogowski", "Jan Staszczyk", "Marek Proszek", "Piotr Kopa", "Radosław Krzyżowski"],
                    help="finaliści (domyślnie top-8 z v2 potwierdzone odsłuchem: wśród nich Kopa i Głogowski – najlepsze głosy syntezy)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    rep = []

    stats = {}
    for ds in ("wl", "azon"):
        for r in csv.DictReader(open(a.out / f"clip_stats_{ds}.csv", encoding="utf-8"), delimiter="|"):
            stats[r["file"]] = r
    wh = {r["file"]: r for r in csv.DictReader(open(a.whisper, encoding="utf-8"), delimiter="|")} if a.whisper.exists() else {}

    # ------------------------------------------------------------ klipy kandydujące + filtr mismatch
    rows = []
    drop = defaultdict(int)
    for l in a.candidates.read_text(encoding="utf-8").splitlines():
        p, spk, text = l.split("|")[:3]
        f = Path(p).name
        s = stats.get(f)
        if s is None:
            drop["no_stats"] += 1
            continue
        w = wh.get(f)
        if w is not None and w["cer"] != "ERR" and float(w["cer"]) > a.max_cer:
            drop["whisper_cer"] += 1
            continue
        rows.append({"path": p, "spk": spk, "text": text.strip(), "file": f, "dur": float(s["dur"]), "f0_std": float(s["f0_std_st"]),
                     "rate": len(text) / float(s["dur"]), "utmos": float(s["utmos"])})
    by_spk = defaultdict(list)
    for r in rows:
        by_spk[r["spk"]].append(r)
    for spk, rs in by_spk.items():
        med = st.median(r["rate"] for r in rs)
        keep = [r for r in rs if r["rate"] <= a.rate_tol * med]
        drop["rate_outlier"] += len(rs) - len(keep)
        by_spk[spk] = keep
    rows = [r for rs in by_spk.values() for r in rs]
    rep.append(f"kandydatów {sum(1 for _ in a.candidates.read_text(encoding='utf-8').splitlines())}, po filtrach {len(rows)}; odrzucone: {dict(drop)}; Whisper pokrył {len(wh)} klipów")

    # ------------------------------------------------------------ pytania: zbocze końcówki dla klipów z „?”
    qpaths = sorted({r["path"] for r in rows if r["text"].endswith("?")})
    with Pool(8) as pool:
        slopes = dict(pool.map(final_slope, qpaths, chunksize=8))
    qstat = defaultdict(int)
    for r in rows:
        r["question"] = 0
        r["reps"] = 1
        if r["text"].endswith("?"):
            sl = slopes.get(r["path"])
            if sl is not None and sl > 1.0:
                r["question"] = 1
                r["reps"] = a.q_oversample
                qstat["rising_keep"] += 1
            elif WH.match(r["text"]):
                qstat["wh_keep"] += 1
            else:
                r["text"] = r["text"][:-1].rstrip(" ,;") + "."
                qstat["relabel_to_period"] += 1
    rep.append(f"pytania: {dict(qstat)}")

    # ------------------------------------------------------------ tokeny stylu: tercyle F0-std i tempa w obrębie mówcy
    for spk, rs in by_spk.items():
        rs = [r for r in rs if r in rows] if False else rs
        f0s = sorted(r["f0_std"] for r in rs if r["f0_std"] == r["f0_std"])
        rates = sorted(r["rate"] for r in rs)
        f_lo, f_hi = np.percentile(f0s, [33.3, 66.7]) if f0s else (0, 0)
        r_lo, r_hi = np.percentile(rates, [33.3, 66.7])
        for r in rs:
            rb = tercile(r["f0_std"], f_lo, f_hi) if r["f0_std"] == r["f0_std"] else 1
            tb = tercile(r["rate"], r_lo, r_hi)
            r["style"] = rb * 6 + tb * 2 + r["question"]
    style_map = {str(rb * 6 + tb * 2 + q): {"pitch_range": RANGE_NAMES[rb], "rate": RATE_NAMES[tb], "question": bool(q),
                                            "label": f"{RANGE_NAMES[rb]}-range · {RATE_NAMES[tb]}" + (" · question" if q else "")}
                 for rb in range(3) for tb in range(3) for q in range(2)}
    style_map["neutral"] = "7"  # mid-range · normal · statement
    cnt = defaultdict(int)
    for r in rows:
        cnt[r["style"]] += 1
    rep.append("tokeny stylu (18 = zakres F0 × tempo × pytanie), liczności: " + ", ".join(f"{k}:{cnt[k]}" for k in sorted(cnt)))

    # ------------------------------------------------------------ ranking lektorów (spójność, jak v2) → target
    wl_spk = [s for s in by_spk if not s.startswith("azon:")]
    def score(s):
        rs = by_spk[s]
        return st.pstdev([r["utmos"] for r in rs]) - 0.5 * st.mean([r["utmos"] for r in rs])
    targets = [t for t in a.targets if t in by_spk] or sorted(wl_spk, key=score)[: a.top_readers]
    order = targets + sorted([s for s in wl_spk if s not in targets], key=score)   # id 0..7 = finaliści (jak w v2), reszta wg spójności
    rep.append("lektorzy (id 0..): " + ", ".join(f"{i}.{s}" for i, s in enumerate(order)) + f"; TARGET = {len(targets)} pierwszych (lista v2, potwierdzona odsłuchem)")

    # ------------------------------------------------------------ id mówców, zapis
    spk_ids = {s: i for i, s in enumerate(order + [s for s in by_spk if s.startswith("azon:")])}
    spk_map = {str(i): {"source": "data/azon" if s.startswith("azon:") else "data/wl", "speaker": s.split(":", 1)[-1]} for s, i in spk_ids.items()}
    hours = {s: sum(r["dur"] for r in by_spk[s]) / 3600 for s in by_spk}

    def write_set(name, speakers, balance):
        out = a.out / name
        out.mkdir(parents=True, exist_ok=True)
        tr, va = [], []
        w = {s: math.sqrt(hours[s]) for s in speakers}
        total = sum(len(by_spk[s]) for s in speakers)
        for s in speakers:
            rs = sorted(by_spk[s], key=lambda r: r["file"])
            rng.shuffle(rs)
            nv = min(20, max(2, int(0.02 * len(rs))))
            val, train = rs[:nv], rs[nv:]
            factor = int(min(4, max(1, round(total * w[s] / sum(w.values()) / max(1, len(train)))))) if balance else 1
            va += val
            for _ in range(factor):
                for r in train:
                    tr += [r] * r["reps"]
        rng.shuffle(tr)
        line = lambda r: f"{r['path']}|{spk_ids[r['spk']]}|{r['text']}"
        for fn, rs in (("matcha_train", tr), ("matcha_val", va)):
            (out / f"{fn}.txt").write_text("\n".join(line(r) for r in rs) + "\n", encoding="utf-8")
            (out / f"{fn}_style.txt").write_text("\n".join(f"{line(r)}|{r['style']}" for r in rs) + "\n", encoding="utf-8")
        (out / "speaker_map.json").write_text(json.dumps(spk_map, ensure_ascii=False, indent=1))
        (out / "speakers.json").write_text(json.dumps({v["speaker"]: int(k) for k, v in spk_map.items()}, ensure_ascii=False, indent=1))
        (out / "sources_list.json").write_text(json.dumps(sorted({"data/wl"} | ({"data/azon"} if any(s.startswith("azon:") for s in speakers) else set()))))
        (out / "style_map.json").write_text(json.dumps(style_map, ensure_ascii=False, indent=1))
        (out / "style_centroids.json").write_text(json.dumps({"counts": [cnt.get(i, 0) for i in range(18)], "neutral": 7, "designed": True}))
        h = sum(r["dur"] for r in tr) / 3600
        rep.append(f"**{name}**: train {len(tr)} linii ({h:.1f} h z powtórzeniami), val {len(va)}, mówców {len(speakers)} (n_spks = {len(spk_map)})")

    write_set("mix_v3", list(spk_ids), balance=True)
    write_set("mix_v3_target", targets, balance=False)
    (a.out / "report_mix_v3.md").write_text("# mix_v3\n\n" + "\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
