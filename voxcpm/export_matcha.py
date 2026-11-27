#!/usr/bin/env python3
"""
Export a generated distillation set (data_v3/<set>) as a Matcha training set, in the same format as data_v2/mix_v3:
  <out>/wavs/<id>.wav            22 050 Hz mono, scripts/prepare_dataset.process_audio (trim 40 dB, peak 0.95, 50 ms pads)
  <out>/matcha_{train,val}.txt   path|spk|text            text with English spans in braces -> cleaner polish_mixed_cleaners
  <out>/matcha_{train,val}_style.txt  path|spk|text|style   style tokens as in v3: F0-range tercile × tempo tercile × rising question
  <out>/style_map.json, metadata.csv (id|cat|text|marked|dur|style|take), credits.jsonl (release attribution), report.md

Per sentence the accepted take with intact English words is used (else the first accepted). Excluded: category
"literary", sentences flagged in the review page (flags.json), sentences without an accepted take. The text is exactly
what VoxCPM2 read (no question relabelling: the teacher's intonation is the ground truth), and style tokens carry pitch
range × tempo only (question bit always 0) — question intonation is learned from the text.

  .venv-mac/bin/python voxcpm/export_matcha.py --set data_v3/syn_fav2 --out data_v3/matcha_fav2 --spk 0
"""
import argparse
import csv
import hashlib
import json
import random
import statistics as st
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts")); sys.path.insert(0, str(REPO / "voxcpm"))
from build_mix_v3 import RANGE_NAMES, RATE_NAMES, WH, final_slope, tercile  # noqa: E402
from english_markup import bases_of, mark  # noqa: E402
# words the writers marked as English that Poles say the Polish way: no English phonemes for them
from english_detect import READ_AS_POLISH as _RAP, mark_english  # noqa: E402  one list for training markup and run-time detection
READ_AS_POLISH = _RAP | {"Duolingo".lower()}


def jsonl(p):
    out = []
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def convert(job):
    src, dst = job
    import librosa
    import soundfile as sf
    from prepare_dataset import process_audio
    y, sr = sf.read(src, dtype="float32")
    y = process_audio(y, sr)
    sf.write(dst, y, 22050, subtype="PCM_16")
    y16 = librosa.resample(y, orig_sr=22050, target_sr=16000)
    f0 = librosa.yin(y16, fmin=60, fmax=400, sr=16000, frame_length=1024)
    rms = librosa.feature.rms(y=y16, frame_length=1024, hop_length=256)[0]
    v = f0[(rms > 0.1 * rms.max()) & (f0 < 390)]
    f0sd = float(np.std(12 * np.log2(v / np.median(v)))) if len(v) > 20 else float("nan")
    return dst, len(y) / 22050, f0sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", type=Path, default=REPO / "data_v3/syn_fav2")
    ap.add_argument("--out", type=Path, default=REPO / "data_v3/matcha_fav2")
    ap.add_argument("--spk", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    d = a.set if a.set.is_absolute() else REPO / a.set
    out = a.out if a.out.is_absolute() else REPO / a.out
    (out / "wavs").mkdir(parents=True, exist_ok=True)
    rows = {r["id"]: r for r in csv.DictReader((d / "texts.tsv").open(encoding="utf-8"), delimiter="\t")}
    flags = json.loads((d / "flags.json").read_text(encoding="utf-8")) if (d / "flags.json").exists() else {}
    takes = defaultdict(list)
    for c in jsonl(d / "checks.jsonl"):
        if c["ok"]:
            takes[c["id"]].append(c)
    stat = Counter()
    sel = []
    for i, r in rows.items():
        if r["cat"] == "literary":
            stat["excluded literary"] += 1; continue
        if i in flags:
            stat["flagged by reviewer"] += 1; continue
        if not takes.get(i):
            stat["no accepted take"] += 1; continue
        t = next((c for c in takes[i] if c.get("en_ok") is not False), takes[i][0])
        sel.append((r, t))
    bases = bases_of(list(rows.values()))
    jobs = [(str(d / "wav48" / f"{r['id']}_a{t['attempt']}.wav"), str(out / "wavs" / f"{r['id']}.wav")) for r, t in sel]
    with Pool(8) as pool:
        res = {dst: (dur, f0sd) for dst, dur, f0sd in pool.map(convert, jobs, chunksize=16)}
    # questions: final pitch slope of clips ending with "?"
    qpaths = [str(out / "wavs" / f"{r['id']}.wav") for r, _ in sel if r["text"].rstrip().endswith("?")]
    with Pool(8) as pool:
        slopes = dict(pool.map(final_slope, qpaths, chunksize=8))
    items = []
    for r, t in sel:
        p = str(out / "wavs" / f"{r['id']}.wav")
        dur, f0sd = res[p]
        text = r["text"].strip()   # exactly what VoxCPM read: its intonation is the ground truth (no "?" relabelling)
        q = 0                      # no question bit: question intonation comes from the text, as with the teacher
        if text.endswith("?"):
            sl = slopes.get(p)
            stat["question, teacher rising" if sl is not None and sl > 1.0 else "question, teacher falling/level"] += 1
        spans = [s for s in (r.get("english") or "").split(",") if s.strip() and s.strip().lower() not in READ_AS_POLISH]
        marked = mark_english(mark(text, spans, bases) if spans else text)   # writers' spans + the run-time detector (same markup at inference)
        items.append({"id": r["id"], "cat": r["cat"], "path": p, "text": text, "marked": marked, "dur": dur, "f0sd": f0sd,
                      "rate": len(text) / dur, "q": q, "take": t["attempt"]})
    f0s = sorted(x["f0sd"] for x in items if x["f0sd"] == x["f0sd"]); rates = sorted(x["rate"] for x in items)
    f_lo, f_hi = np.percentile(f0s, [33.3, 66.7]); r_lo, r_hi = np.percentile(rates, [33.3, 66.7])
    for x in items:
        rb = tercile(x["f0sd"], f_lo, f_hi) if x["f0sd"] == x["f0sd"] else 1
        x["style"] = rb * 6 + tercile(x["rate"], r_lo, r_hi) * 2 + x["q"]
    # validation = a fixed function of the text id (same sentences held out for every voice reading the same texts)
    val = {x["id"] for x in items if int(hashlib.md5(f"{a.seed}:{x['id'].rstrip('f')}".encode()).hexdigest()[:8], 16) / 16 ** 8 < a.val_frac}
    line = lambda x: f"{x['path']}|{a.spk}|{x['marked']}"
    for name, part in (("train", [x for x in items if x["id"] not in val]), ("val", [x for x in items if x["id"] in val])):
        (out / f"matcha_{name}.txt").write_text("\n".join(line(x) for x in part) + "\n", encoding="utf-8")
        (out / f"matcha_{name}_style.txt").write_text("\n".join(f"{line(x)}|{x['style']}" for x in part) + "\n", encoding="utf-8")
    style_map = {str(rb * 6 + tb * 2 + q): {"pitch_range": RANGE_NAMES[rb], "rate": RATE_NAMES[tb], "question": bool(q),
                                            "label": f"{RANGE_NAMES[rb]}-range · {RATE_NAMES[tb]}" + (" · question" if q else "")}
                 for rb in range(3) for tb in range(3) for q in range(2)}
    style_map["neutral"] = "8"   # mid-range · normal (v3 had "7" = mid-range · slow · question by mistake)
    (out / "style_map.json").write_text(json.dumps(style_map, ensure_ascii=False, indent=1))
    with (out / "metadata.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="|"); w.writerow(["id", "cat", "text", "marked", "dur", "style", "take", "split"])
        for x in items:
            w.writerow([x["id"], x["cat"], x["text"], x["marked"], f"{x['dur']:.2f}", x["style"], x["take"], "val" if x["id"] in val else "train"])
    keep = {x["id"] for x in items}
    cred = [c for c in jsonl(d / "credits.jsonl") if c["id"] in keep]
    (out / "credits.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cred), encoding="utf-8")
    hours = sum(x["dur"] for x in items) / 3600
    durs = sorted(x["dur"] for x in items)
    cats = Counter(x["cat"].split("-")[0] if not x["cat"].startswith("assistant") else x["cat"] for x in items)
    rep = [f"# Matcha export of {d.name}", "", f"{len(items)} clips, {hours:.2f} h (train {len(items) - len(val)}, val {len(val)}); "
           f"durations median {durs[len(durs) // 2]:.1f} s, p90 {durs[int(.9 * len(durs))]:.1f} s, max {durs[-1]:.1f} s; ≥ 10 s: "
           f"{sum(x['dur'] for x in items if x['dur'] >= 10) / 3600:.2f} h", "", f"skipped / relabelled: {dict(stat)}", "",
           f"categories: {dict(cats)}", "", f"English spans marked: {sum(x['marked'].count('{') for x in items)} in {sum('{' in x['marked'] for x in items)} clips",
           "", f"style tokens: {dict(sorted(Counter(x['style'] for x in items).items()))}", "", "cleaner: polish_mixed_cleaners; speaker id " + str(a.spk)]
    (out / "report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
