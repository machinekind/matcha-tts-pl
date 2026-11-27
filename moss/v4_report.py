#!/usr/bin/env python3
"""
Morning report for the v4 overnight run: production male_voxcpm_2 Matcha vs the v4 model (7.5k steps and last), scored by
moss/screen_eval.py on held-out texts (samples/v4_eval/scores.jsonl, audio in samples/v4_eval/male_voxcpm_2/<model>/).
Writes samples/v4_eval/report.md (metrics per model and per text type, question endings, pitch movement) and
samples/v4_eval/listen.html (blind A/B/C, 1–5 ratings, reveal / copy, like the recipe-screen page).
  .venv-mac/bin/python moss/v4_report.py
"""
import html
import json
import random
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np

REPO = Path(__file__).resolve().parent.parent
S = REPO / "samples/v4_eval"
R = [json.loads(l) for l in (S / "scores.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
R = list({r["file"]: r for r in R}.values())
KIND = {"s": "short", "u": "utterance", "m": "turn", "l": "long", "y": "spoken", "o": "oasst2", "e": "eval-12"}
NAMES = {"prod": "production (current dataset)", "v4_7.5k": "v4, 7.5k steps (same as production)", "v4_last": "v4, last checkpoint",
         "v4_last_sdp": "v4, last checkpoint + stochastic durations (E64)"}
models = [m for m in ["prod", "v4_7.5k", "v4_last", "v4_last_sdp"] if any(r["recipe"] == m for r in R)]


def q_end(path):
    """final pitch movement of a question: median F0 of the last voiced 0.3 s minus the utterance median, semitones"""
    y, _ = librosa.load(path, sr=16000)
    f = librosa.yin(y, fmin=60, fmax=400, sr=16000, frame_length=1024, hop_length=160)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=160)[0][:len(f)]
    idx = np.where((rms > 0.1 * rms.max()) & (f < 390))[0]
    if len(idx) < 30:
        return np.nan
    tail = f[idx[idx >= idx[-1] - 30]]
    return float(12 * np.log2(np.median(tail) / np.median(f[idx])))


import csv
texts = {Path(f).stem: t for f, g, t, *_ in csv.reader((S / "male_voxcpm_2/manifest.csv").open(encoding="utf-8"), delimiter="|")}
L = ["# v4 overnight — production vs v4 (male_voxcpm_2)", "",
     f"{len(texts)} held-out texts (80 conversational screen texts + the 12 standard eval sentences), product settings, same vocoder.", "",
     "| model | pass (dataset gate) | CER | UTMOS22 | UTMOSv2 | similarity | F0 sd st | yes/no-question ending st |", "|---|---|---|---|---|---|---|---|"]
for m in models:
    rs = [r for r in R if r["recipe"] == m]
    qs = [q_end(S / "male_voxcpm_2" / f"{m}/{r['id']}.wav") for r in rs if r["id"] in ("s03", "s13", "u06", "u18", "m13", "s05")]
    L.append(f"| {NAMES[m]} | {100 * np.mean([r['ok'] for r in rs]):.0f}% | {np.mean([r['cer'] for r in rs]):.3f} | {np.mean([r['utmos'] for r in rs]):.2f} | "
             f"{np.mean([r['utmos2'] for r in rs]):.2f} | {np.mean([r['sim'] for r in rs]):.3f} | {np.nanmean([r['f0sd'] for r in rs]):.2f} | {np.nanmean(qs):+.1f} |")
L += ["", "UTMOSv2 by text type:", "", "| model | " + " | ".join(KIND.values()) + " |", "|---|" + "---|" * len(KIND)]
for m in models:
    by = defaultdict(list)
    for r in R:
        if r["recipe"] == m:
            by[KIND[r["id"][0]]].append(r["utmos2"])
    L.append(f"| {m} | " + " | ".join(f"{np.mean(by[k]):.2f}" if by[k] else "–" for k in KIND.values()) + " |")
(S / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))

IDS = ["s03", "s08", "s15", "s24", "u03", "u07", "u16", "u24", "u19", "m01", "m07", "m11", "m15", "l01", "l04", "y04", "ev01", "ev05"]
rnd = random.Random(1022)
H = []
for i in IDS:
    if i not in texts:
        continue
    opts = [m for m in models]; rnd.shuffle(opts)
    H.append(f'<div class="sent"><div class="txt"><b>{i}</b> {html.escape(texts[i])}</div><div class="row">')
    for n, m in enumerate(opts):
        key = f"male_voxcpm_2|{i}|{m}"
        H.append(f'<div class="clip"><span class="lab">{chr(65 + n)}</span><span class="rec" hidden>{html.escape(NAMES[m])}</span>'
                 f'<audio controls preload="none" src="male_voxcpm_2/{m}/{i}.wav"></audio><div class="rate" data-k="{html.escape(key)}">'
                 + "".join(f'<button data-v="{v}">{v}</button>' for v in range(1, 6)) + "</div></div>")
    H.append("</div></div>")
tpl = (REPO / "samples/screen/listen.html").read_text(encoding="utf-8")
head, rest = tpl.split('<div class="bar">', 1)
bar, _ = rest.split("</div>", 1)
script = tpl[tpl.index("<script>"):]
page = (head.replace("<title>Recipe screen listening</title>", "<title>v4 vs production</title>")
        + '<div class="bar">' + bar.replace("Recipe screen — blind", "v4 vs production — blind") + "</div>\n" + "\n".join(H) + "\n"
        + script.replace('"screen_ratings_v2"', '"v4_ratings"'))
(S / "listen.html").write_text(page, encoding="utf-8")
print(S / "listen.html")
