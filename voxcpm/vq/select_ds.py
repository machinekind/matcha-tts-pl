#!/usr/bin/env python3
"""
Selection for a dataset run (docs/final_dataset_recipe.md): per sentence, among takes that pass the v2 gate (gate_*.jsonl)
and the F0-range gate (<= 28 st), the Polish ending rule first (ending.py), then
  real-speech sentence (prio 1, <run>/real/<sid>.wav):  closest to the human recording (m_real)
  v2 / LLM sentence (<run>/ref/<sid>/r<i>.wav):         closest to the nearest of the 8 expressive readers (m_ref8)
Writes <run>/scores.jsonl (every take, resumable), <run>/selection.jsonl and a datagen-style set <run>/syn/
(texts.tsv, checks.jsonl, wav48/<sid>_a<j>.wav symlinks) for voxcpm/export_matcha.py.
DNSMOS BAK >= 4.10 is not applied here (no DNSMOS on the GPU box; the barista's mean BAK is 4.06 anyway).
  python voxcpm/vq/select_ds.py --run /root/e90/ds/barista --voice fav_f_scene_06_r4 --jobs 24
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
TOP8 = ["Pro", "Mas", "Sew", "Gło", "Pan", "Kop", "Krz", "Sta"]
RUN = VOICE = None


def score_sentence(m):
    import melody as M
    import ending as E
    sid = m["sid"]
    takes = sorted((RUN / "takes").glob(f"{sid}_s*.wav"))
    if not takes:
        return []
    real = RUN / "real" / f"{sid}.wav"
    if real.exists():
        refs, kind = [M.feats(real)], "human"
    else:
        refs = [M.feats(RUN / "ref" / sid / f"r{M.TAG.index(t)}.wav") for t in TOP8 if (RUN / "ref" / sid / f"r{M.TAG.index(t)}.wav").exists()]
        kind = "readers"
    qt = E.qtype(m["text"])
    out = []
    for f in takes:
        ft = M.feats(f)
        if kind == "human":
            q = M.dist_parts(refs[0], ft); tail = q["tail"] if q["tail"] == q["tail"] else q["whole"]
            d = (q["whole"] + tail) / 2; near = "human"
        else:
            ds = [M.dist(r, ft) for r in refs] if refs else [np.nan]
            ok = refs and not np.all(np.isnan(ds))           # a take with (almost) no voicing has no distance to any reader
            d = float(np.nanmin(ds)) if ok else np.nan; near = TOP8[int(np.nanargmin(ds))] if ok else None
        st = E.f0_clean(f, E.RANGES.get(VOICE))
        e = E.ending(st); ok, bad = E.verdict(qt, e)
        v = st[~np.isnan(st)]
        rng = float(np.percentile(v, 99) - np.percentile(v, 1)) if len(v) > 20 else None
        out.append({"id": f.stem, "sid": sid, "j": int(f.stem.rsplit("_s", 1)[1]), "kind": kind, "dist": round(float(d), 4) if d == d else None,
                    "nearest": near, "qt": qt, **e, "end_ok": ok, "end_bad": bad, "f0_range": round(rng, 1) if rng else None})
    return out


def main():
    global RUN, VOICE
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--voice", required=True); ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--no-pitch-rules", action="store_true", help="keep takes the gate failed only on pitch, and skip the 28 st melody-range limit")
    ap.add_argument("--utmos-min", type=float, default=3.2, help="UTMOS threshold (the gate's own is 3.2; a lower value re-admits takes it failed on UTMOS)")
    ap.add_argument("--no-ending-rule", action="store_true", help="rank by melody distance only")
    a = ap.parse_args(); RUN = Path(a.run); VOICE = a.voice
    man = [json.loads(l) for l in open(RUN / "manifest.jsonl", encoding="utf-8")]
    done = {}
    if (RUN / "scores.jsonl").exists():
        for l in open(RUN / "scores.jsonl"):
            r = json.loads(l); done.setdefault(r["sid"], set()).add(r["id"])
    todo = [m for m in man if len(done.get(m["sid"], ())) < len(list((RUN / "takes").glob(f"{m['sid']}_s*.wav")))]
    print("to score", len(todo), "sentences", flush=True)
    with Pool(a.jobs) as p, open(RUN / "scores.jsonl", "a") as fo:
        for k, rows in enumerate(p.imap_unordered(score_sentence, todo, chunksize=4)):
            for r in rows:
                if r["id"] not in done.get(r["sid"], ()):
                    fo.write(json.dumps(r) + "\n")
            if k % 500 == 0:
                print("scored", k, flush=True)
    import ending as E
    S = {}
    for l in open(RUN / "scores.jsonl"):
        r = json.loads(l)
        if r.get("rise") is not None:                     # re-judge with the current RULES (scores may predate a rule change)
            r["end_ok"], r["end_bad"] = E.verdict(r["qt"], r)
        S[r["id"]] = r
    G = {}
    for f in RUN.glob("gate_*.jsonl"):
        for l in open(f):
            g = json.loads(l); G[g["id"]] = g
    syn = RUN / "syn"; (syn / "wav48").mkdir(parents=True, exist_ok=True)
    stat = {"no take passes the gates": 0, "ending rule met": 0, "ending rule missed (least bad kept)": 0}
    with open(RUN / "selection.jsonl", "w") as fs, open(syn / "texts.tsv", "w", encoding="utf-8") as ft, open(syn / "checks.jsonl", "w") as fc:
        ft.write("id\tcat\ttext\tenglish\n")
        for m in man:
            rr = [S[i] for i in S if S[i]["sid"] == m["sid"]] if False else [r for r in (S.get(f"{m['sid']}_s{j}") for j in range(32)) if r]
            def gate_ok(i):
                g = G.get(i, {})
                if not g:
                    return False
                why = set(g.get("why") or [])
                if g.get("utmos") is not None and g["utmos"] >= a.utmos_min:
                    why.discard("utmos")
                elif "utmos" not in why and g.get("utmos") is not None:
                    why.add("utmos")
                if a.no_pitch_rules:
                    why.discard("pitch")
                return not why
            ok = [r for r in rr if gate_ok(r["id"]) and (a.no_pitch_rules or r["f0_range"] is None or r["f0_range"] <= 28) and r["dist"] is not None]
            if not ok:
                stat["no take passes the gates"] += 1; continue
            best = min(ok, key=lambda r: (0 if (r["end_ok"] or a.no_ending_rule) else 1 + r["end_bad"] // 2, r["dist"]))
            stat["ending rule met" if best["end_ok"] else "ending rule missed (least bad kept)"] += 1
            fs.write(json.dumps({"sid": m["sid"], "take": best["id"], "src": m["src"], "kind": best["kind"], "dist": best["dist"], "nearest": best["nearest"],
                                 "qt": best["qt"], "end_ok": best["end_ok"], "n_takes": len(rr), "n_pass": len(ok)}, ensure_ascii=False) + "\n")
            cat = m["src"].split(":")[1] if m["src"].startswith("v2:") else "corpus-" + m["sid"].split("_")[0]
            ft.write(f"{m['sid']}\t{cat}\t{m['text']}\t{m.get('english', '')}\n")
            fc.write(json.dumps({"id": m["sid"], "ok": True, "attempt": best["j"]}) + "\n")
            link = syn / "wav48" / f"{m['sid']}_a{best['j']}.wav"
            if not link.exists():
                os.symlink(RUN / "takes" / f"{best['id']}.wav", link)
    print(json.dumps(stat, indent=1))
    (RUN / "selection_stats.json").write_text(json.dumps(stat, indent=1))


if __name__ == "__main__":
    main()
