#!/usr/bin/env python3
"""Published v2 recipe (datagen.py) on batched takes: per sentence the FIRST take (s0, s1, s2, ...) that passes the gate is kept.
Changes vs v2 (listener 17.11): no pitch rule (the gate's F0 range), and the UTMOS threshold may be set per voice.

  --pending OUT   write the manifest lines of sentences with no passing take yet (the next retake round)
  --auto-thr      print the UTMOS threshold for this voice from the s0 takes: min(3.2, max(2.8, median - 0.25)), 0.1 steps
                  (female_voxcpm_2 median 3.64 -> 3.2 as published; f01x06_a05 3.16 -> 2.9, the value the listener chose)
  default         write selection.jsonl + syn/ (texts.tsv, checks.jsonl, wav48 links) like select_ds.py
"""
import argparse
import json
import os
import statistics
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--manifest", default="manifest_all.jsonl")
    ap.add_argument("--utmos-min", type=float, default=3.2); ap.add_argument("--pending"); ap.add_argument("--auto-thr", action="store_true")
    a = ap.parse_args(); run = Path(a.run)
    man = [json.loads(l) for l in open(run / a.manifest, encoding="utf-8")]
    G = {}
    for f in run.glob("gate_*.jsonl"):
        for l in open(f):
            g = json.loads(l); G[g["id"]] = g
    if a.auto_thr:
        u = [g["utmos"] for i, g in G.items() if i.endswith("_s0") and g.get("utmos") is not None]
        med = statistics.median(u)
        print(f"{min(3.2, max(2.8, int((med - 0.25) * 10 + 1e-6) / 10)):.1f}")
        return

    def ok(i):
        g = G.get(i)
        if not g:
            return False
        why = set(g.get("why") or []) - {"pitch", "utmos"}
        return not why and g.get("utmos") is not None and g["utmos"] >= a.utmos_min

    def first(m):
        for j in range(32):
            i = f"{m['sid']}_s{j}"
            if not (run / "takes" / f"{i}.wav").exists():
                return None
            if ok(i):
                return j
        return None

    if a.pending:
        with open(a.pending, "w", encoding="utf-8") as f:
            for m in man:
                if first(m) is None:
                    f.write(json.dumps(m, ensure_ascii=False) + "\n")
        return
    syn = run / "syn"; (syn / "wav48").mkdir(parents=True, exist_ok=True)
    stat = {"kept": 0, "no passing take": 0, "by attempt": {}}
    with open(run / "selection.jsonl", "w") as fs, open(syn / "texts.tsv", "w", encoding="utf-8") as ft, open(syn / "checks.jsonl", "w") as fc:
        ft.write("id\tcat\ttext\tenglish\n")
        for m in man:
            j = first(m)
            if j is None:
                stat["no passing take"] += 1; continue
            i = f"{m['sid']}_s{j}"; stat["kept"] += 1; stat["by attempt"][j] = stat["by attempt"].get(j, 0) + 1
            fs.write(json.dumps({"sid": m["sid"], "take": i, "src": m["src"], "qt": m.get("qt"), "attempt": j, "utmos": G[i]["utmos"]},
                                ensure_ascii=False) + "\n")
            cat = m["src"].split(":")[1] if m["src"].startswith("v2:") else "corpus-" + m["sid"].split("_")[0]
            ft.write(f"{m['sid']}\t{cat}\t{m['text']}\t{m.get('english', '')}\n")
            fc.write(json.dumps({"id": m["sid"], "ok": True, "attempt": j}) + "\n")
            link = syn / "wav48" / f"{m['sid']}_a{j}.wav"
            if not link.exists():
                os.symlink(run / "takes" / f"{i}.wav", link)
    stat["utmos_min"] = a.utmos_min
    print(json.dumps(stat, indent=1))
    (run / "selection_stats.json").write_text(json.dumps(stat, indent=1))


if __name__ == "__main__":
    main()
