#!/usr/bin/env python3
"""
50/50 speaker gender in the shared text set: about half of the texts with gendered first-person forms (zrobiłem, jestem
pewien…) were rewritten by Claude with feminine forms (data_v3/gender/fem_*.tsv: id, F|N, text; selection.tsv = the
random half). Every rewritten text replaces its masculine original under a new id <id>f, so each voice (male or female)
reads both forms and a model learns them independent of timbre. The masculine takes of replaced ids drop out of exports
because their id is no longer in texts.tsv.

  python3 voxcpm/gender_mix.py --texts data_v3/syn_fav2/texts.tsv          # in place (backup texts.tsv.pre_gender)
"""
import argparse, csv, glob, json, shutil
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
G = REPO / "data_v3/gender"


def feminine():
    out = {}
    for f in sorted(glob.glob(str(G / "fem_*.tsv"))):
        for l in open(f, encoding="utf-8"):
            i, st, t = l.rstrip("\n").split("\t")
            if st == "F":
                out[i] = t
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--texts", type=Path, required=True); a = ap.parse_args()
    fem = feminine()
    rows = list(csv.DictReader(a.texts.open(encoding="utf-8"), delimiter="\t")); cols = list(rows[0].keys())
    if any(r["id"].endswith("f") and r["id"][:-1] in fem for r in rows):
        print("already applied"); return
    shutil.copy(a.texts, a.texts.with_suffix(".tsv.pre_gender"))
    n = 0
    for r in rows:
        if r["id"] in fem:
            r["id"], r["text"] = r["id"] + "f", fem[r["id"]]; n += 1
    with a.texts.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", lineterminator="\n"); w.writeheader(); w.writerows(rows)
    (G / "feminine_ids.json").write_text(json.dumps(sorted(i + "f" for i in fem)), encoding="utf-8")
    print(f"{n} texts turned feminine ({len(fem)} rewrites available) in {a.texts}")


if __name__ == "__main__":
    main()
