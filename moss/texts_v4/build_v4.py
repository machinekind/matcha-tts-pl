#!/usr/bin/env python3
"""
v4 text set for male_voxcpm_2: the eight Claude-written conversational files (moss/texts_v4/<theme>.tsv, spec SPEC.md)
+ the reused lines (reused.tsv: YODAS, deduplicated assistant short / sentence, oasst2, a few formal corpus lines).
Diversity gate: drops a line whose character 3–5-gram TF-IDF cosine to an earlier kept line is >= 0.8, and lines that
break the format (digits, missing final punctuation). Writes:
  texts_new.tsv / credits_new.jsonl   new lines only (appended to the generator's texts.tsv / credits.jsonl)
  diversity.md                        the E78 text-diversity table for old vs new
  .venv-mac/bin/python moss/texts_v4/build_v4.py
"""
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

D = Path(__file__).resolve().parent
THEMES = ["home", "feel", "kids", "work", "public", "learn", "plan", "robot"]
tok = lambda t: re.findall(r"\w+", t.lower())
reused = list(csv.DictReader((D / "reused.tsv").open(encoding="utf-8"), delimiter="\t"))
new, bad = [], Counter()
for th in THEMES:
    for line in (D / f"{th}.tsv").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        f = line.split("\t")
        if len(f) != 5:
            bad["columns"] += 1; continue
        i, kind, text, eng, g = [x.strip() for x in f]
        if re.search(r"[0-9%()\"]", text):
            bad["digits/symbols"] += 1; continue
        if not re.search(r"[.?!…]$", text):
            bad["no final punctuation"] += 1; continue
        new.append({"id": i, "cat": f"conv-{kind}", "theme": th, "text": text, "english": eng, "g": g})
allr = reused + new
X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2).fit_transform([r["text"] for r in allr])
S = (X @ X.T).tocsr()
drop = set()
for i in range(len(allr)):
    if i in drop:
        continue
    row = S.getrow(i)
    drop |= {j for j, v in zip(row.indices, row.data) if j > i and v >= 0.8}
keep_new = [r for k, r in enumerate(allr) if k >= len(reused) and k not in drop]
print(f"new lines {len(new)} (format rejects {dict(bad)}), near-duplicates dropped {sum(1 for k in drop if k >= len(reused))} -> {len(keep_new)}")
print("by kind:", dict(Counter(r["cat"] for r in keep_new)), "| by theme:", dict(Counter(r["theme"] for r in keep_new)))
with (D / "texts_new.tsv").open("w", encoding="utf-8") as f:
    for r in keep_new:
        f.write(f"{r['id']}\t{r['cat']}\t{r['text']}\t{r['english']}\n")
with (D / "credits_new.jsonl").open("w", encoding="utf-8") as f:
    for r in keep_new:
        f.write(json.dumps({"id": r["id"], "cat": r["cat"], "source": "written for this dataset with Claude (tts-pl, moss/texts_v4)",
                            "license": "CC BY-SA 4.0 (original text)", "modified": False, "g": r["g"]}, ensure_ascii=False) + "\n")


def stats(texts, budget=6000, seed=0):
    rng = np.random.default_rng(seed); t = list(texts); rng.shuffle(t)
    s, w = [], 0
    for x in t:
        if w >= budget: break
        s.append(x); w += len(tok(x))
    words = [x for y in s for x in tok(y)]
    d2 = len(set(zip(words, words[1:]))) / max(1, len(words) - 1)
    d3 = len(set(zip(words, words[1:], words[2:]))) / max(1, len(words) - 2)
    sents = [y for x in texts for y in re.split(r"(?<=[.!?…])\s+", x) if len(tok(y)) >= 2]
    op = Counter(" ".join(tok(y)[:2]) for y in sents)
    sub = t[:2000]
    Xs = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2).fit_transform(sub)
    Ss = (Xs @ Xs.T).toarray(); np.fill_diagonal(Ss, 0)
    q = sum("?" in x for x in texts) / len(texts); e = sum("!" in x for x in texts) / len(texts)
    return d2, d3, sum(c for _, c in op.most_common(10)) / len(sents), float((Ss.max(1) >= 0.8).mean()), q, e


L = ["| set | texts | distinct 2/3-gram | top-10 openings | near-dup ≥0.8 | questions | exclamations |", "|---|---|---|---|---|---|---|"]
for name, texts in [("v4 new (Claude conversational)", [r["text"] for r in keep_new]), ("v4 reused", [r["text"] for r in reused])]:
    d2, d3, top, nd, q, e = stats(texts)
    L.append(f"| {name} | {len(texts)} | {d2:.2f} / {d3:.2f} | {100 * top:.1f}% | {100 * nd:.1f}% | {100 * q:.0f}% | {100 * e:.0f}% |")
(D / "diversity.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
