#!/usr/bin/env python3
"""
Can Matcha's text front end carry English words inside Polish text? For each code-switched pilot sentence: the current
Polish-only phonemization vs a mixed one (the marked English words phonemized by espeak-ng en-us, the rest pl), then
which of the English phones are (a) in Matcha's symbol table at all, (b) already seen in the Polish training data.

  .venv-mac/bin/python voxcpm/pilot_phonemes.py
"""
import csv
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if Path("/opt/homebrew/share/espeak-ng-data").exists():
    os.environ.setdefault("ESPEAK_DATA_PATH", "/opt/homebrew/share/espeak-ng-data")
sys.path.insert(0, str(REPO / "Matcha-TTS"))
from matcha.text.cleaners import polish_cleaners  # noqa: E402
from matcha.text.symbols import symbols  # noqa: E402
from phonemizer.backend import EspeakBackend  # noqa: E402

EN = EspeakBackend(language="en-us", preserve_punctuation=True, with_stress=True, words_mismatch="ignore")
KNOWN = set(symbols)

# phones the model has actually been trained on: a sample of the training texts
lines = (REPO / "data_v2/mix_v3/matcha_train.txt").read_text(encoding="utf-8").splitlines()
random.seed(0)
seen = Counter()
for l in random.sample(lines, 1500):
    seen.update(polish_cleaners(l.split("|")[-1]))

rows = [r for r in csv.DictReader((REPO / "voxcpm/pilot_texts.tsv").open(encoding="utf-8"), delimiter="\t") if r["kind"] == "en"]
new_phones = Counter()
out = ["| sentence | English | pl-only espeak | en-us espeak | phones unseen in training |", "|---|---|---|---|---|"]
for r in rows:
    terms = [t.strip() for t in r["english"].split(",")]
    for t in terms:
        m = re.search(re.escape(t), r["text"], re.I)
        pl = polish_cleaners(m.group(0)) if m else "?"
        en = EN.phonemize([t], strip=True, njobs=1)[0]
        unseen = sorted({c for c in en if c not in seen and c != " "})
        new_phones.update(c for c in en if c not in seen and c != " ")
        missing = sorted({c for c in en if c not in KNOWN})
        out.append(f"| {r['id']} | {t} | {pl} | {en} | {' '.join(unseen) or '—'}{' (not in symbol table: ' + ' '.join(missing) + ')' if missing else ''} |")
print("\n".join(out))
print("\nphones seen in the Polish training sample:", "".join(sorted(c for c in seen if c not in " ,.;:!?")))
print("English phones never seen in training (count in these words):", dict(new_phones.most_common()))
(REPO / "samples/voxcpm_pilot").mkdir(parents=True, exist_ok=True)
(REPO / "samples/voxcpm_pilot/phonemes.md").write_text("\n".join(out) + "\n\nunseen: " + str(dict(new_phones.most_common())) + "\n", encoding="utf-8")
