#!/usr/bin/env python3
"""
Sanity fonemizacji dla Matcha: przepuszcza teksty z filelist przez polish_cleaners i sprawdza,
czy każdy znak wyjściowy jest w matcha.text.symbols. Nieznany znak = KeyError w treningu.

Użycie (z aktywnym venv Matcha, po patch_matcha.py):
  python check_phonemes.py DATA/matcha_train.txt DATA/matcha_val.txt [--max 3000]
"""
import argparse
import sys
from collections import Counter

import os
from matcha.text import cleaners as _cl
polish_cleaners = getattr(_cl, os.environ.get("PHON_CLEANER", "polish_cleaners"))   # polish_mixed_cleaners for {English} spans
from matcha.text.symbols import symbols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("filelists", nargs="+")
    ap.add_argument("--max", type=int, default=0, help="sprawdź tylko N pierwszych tekstów (0 = wszystkie)")
    args = ap.parse_args()

    known = set(symbols)
    texts = []
    for fl in args.filelists:
        with open(fl, encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("|")
                if len(parts) >= 2:
                    texts.append(parts[-1])
    if args.max:
        texts = texts[: args.max]

    unknown = Counter()
    examples = {}
    all_syms = Counter()
    for t in texts:
        ph = polish_cleaners(t)
        for ch in ph:
            all_syms[ch] += 1
            if ch not in known:
                unknown[ch] += 1
                examples.setdefault(ch, (t, ph))

    print(f"{len(texts)} tekstów, {len(all_syms)} różnych symboli, len(symbols)={len(symbols)}")
    print("użyte symbole:", "".join(sorted(all_syms)))
    if unknown:
        print("\nNIEZNANE SYMBOLE (brak w matcha/text/symbols.py):")
        for ch, n in unknown.most_common():
            t, ph = examples[ch]
            print(f"  {ch!r} U+{ord(ch):04X} x{n}   np. {t!r} -> {ph!r}")
        sys.exit(1)
    print("OK – wszystkie symbole znane")


if __name__ == "__main__":
    main()
