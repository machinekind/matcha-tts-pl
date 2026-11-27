#!/usr/bin/env python3
"""
Mark the English words of a sentence in braces for polish_mixed_cleaners: "Mamy {call} o dziesiątej, wrzuć to na {Slack}a."
An inflected English word keeps its Polish ending outside the braces (lunchu -> {lunch}u). Stems come from the spans
seen uninflected elsewhere in the set, plus the irregular cases below (consonant alternations, Polonised spellings).

  from english_markup import mark;  mark(text, ["Slacka", "call"], bases)
  python3 voxcpm/english_markup.py data_v3/syn_fav2/texts.tsv      # prints every span's markup and phonemes
"""
import re

SUFFIXES = sorted(["ami", "ach", "owi", "em", "om", "ów", "ie", "u", "a", "y", "i", "e", "ę", "ze", "iem", "owy"], key=len, reverse=True)
IRREGULAR = {   # span -> (English stem, Polish ending); None = a Polonised word, read entirely in Polish
    "Boltem": ("Bolt", "em"), "Excelu": ("Excel", "u"), "Figmie": ("Fig", "mie"), "Spoilerów": ("Spoiler", "ów"), "bloga": ("blog", "a"),
    "burgery": ("burger", "y"), "cheeseburgera": ("cheeseburger", "a"), "designu": ("design", "u"), "food trucków": ("food truck", "ów"),
    "mailowy": ("mail", "owy"), "meetingiem": ("meeting", "iem"), "pendrive'a": ("pendrive", "a"), "popcornu": ("popcorn", "u"),
    "snowboardzie": ("snowboar", "dzie"), "sprintu": ("sprint", "u"), "street foodu": ("street food", "u"), "weekendzie": ("weeken", "dzie"),
    "Jirze": ("Jir", "ze"), "Jirze,": ("Jir", "ze"), "smartfonie": None, "tablecie": None,
}


def split_span(span, bases):
    if span in IRREGULAR:
        return IRREGULAR[span]
    low = span.lower()
    for k in SUFFIXES:
        if low.endswith(k) and low[:-len(k)] in bases:
            return span[:-len(k)], span[-len(k):]
    return span, ""


def mark(text, spans, bases):
    """wrap each English span (exact substring, first unmarked occurrence) in braces"""
    out = text
    for s in sorted({x.strip() for x in spans if x.strip()}, key=len, reverse=True):
        sp = split_span(s, bases)
        if sp is None:
            continue
        stem, end = sp
        m = re.search(r"(?<![\w{])" + re.escape(s) + r"(?![\w}])", out)
        if m:
            out = out[:m.start()] + "{" + stem + "}" + end + out[m.end():]
    return out


def bases_of(rows):
    return {s.strip().lower() for r in rows for s in (r.get("english") or "").split(",") if s.strip()}


if __name__ == "__main__":
    import csv, os, sys
    os.environ.setdefault("ESPEAK_DATA_PATH", "/opt/homebrew/share/espeak-ng-data")
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Matcha-TTS"))
    from matcha.text.cleaners import polish_mixed_cleaners
    from matcha.text.symbols import symbols
    rows = [r for r in csv.DictReader(open(sys.argv[1], encoding="utf-8"), delimiter="\t") if r["cat"] != "literary" and r.get("english")]
    B = bases_of(rows); known = set(symbols); bad = set(); n = 0
    for r in rows:
        t = mark(r["text"], r["english"].split(","), B)
        ph = polish_mixed_cleaners(t)
        bad |= {c for c in ph if c not in known}
        n += t.count("{")
        if len(sys.argv) > 2:
            print(t, "\n   ", ph)
    print(f"{len(rows)} sentences, {n} English spans marked; symbols missing from the table: {sorted(bad) or 'none'}")
