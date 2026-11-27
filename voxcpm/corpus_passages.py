#!/usr/bin/env python3
"""
Candidate multi-sentence passages of modern Polish from open corpora, each with a credit record (for the dataset's
attribution file). One passage = 2–5 consecutive sentences of ONE paragraph by ONE author / speaker, 180–420 chars.
At most one passage per document. The candidates then go through the Claude review (numbers as words, abbreviations,
fragments) before they are read by the voice.

  python3 voxcpm/corpus_passages.py --root data_v3/corpora --out data_v3/corpora/candidates.tsv

Sources (all downloaded to --root, see NOTES):
  nkjp       NKJP 1M subcorpus 1.2, CC BY (IPI PAN): press, web, forums, guidebooks, popular science (no literature,
             no official texts, no spoken transcripts – those are unpunctuated)
  parlamint  ParlaMint-PL 5.0, CC BY 4.0 (CLARIN.SI): regular speakers' speech paragraphs, Sejm / Senat 2015–2022
  wikinews / wikibooks / wikivoyage  Wikimedia dumps (Wikinews CC BY 2.5/4.0, the others CC BY-SA 4.0)
  kpwr       KPWr 1.3 (CLARIN-PL): blogs, press, popular science, technical; licence per document
  oasst2     OpenAssistant oasst2, Polish assistant replies, Apache-2.0
"""
import argparse
import bz2
import glob
import gzip
import json
import random
import re
import xml.etree.ElementTree as ET
from pathlib import Path

PRESS_SKIP = 0.0
QUOTA = {"nkjp": 165, "parlamint": 90, "wikinews": 90, "wikibooks": 45, "wikivoyage": 45, "kpwr": 75, "oasst2": 45}   # ~1.5× what we keep
SENT = re.compile(r"(?<=[.?!…])\s+(?=[\"„«(]?[A-ZĄĆĘŁŃÓŚŹŻ])")
ABBR_END = re.compile(r"\b(np|tzw|ok|m\.in|tj|itd|itp|ul|al|prof|dr|mgr|inż|św|godz|r|w|tys|mln|mld|zł|gr|nr|pkt|ust|art|str|s|ds|wg|im|br|ub)\.$", re.I)


def sentences(par):
    out = []
    for s in SENT.split(par.strip()):
        if out and ABBR_END.search(out[-1]):   # the split was after an abbreviation: glue back
            out[-1] += " " + s
        else:
            out.append(s)
    return [s.strip() for s in out if s.strip()]


def window(par, lo=180, hi=420):
    ss = sentences(par)
    if len(ss) < 2:
        return None
    starts = list(range(len(ss))); random.shuffle(starts)
    for a in starts:
        for n in (5, 4, 3, 2):
            w = ss[a:a + n]
            t = " ".join(w)
            if len(w) == n and lo <= len(t) <= hi and t[-1] in ".?!" and t[0].isupper():
                return t
    return None


def plausible(t):
    if re.search(r"https?://|www\.|@|\||\{|\}|\[|\]|=|\*|#|•|→", t):
        return False
    if len(re.findall(r"\d+", t)) > 4 or t.count("(") > 1 or t.count("\"") % 2 or t.count("„") != t.count("”"):
        return False
    letters = sum(c.isalpha() for c in t)
    return letters / max(1, len(t)) > 0.72


# ---------------------------------------------------------------- NKJP
def nkjp(root):
    for d in (x.rstrip("/") + "/" for x in glob.glob(str(root / "nkjp/*/"))):
        h = open(d + "header.xml", encoding="utf-8").read()
        typ = re.search(r'taxonomy-NKJP-type" target="#([^"]+)"', h)
        typ = typ.group(1) if typ else ""
        if typ not in ("typ_publ", "typ_net_nieinterakt", "typ_net_interakt", "typ_inf-por", "typ_nd", "typ_fakt"):
            continue
        if typ == "typ_publ" and random.random() < PRESS_SKIP:   # press: mostly crime / politics after review, keep fewer
            continue
        g = lambda pat: (re.search(pat, h, re.S).group(1).strip() if re.search(pat, h, re.S) else "")
        src = g(r"<sourceDesc>(.*?)</sourceDesc>")
        title = re.sub(r"\s+", " ", re.sub("<[^>]+>", "", (re.search(r"<title[^>]*>(.*?)</title>", src, re.S) or re.search(r"()", "")).group(1)))
        author = re.sub("<[^>]+>", "", (re.search(r"<author>(.*?)</author>", src, re.S) or re.search(r"()", "")).group(1)).strip()
        pub = re.sub("<[^>]+>", "", (re.search(r"<publisher>(.*?)</publisher>", src, re.S) or re.search(r"()", "")).group(1)).strip()
        date = (re.search(r'<date[^>]*when="([^"]+)"', src) or re.search(r"()", "")).group(1)
        if date and date[:4].isdigit() and int(date[:4]) < 1990:
            continue
        txt = open(d + "text.xml", encoding="utf-8").read()
        pars = [re.sub(r"\s+", " ", re.sub("<[^>]+>", "", p)).strip() for p in re.findall(r"<ab [^>]*>(.*?)</ab>", txt, re.S)]
        random.shuffle(pars)
        for p in pars:
            w = window(p)
            if w and plausible(w):
                yield w, {"source": "NKJP 1M subcorpus 1.2 (IPI PAN)", "license": "CC BY", "doc": Path(d).name, "title": title,
                          "author": author, "publisher": pub, "date": date, "type": typ, "url": "http://clip.ipipan.waw.pl/NationalCorpusOfPolish"}
                break


# ---------------------------------------------------------------- ParlaMint-PL
def name_of(who):
    return re.sub(r"(?<=[a-ząćęłńóśźż])(?=[A-ZĄĆĘŁŃÓŚŹŻ])", " ", who.lstrip("#"))


def parlamint(root):
    files = sorted(glob.glob(str(root / "parlamint/ParlaMint-PL.TEI/20*/*.xml")))
    random.shuffle(files)
    for f in files:
        s = open(f, encoding="utf-8").read()
        us = re.findall(r'<u who="([^"]+)" ana="#regular[^"]*" xml:id="([^"]+)">(.*?)</u>', s, re.S)
        random.shuffle(us)
        for who, uid, body in us[:3]:
            segs = [re.sub(r"\s+", " ", re.sub("<[^>]+>", " ", x)).strip() for x in re.findall(r"<seg[^>]*>(.*?)</seg>", body, re.S)]
            random.shuffle(segs)
            for p in segs:
                w = window(p)
                if w and plausible(w):
                    m = re.search(r"ParlaMint-PL_(\d{4}-\d{2}-\d{2})-(sejm|senat)", f)
                    yield w, {"source": "ParlaMint-PL 5.0 (CLARIN.SI, hdl 11356/2004)", "license": "CC BY 4.0", "doc": uid, "speaker": name_of(who),
                              "date": m.group(1) if m else "", "house": m.group(2) if m else "", "url": "http://hdl.handle.net/11356/2004"}
                    break
            else:
                continue
            break


# ---------------------------------------------------------------- Wikimedia dumps
def strip_templates(t):
    for _ in range(8):
        n = re.sub(r"\{\{[^{}]*\}\}", "", t)
        if n == t:
            break
        t = n
    return t


def wiki_clean(t):
    t = re.sub(r"<!--.*?-->", "", t, flags=re.S)
    t = re.sub(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", "", t, flags=re.S)
    t = strip_templates(t)
    t = re.sub(r"\{\|.*?\|\}", "", t, flags=re.S)                                            # tables
    t = re.sub(r"\[\[(?:Plik|File|Image|Grafika|Kategoria|Category):[^\]]*(?:\[\[[^\]]*\]\][^\]]*)*\]\]", "", t, flags=re.I)
    t = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", t)
    t = re.sub(r"\[https?://\S+ ([^\]]+)\]", r"\1", t)
    t = re.sub(r"\[https?://\S+\]", "", t)
    t = re.sub(r"'{2,}", "", t)
    t = re.sub(r"<[^>]+>", "", t)
    t = t.replace("&nbsp;", " ").replace("&amp;", "&").replace("&quot;", "\"").replace("&lt;", "<").replace("&gt;", ">")
    return t


def wikidump(root, name, site, license_):
    with bz2.open(root / f"pl{name}-latest-pages-articles.xml.bz2", "rt", encoding="utf-8") as f:
        buf = []
        pages = []
        for line in f:
            buf.append(line)
            if "</page>" in line:
                p = "".join(buf); buf = []
                if "<ns>0</ns>" not in p or "<redirect" in p:
                    continue
                pages.append(p)
    random.shuffle(pages)
    for p in pages:
        title = re.search(r"<title>(.*?)</title>", p).group(1)
        rev = re.search(r"<revision>\s*<id>(\d+)</id>", p)
        ts = re.search(r"<timestamp>([^<]+)</timestamp>", p)
        m = re.search(r"<text[^>]*>(.*?)</text>", p, re.S)
        if not m:
            continue
        import html
        body = wiki_clean(html.unescape(m.group(1)))
        pars = [re.sub(r"\s+", " ", x).strip() for x in re.split(r"\n\s*\n", body)]
        pars = [x for x in pars if x and not x.startswith(("=", "*", "#", ":", ";", "|", "!")) and len(x) > 150]
        random.shuffle(pars)
        for x in pars:
            w = window(x)
            if w and plausible(w):
                yield w, {"source": f"Wiki{name[4:] if name.startswith('wiki') else name} PL", "license": license_, "title": title,
                          "url": f"https://pl.{site}.org/wiki/{title.replace(' ', '_')}", "revision": rev.group(1) if rev else "",
                          "timestamp": ts.group(1) if ts else "", "author": f"{site.capitalize()} contributors (see page history)"}
                break


# ---------------------------------------------------------------- KPWr
def kpwr(root):
    docs = glob.glob(str(root / "kpwr_x/KPWr 1.3/documents/*.ini"))
    random.shuffle(docs)
    for ini in docs:
        meta = dict(re.findall(r"^(\w+)[ \t]*=[ \t]*(.*)$", open(ini, encoding="utf-8").read(), re.M))   # [ \t]: an empty value must not swallow the next line
        if meta.get("subcorpus") not in ("blogi", "kap", "dap", "popularno-naukowe i podręczniki", "techniczne") or not meta.get("licence", "").strip():
            continue
        x = ini[:-4] + ".xml"
        try:
            tree = ET.parse(x)
        except Exception:  # noqa: BLE001
            continue
        for ch in tree.getroot().iter("chunk"):
            sents = []
            for s in ch.iter("sentence"):
                out = ""
                for el in s:
                    if el.tag == "tok":
                        out += el.findtext("orth") + " "
                    elif el.tag == "ns":
                        out = out.rstrip(" ")
                sents.append(out.strip())
            par = " ".join(sents)
            w = window(par)
            if w and plausible(w):
                yield w, {"source": "KPWr 1.3 (CLARIN-PL, hdl 11321/722)", "license": meta["licence"].strip(), "title": meta.get("title", ""),
                          "author": meta.get("author", ""), "url": meta.get("source", ""), "date": meta.get("date", ""), "doc": meta.get("id", ""),
                          "subcorpus": meta.get("subcorpus", "")}
                break


# ---------------------------------------------------------------- oasst2
def oasst2(root):
    rows = [json.loads(l) for l in gzip.open(root / "oasst2_ready.messages.jsonl.gz", "rt", encoding="utf-8")]
    rows = [r for r in rows if r.get("lang") == "pl" and r.get("role") == "assistant" and not r.get("deleted")]
    random.shuffle(rows)
    for r in rows:
        pars = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n|\n(?=\d+\.|-|\*)", r["text"])]
        for p in pars:
            w = window(p)
            if w and plausible(w):
                yield w, {"source": "OpenAssistant oasst2", "license": "Apache-2.0", "doc": r["message_id"],
                          "author": "OpenAssistant contributors", "url": "https://huggingface.co/datasets/OpenAssistant/oasst2"}
                break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data_v3/corpora"))
    ap.add_argument("--out", type=Path, default=Path("data_v3/corpora/candidates.tsv"))
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--quota", default="", help="override, e.g. nkjp=120,oasst2=400")
    ap.add_argument("--exclude", type=Path, nargs="*", default=[], help="earlier candidates.tsv: skip their texts and documents")
    ap.add_argument("--press-skip", type=float, default=0.0)
    ap.add_argument("--prefix", default="", help="id prefix for a new round, e.g. r2")
    a = ap.parse_args()
    random.seed(a.seed)
    global PRESS_SKIP
    PRESS_SKIP = a.press_skip
    for kv in filter(None, a.quota.split(",")):
        k, v = kv.split("="); QUOTA[k] = int(v)
    used_text, used_doc = set(), set()
    for f in a.exclude:
        for l in f.open(encoding="utf-8"):
            p = l.rstrip("\n").split("\t")
            c = json.loads(p[3]); used_text.add(p[2]); used_doc.add((p[1], c.get("doc") or c.get("title")))
    gens = {"nkjp": lambda: nkjp(a.root), "parlamint": lambda: parlamint(a.root), "kpwr": lambda: kpwr(a.root), "oasst2": lambda: oasst2(a.root),
            "wikinews": lambda: wikidump(a.root, "wikinews", "wikinews", "CC BY 2.5 (CC BY 4.0 for later revisions)"),
            "wikibooks": lambda: wikidump(a.root, "wikibooks", "wikibooks", "CC BY-SA 4.0"),
            "wikivoyage": lambda: wikidump(a.root, "wikivoyage", "wikivoyage", "CC BY-SA 4.0")}
    seen, lines = set(), []
    for src, g in gens.items():
        n = 0
        for text, credit in g():
            if text in seen or text in used_text or (src, credit.get("doc") or credit.get("title")) in used_doc:
                continue
            seen.add(text); n += 1
            lines.append(f"{src}-{a.prefix}{n:04d}\t{src}\t{text}\t{json.dumps(credit, ensure_ascii=False)}")
            if n >= QUOTA[src]:
                break
        print(f"{src:10s} {n} passages", flush=True)
    a.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("->", a.out, len(lines))


if __name__ == "__main__":
    main()
