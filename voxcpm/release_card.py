#!/usr/bin/env python3
"""
Dataset card (README.md) and attribution (ATTRIBUTION.md) for an exported distillation set, from its credits.jsonl,
metadata.csv and report. Licence: CC BY-SA 4.0 (the set contains CC BY-SA text: Wikibooks, Wikivoyage, KPWr; CC BY,
CC BY 3.0 (YODAS) and Apache-2.0 (oasst2) material can be included in a CC BY-SA work with attribution).

  python3 voxcpm/release_card.py --dir data_v3/matcha_fav2 --voice male_voxcpm_1 --name "Polish humanoid speech (synthetic, voice male_voxcpm_1)"
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def attribution(cred):
    """ATTRIBUTION.md text from credit records (one per text id)"""
    by = defaultdict(list)
    for c in cred:
        by[c["source"]].append(c)
    att = ["# Attribution", "", f"Per-clip records: `credits.jsonl` ({len(cred)} entries). Texts marked *adapted* were changed "
           "(numbers and abbreviations written out, a cut sentence completed, first-person forms changed to match a speaker gender, length trimmed).", ""]
    for src in sorted(by, key=lambda s: -len(by[s])):
        cs = by[src]
        att += [f"## {src}", "", f"{len(cs)} texts · licence: {', '.join(sorted({c['license'] for c in cs}))}", ""]
        if src.startswith("written for this dataset"):
            att += ["Original text written for this dataset (no third-party source).", ""]
            continue
        if src.startswith("YODAS"):
            vids = Counter(c.get("url", "") for c in cs if c.get("url"))
            att += ["Transcripts of YouTube videos published by their authors under CC BY 3.0, via the YODAS corpus "
                    "(espnet/yodas, CC BY 3.0). Videos:", ""] + [f"- {u} ({k} sentence{'s' if k > 1 else ''})" for u, k in sorted(vids.items())] + [""]
            continue
        for c in sorted(cs, key=lambda c: (c.get("title", ""), c["id"])):
            title = (c.get("title") or "").strip().strip('"„”“«»').strip()
            bits = [title and f"„{title}”", c.get("author") and f"author: {c['author']}", c.get("speaker") and f"speaker: {c['speaker']}",
                    c.get("publisher") and f"publisher: {c['publisher']}", c.get("date"), c.get("house"), c.get("url"),
                    c.get("revision") and f"revision {c['revision']}", c.get("doc") and f"doc {c['doc']}", f"licence {c['license']}" if len(set(x['license'] for x in cs)) > 1 else "",
                    "adapted" if c.get("modified") else ""]
            att.append(f"- `{c['id']}` " + " · ".join(b for b in bits if b))
        att.append("")
    att += ["## Corpus citations", "",
            "- NKJP: Przepiórkowski A., Bańko M., Górski R. L., Lewandowska-Tomaszczyk B. (eds.), Narodowy Korpus Języka Polskiego, PWN 2012; 1-million-word subcorpus 1.2, CC BY.",
            "- ParlaMint-PL 5.0: Erjavec T. et al., Multilingual comparable corpora of parliamentary debates ParlaMint 5.0, CLARIN.SI, http://hdl.handle.net/11356/2004, CC BY 4.0.",
            "- KPWr 1.3: Broda B. et al., Polish Corpus of Wrocław University of Technology, CLARIN-PL, http://hdl.handle.net/11321/722.",
            "- OpenAssistant oasst2: Köpf A. et al., OpenAssistant Conversations, https://huggingface.co/datasets/OpenAssistant/oasst2, Apache-2.0.",
            "- Wikinews, Wikibooks, Wikivoyage (pl): Wikimedia Foundation projects; page histories list the authors.",
            "- YODAS: Li X. et al., YODAS: YouTube-Oriented Dataset for Audio and Speech, https://huggingface.co/datasets/espnet/yodas.",
            "- VoxCPM2: OpenBMB, https://github.com/OpenBMB/VoxCPM, Apache-2.0 (speech generation)."]
    return "\n".join(att) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=REPO / "data_v3/matcha_fav2")
    ap.add_argument("--voice", default="male_voxcpm_1")
    ap.add_argument("--name", default="Polish humanoid speech — synthetic voice male_voxcpm_1")
    a = ap.parse_args()
    d = a.dir
    cred = [json.loads(l) for l in (d / "credits.jsonl").read_text(encoding="utf-8").splitlines()]
    flags = json.loads((REPO / "data_v3/syn_fav2/flags.json").read_text(encoding="utf-8")) if (REPO / "data_v3/syn_fav2/flags.json").exists() else {}
    cred = [c for c in cred if c["id"] not in flags]
    meta = {r["id"]: r for r in csv.DictReader((d / "metadata.csv").open(encoding="utf-8"), delimiter="|")}
    vmeta = json.loads((REPO / f"voxcpm/voices/{a.voice}.json").read_text(encoding="utf-8"))
    hours = defaultdict(float); n = Counter()
    for c in cred:
        key = c["source"].split(" (")[0]
        hours[key] += float(meta[c["id"]]["dur"]); n[key] += 1
    total = sum(hours.values()) / 3600
    durs = sorted(float(r["dur"]) for r in meta.values())
    long_h = sum(x for x in durs if x >= 10) / 3600
    lic = Counter(c["license"] for c in cred)
    modified = sum(1 for c in cred if c.get("modified"))

    card = f"""# {a.name}

Synthetic Polish speech of ONE designed voice, made to train a small on-device TTS for a humanoid robot
(Matcha-TTS). Every clip was generated by **VoxCPM2** (OpenBMB, Apache-2.0) from text, with a voice designed from a text
description — it is not a recording or a clone of a real person (closest real reader in our reference set: Resemblyzer
similarity 0.83, well below a clone's ~0.93).

- **{len(meta)} clips, {total:.2f} h**, 22 050 Hz mono 16-bit; median {durs[len(durs) // 2]:.1f} s, longest {durs[-1]:.1f} s;
  {long_h:.1f} h in clips of 10 s or more (multi-sentence passages: prosody across sentences)
- Voice: description "{vmeta.get('description', '')}", frozen as a VoxCPM2 prompt cache (anchor clip + transcript),
  anchor + continuation conditioning, 10 diffusion steps, cfg 2.0
- Quality gate per clip: Whisper large-v3-turbo transcript vs text (letter CER ≤ 8 %, numbers suppressed to words),
  UTMOS ≥ 3.2, speaker similarity to the anchor ≥ 0.80, tempo and pitch sanity; up to 3 takes per sentence
- Text: modern Polish only — written for this dataset (assistant speech in 18 everyday domains), reviewed and minimally
  completed YouTube transcripts, and multi-sentence passages from open corpora (see ATTRIBUTION.md). Numbers are written
  as words; first-person forms are masculine. {modified} source texts were adapted (marked `modified` in credits.jsonl).
- English words inside Polish sentences are marked in braces in the filelists (`{{feedback}}`, `{{Slack}}a`), for a
  mixed Polish/English phonemizer (espeak-ng pl + en-us).

## Contents

| source | clips | hours |
|---|---|---|
""" + "\n".join(f"| {k} | {n[k]} | {hours[k] / 3600:.2f} |" for k in sorted(hours, key=lambda k: -hours[k])) + f"""

Files: `wavs/<id>.wav`; `matcha_train.txt` / `matcha_val.txt` (`path|speaker|text`), `*_style.txt` (+ style token:
F0-range tercile × tempo tercile × rising question, see `style_map.json`); `metadata.csv` (plain and marked text,
duration, style, split); `credits.jsonl` (per-clip source, licence, link, author, modified flag).

Questions: "?" is kept only where the generated speech rises at the end or for wh-questions; other questions end with
"." (the model learns that "?" means a rising ending).

## Licence

**CC BY-SA 4.0.** The set includes CC BY-SA texts (Wikibooks, Wikivoyage, KPWr documents) together with CC BY (NKJP,
ParlaMint, Wikinews, YODAS/YouTube CC BY 3.0) and Apache-2.0 (OpenAssistant oasst2) texts, credited in ATTRIBUTION.md.
Licences of the text sources: {dict(lic.most_common())}.
The audio was generated with VoxCPM2 (Apache-2.0). The voice is synthetic; do not present it as a real person.

## Limitations

Single synthetic voice; generated speech can carry the teacher's artefacts. English words are pronounced as the teacher
read them; a few Polish-pronounced loanwords are not marked as English. Texts written for the dataset were produced with
Claude (Anthropic) and reviewed automatically, not by a professional editor.
"""
    (d / "README.md").write_text(card, encoding="utf-8")

    (d / "ATTRIBUTION.md").write_text(attribution(cred), encoding="utf-8")
    by = {c["source"] for c in cred}

    print(f"README.md and ATTRIBUTION.md in {d}: {len(meta)} clips, {total:.2f} h, {len(by)} sources, {modified} adapted texts")


if __name__ == "__main__":
    main()
