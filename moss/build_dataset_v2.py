#!/usr/bin/env python3
"""
v2 dataset release (E79-v4 data, HF machinekind/polish-synthetic-speech-voxcpm2-v2) into
release/next_v2/polish-synthetic-speech-voxcpm2-v2, same layout as polish-synthetic-speech-voxcpm2 (audiofolder, one
subset per voice, 48 kHz FLAC, metadata.jsonl, credits, ATTRIBUTION, licences, voices/), the conversational v4 texts and
VoxCPM2 CFG 2.5 instead of the v3 ones.

Inputs per voice in release/next_v2/_src/<voice>/ (copied from the GPU machine): flac48/<id>_a<take>.flac (the accepted
take the Matcha export used, as 16-bit FLAC), metadata.csv, credits.jsonl, style_map.json (the v4 Matcha export,
voxcpm/export_matcha.py) and checks.jsonl (the gate, moss/datacheck_gpu.py).

  .venv-mac/bin/python moss/build_dataset_v2.py --voices male_voxcpm_2 female_voxcpm_2
"""
import argparse
import csv
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import soundfile as sf

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "voxcpm"))
from release_card import attribution  # noqa: E402

NAME = "polish-synthetic-speech-voxcpm2-v2"
SRC = REPO / "release/next_v2/_src"
DST = REPO / "release/next_v2" / NAME
OLD = REPO / "release/polish-synthetic-speech-voxcpm2"
GENDER = {"male_voxcpm_2": "male", "female_voxcpm_2": "female"}
CAT = {"conv-short": "conversational (short)", "conv-utterance": "conversational (one sentence)", "conv-turn": "conversational (turn, 2–3 sentences)",
       "conv-long": "conversational (long turn, 3–5 sentences)", "assistant-short": "assistant speech (short)",
       "assistant-sentence": "assistant speech (sentence)", "spoken": "spoken (YouTube transcripts)"}
THEME = {"home": "home", "feel": "feelings and small talk", "kids": "kids and family", "learn": "learning and explaining", "plan": "plans and time",
         "public": "public places and travel", "robot": "the robot about itself", "work": "work and office"}


def jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voices", nargs="+", default=list(GENDER))
    a = ap.parse_args()
    if DST.exists():
        shutil.rmtree(DST)
    g = json.loads((REPO / "data_v3/gender/gendered_ids.json").read_text(encoding="utf-8"))   # the reused lines keep their v3 50/50 mix
    gendered, neutral = set(g["gendered_candidates"]), set(g["no_gendered_form"])
    masc = {l.split("\t")[0] for l in (REPO / "moss/texts_v4/gendered_masc.tsv").read_text(encoding="utf-8").splitlines() if l.strip()}
    fem = {l.split("\t")[0] for l in (REPO / "moss/texts_v4/gendered_fem.tsv").read_text(encoding="utf-8").splitlines() if l.strip()}

    def speaker_form(i):
        if i in fem or (i.endswith("f") and i[:-1] in gendered):
            return "feminine"
        return "masculine" if i in masc or (i in gendered and i not in neutral) else "neutral"

    cred_all, per, srs, vstat, ck_all = {}, defaultdict(list), Counter(), {}, {}
    for v in a.voices:
        s = SRC / v
        rows = list(csv.DictReader((s / "metadata.csv").open(encoding="utf-8"), delimiter="|"))
        cred = {c["id"]: c for c in jsonl(s / "credits.jsonl")}
        cks = jsonl(s / "checks.jsonl"); ck_all[v] = cks
        chk = {(c["id"], c["attempt"]): c for c in cks if c["ok"]}
        ut, sim, hours = [], [], 0.0
        for r in rows:
            split = "validation" if r["split"] == "val" else "train"
            d = DST / "data" / v / split; d.mkdir(parents=True, exist_ok=True)
            src = s / "flac48" / f"{r['id']}_a{r['take']}.flac"
            shutil.copy(src, d / f"{r['id']}.flac")
            info = sf.info(src); srs[info.samplerate] += 1; dur = round(info.frames / info.samplerate, 2); hours += dur / 3600
            c = cred[r["id"]]; cred_all.setdefault(r["id"], {k: x for k, x in c.items() if k != "g"})
            q = chk.get((r["id"], int(r["take"])), {})
            ut.append(q.get("utmos", 0)); sim.append(q.get("sim", 0))
            cat = r["cat"] if not r["cat"].startswith("corpus-") else "modern corpora (" + r["cat"][7:] + ")"
            theme = THEME.get(r["id"].split("-")[0], "") if r["cat"].startswith("conv-") else ""
            per[(v, split)].append({"file_name": f"{r['id']}.flac", "text_id": r["id"], "voice": v, "voice_gender": GENDER[v],
                                    "speaker_form": speaker_form(r["id"]), "text": r["text"], "text_marked": r["marked"],
                                    "category": CAT.get(cat, cat), "theme": theme, "duration": dur, "style": int(r["style"]),
                                    "utmos": q.get("utmos"), "speaker_similarity": q.get("sim"), "cer": q.get("cer"),
                                    "source": c.get("source", ""), "license": c.get("license", ""), "url": c.get("url", ""),
                                    "author": c.get("author") or c.get("speaker") or "", "title": c.get("title", ""), "modified": bool(c.get("modified"))})
        vmeta = json.loads((REPO / f"voxcpm/voices/{v}.json").read_text(encoding="utf-8"))
        n_texts = len({c["id"] for c in cks})
        vstat[v] = {"gender": GENDER[v], "description": vmeta.get("description", ""), "clips": len(rows), "texts": n_texts, "hours": hours,
                    "utmos": sum(ut) / len(ut), "sim": sum(sim) / len(sim), "pass": sum(c["ok"] for c in cks) / len(cks)}
    for (v, split), items in per.items():
        with (DST / "data" / v / split / "metadata.jsonl").open("w", encoding="utf-8") as f:
            for x in items:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    cred = [cred_all[i] for i in sorted(cred_all)]
    (DST / "credits.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cred), encoding="utf-8")
    shutil.copy(OLD / "LICENSE", DST / "LICENSE"); shutil.copytree(OLD / "LICENSES", DST / "LICENSES")
    (DST / "voices").mkdir()
    for v in a.voices:
        for ext in ("wav", "json", "pt"):
            shutil.copy(REPO / f"voxcpm/voices/{v}.{ext}", DST / f"voices/{v}.{ext}")
    shutil.copy(SRC / a.voices[0] / "style_map.json", DST / "style_map.json")

    note = (OLD / "ATTRIBUTION.md").read_text(encoding="utf-8")
    note = note[:note.index("\nPer-clip records")]   # the licence-compatibility preamble, then this release's own sources
    note = note.replace("all voices read the same texts, so one credit covers every recording of a text",
                        "the voices read the same texts, so one credit covers every recording of a text (a feminine variant `<id>f` has its own)")
    (DST / "ATTRIBUTION.md").write_text(note.rstrip() + "\n\n" + attribution(cred).replace("# Attribution\n", "", 1), encoding="utf-8")

    n = Counter(); hours = Counter(); by_cat = defaultdict(lambda: [0, 0.0]); by_theme = Counter(); forms = Counter(); lens = Counter()
    for (v, split), items in per.items():
        n[split] += len(items); hours[split] += sum(x["duration"] for x in items) / 3600
        for x in items:
            by_cat[x["category"]][0] += 1; by_cat[x["category"]][1] += x["duration"] / 3600; forms[x["speaker_form"]] += 1
            by_theme[x["theme"]] += 1 if x["theme"] else 0
            d = x["duration"]; lens["< 2 s" if d < 2 else "2–5 s" if d < 5 else "5–10 s" if d < 10 else "≥ 10 s"] += d / 3600
    tot_h = sum(hours.values()); n_all = sum(n.values())
    by_src = defaultdict(lambda: [0, set()])
    for c in cred:
        s = c["source"].split(" (")[0]; by_src[s][0] += 1; by_src[s][1].add(c["license"])
    nq = sum(1 for items in per.values() for x in items if x["text"].rstrip().endswith("?"))
    configs = "\n".join([f"- config_name: all\n  default: true\n  data_files:\n  - split: train\n    path: data/*/train/*\n  - split: validation\n    path: data/*/validation/*"] +
                        [f"- config_name: {v}\n  data_files:\n  - split: train\n    path: data/{v}/train/*\n  - split: validation\n    path: data/{v}/validation/*" for v in a.voices])
    vtab = "\n".join(f"| `{v}` | {s['gender']} | {s['clips']} | {s['hours']:.1f} | {s['utmos']:.2f} | {s['sim']:.3f} | {s['description']} |" for v, s in vstat.items())
    pass_rate = sum(s["pass"] for s in vstat.values()) / len(vstat)
    miss = sum(s["texts"] - s["clips"] for s in vstat.values()) / sum(s["texts"] for s in vstat.values())
    size = "10K<n<100K" if n_all >= 10000 else "1K<n<10K"
    card = f"""---
language: pl
license: cc-by-sa-4.0
pretty_name: Polish synthetic speech v2 (VoxCPM2, conversational, {len(a.voices)} voices)
task_categories: [text-to-speech]
size_categories: [{size}]
tags: [synthetic, tts, speech, polish, voxcpm2, distillation, code-switching, conversational, multi-speaker, parallel, robot]
configs:
{configs}
---

# Polish synthetic speech v2 — conversational, VoxCPM2, {len(a.voices)} voices

**{n_all} clips, {tot_h:.1f} h** of modern spoken Polish as a humanoid robot says it: reactions, questions, confirmations,
short stories and explanations told *to* someone, the same texts read by {len(a.voices)} synthetic voices, generated with
[VoxCPM2](https://github.com/OpenBMB/VoxCPM) (OpenBMB, Apache-2.0) and quality-gated clip by clip. Made to distil a large
TTS into small on-device ones: [Matcha-TTS-PL-v2](https://huggingface.co/machinekind/Matcha-TTS-PL-v2),
[Matcha-TTS-PL-Edge-v2](https://huggingface.co/machinekind/Matcha-TTS-PL-Edge-v2),
[try it in the browser](https://huggingface.co/spaces/machinekind/matcha-tts-pl-v2).

| voice | gender | clips | hours | mean UTMOS | similarity to its anchor | designed from the description |
|---|---|---|---|---|---|---|
{vtab}

**What changed from [polish-synthetic-speech-voxcpm2](https://huggingface.co/datasets/machinekind/polish-synthetic-speech-voxcpm2)**
(same voices, same anchors, same gate):
- **Conversational texts.** About half of the old set's audio was multi-sentence informative passages, and the models
  trained on it sounded read-aloud. v2 is mostly new conversational lines of every length, written for this
  dataset in 8 everyday themes, plus the old set's short assistant lines, single sentences and YouTube transcripts.
  Long turns (10 s and more) are kept, but they are spoken turns, not articles.
- **VoxCPM2 classifier-free guidance 2.5** instead of 2.0, and every clip generated anew (new random draw).

Audio by length: """ + ", ".join(f"{k} {lens[k]:.1f} h" for k in ("< 2 s", "2–5 s", "5–10 s", "≥ 10 s")) + f""".

- **Synthetic voices, not people.** Each voice was designed from a text description, frozen as a VoxCPM2 prompt cache
  (`voices/`) and used for every clip of that voice.
- **Parallel.** The voices read the same texts (`text_id` is shared) with the same train/validation split; the exception is
  the lines with first-person gendered forms (below). A voice lacks a text only when all 3 of its takes failed the quality
  gate ({miss * 100:.0f} % of texts).
- **Grammatical gender.** Polish marks the speaker's gender in first-person forms (*zrobiłem / zrobiłam*). The new lines
  with such forms are read in masculine form by the male voice and as feminine variants (`text_id` ending in `f`) by the
  female voice; the lines reused from the old set keep its 50/50 masculine/feminine mix for both voices. Column
  `speaker_form`: {forms.get('masculine', 0)} masculine, {forms.get('feminine', 0)} feminine, {forms.get('neutral', 0)} neutral clips.
- **Questions of every kind** ({nq} clips end with "?"), **English words inside Polish** (meeting, feedback, YouTube…),
  read the English way; `text_marked` puts them in braces (`Po {{meeting}}u wyślę ci {{feedback}}.`) for a mixed
  Polish/English phonemizer.
- **Clean text.** Numbers, dates and abbreviations written out as words.

## Contents

| category | clips | hours |
|---|---|---|
""" + "\n".join(f"| {k} | {v[0]} | {v[1]:.2f} |" for k, v in sorted(by_cat.items(), key=lambda kv: -kv[1][1])) + """

Conversational lines by theme (column `theme`): """ + ", ".join(f"{k} {c}" for k, c in by_theme.most_common() if k) + f""".

| split | clips | hours |
|---|---|---|
""" + "\n".join(f"| {k} | {n[k]} | {hours[k]:.2f} |" for k in ("train", "validation")) + f"""

Audio: FLAC, {', '.join(f'{sr} Hz' for sr in srs)} mono, 16-bit, the original VoxCPM2 output. Columns: `file_name`, `text_id`,
`voice`, `voice_gender`, `speaker_form`, `text`, `text_marked` (English spans in braces), `category`, `theme`
(conversational lines), `duration`, `style` (pitch-range tercile × tempo tercile within the voice, see `style_map.json`),
`utmos`, `speaker_similarity` (to the voice's anchor), `cer` (Whisper letter error rate), `source`, `license`, `url`,
`author`, `title`, `modified`.

```python
from datasets import load_dataset
ds = load_dataset("machinekind/{NAME}", "{a.voices[0]}", split="train")   # one voice
ds = load_dataset("machinekind/{NAME}", split="train")                    # all voices (filter by "voice")
```

## How it was made

1. **Texts** — new conversational lines written for this dataset with Claude (Anthropic) to a written spec (one turn
   spoken by the robot to a person; length mix short / one sentence / turn / long; reactions, questions, warmth, humour,
   hesitation, correction; numbers, times and English words) and checked for near-duplicates; plus the old set's short
   assistant lines, single sentences, reviewed YouTube transcripts and a few corpus sentences.
2. **Speech** — VoxCPM2 with each frozen voice (anchor + continuation conditioning, 10 diffusion steps, CFG 2.5), one seed
   per sentence and take.
3. **Quality gate, per clip** — Whisper large-v3-turbo transcript vs text (letter CER ≤ 8 %, length ratio 0.8–1.25),
   UTMOS ≥ 3.2, speaker similarity to the anchor ≥ 0.80 (≥ 0.65 below 2.5 s), 7–22 letters/s, median pitch within
   0.6–1.75 × the voice's anchor pitch. Up to 3 takes per sentence and voice; {pass_rate * 100:.0f} % of takes passed. A take
   whose English words came back intact was preferred.
4. **Text = exactly what VoxCPM2 read.** Punctuation is never changed after generation.

Known artefacts: occasional teacher mispronunciations that Whisper accepts, a few Polish-pronounced loanwords marked as
English.

## Licence and attribution

**CC BY-SA 4.0.** Text sources and their licences (per text in `credits.jsonl` and the metadata):

| source | texts | licences |
|---|---|---|
""" + "\n".join(f"| {k} | {v[0]} | {', '.join(sorted(v[1]))} |" for k, v in sorted(by_src.items(), key=lambda kv: -kv[1][0])) + """

`ATTRIBUTION.md` lists every source document, author or speaker and link, and explains the licence compatibility.
OpenAssistant texts and the VoxCPM2 model are Apache-2.0 (`LICENSES/Apache-2.0.txt`). The voices are synthetic: label
speech made with them as synthetic and do not present them as real people.

## Citation

```
@misc{machinekind_polish_synthetic_speech_v2_2026,
  title  = {Polish synthetic speech v2 (VoxCPM2, conversational, synthetic voices)},
  author = {Machinekind},
  year   = {2026},
  url    = {https://huggingface.co/datasets/machinekind/""" + NAME + """}
}
```
Please also cite the corpora listed in `ATTRIBUTION.md` (NKJP, ParlaMint, KPWr, OpenAssistant, YODAS) and VoxCPM2.
"""
    (DST / "README.md").write_text(card, encoding="utf-8")
    print(f"built {DST}: {dict(n)}, {tot_h:.2f} h, sample rates {dict(srs)}; " + "; ".join(f"{v} {s['clips']} clips {s['hours']:.1f} h" for v, s in vstat.items()))


if __name__ == "__main__":
    main()
