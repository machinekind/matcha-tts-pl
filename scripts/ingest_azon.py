#!/usr/bin/env python3
"""
AZON „Korpus nagrań próbek mowy…” (Politechnika Wrocławska, CC BY-SA 4.0, zasobynauki.pl 53293) -> format tts-pl.
Zip: AZON1-nadzorowane/ (czytane, 44.1 kHz) i Wywiady-spontaniczne/ (wywiady i wystąpienia konferencyjne, spontaniczne).
Transkrypcje: cp1250, `spk "Speakers\\spk\\plik.wav" plik.wav tekst` (małe litery, bez interpunkcji, wypełniacze yyy/mmm).
Domyślnie tylko część spontaniczna; --include-read dodaje czytaną. Mówcy z nagrania_zaklocone.txt pomijani.

Użycie: python scripts/ingest_azon.py --zip data/raw/azon/AZON2-zasoby-akustyczne.zip --out data/azon
Potem (interpunkcja): retranscribe_whisper.py --data data/azon --transcribe / --apply data/azonw
"""
import argparse
import io
import json
import random
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_dataset import SR, normalize_text, process_audio  # noqa: E402

_LINE = re.compile(r'^(\S+)\s+"([^"]+)"\s+(\S+\.wav)\s+(.*)$')
PARTS = {"spont": "Wywiady-spontaniczne", "read": "AZON1-nadzorowane"}
SOURCE = {
    "dataset": "Korpus nagrań próbek mowy do celów budowy modeli akustycznych dla ASR w języku polskim, cz. 1 (AZON, Politechnika Wrocławska)",
    "license": "CC BY-SA 4.0",
    "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
    "credit": "Politechnika Wrocławska / Atlas Zasobów Otwartej Nauki (AZON), https://www.zasobynauki.pl/zasoby/korpus-nagran-probek-mowy-do-celow-budowy-modeli-akustycznych-dla-automatycznego-rozpoznawania-mowy,53293/",
    "modifications": "resampling 44.1 kHz -> 22.05 kHz, trim ciszy, normalizacja poziomu, (opcjonalnie) re-transkrypcja Whisper; użyte jako dane treningowe",
}


def read_txt(z: zipfile.ZipFile, name: str) -> list[str]:
    return z.read(name).decode("cp1250", errors="replace").splitlines()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--include-read", action="store_true")
    ap.add_argument("--min-dur", type=float, default=1.5)
    ap.add_argument("--max-dur", type=float, default=20.0)
    ap.add_argument("--val-frac", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()
    (a.out / "wavs").mkdir(parents=True, exist_ok=True)
    rows, spk_sec, stats = [], defaultdict(float), defaultdict(int)
    with zipfile.ZipFile(a.zip) as z:
        names = set(z.namelist())
        for tag, part in (("spont", PARTS["spont"]),) + ((("read", PARTS["read"]),) if a.include_read else ()):
            bad = set()
            if f"{part}/nagrania_zaklocone.txt" in names:
                bad = {l.split()[0] for l in read_txt(z, f"{part}/nagrania_zaklocone.txt") if l.strip()}
            gender = {}
            if f"{part}/plec.txt" in names:
                for l in read_txt(z, f"{part}/plec.txt"):
                    p = l.split(None, 1)
                    if len(p) == 2:
                        gender[p[0]] = "K" if "Kobieta" in p[1] else "M"
            for l in read_txt(z, f"{part}/transkrypcje.txt"):
                m = _LINE.match(l.strip())
                if not m:
                    continue
                spk, _, fname, text = m.groups()
                stats["seen"] += 1
                if spk in bad:
                    stats["zaklocone"] += 1
                    continue
                member = f"{part}/Speakers/{spk}/{fname}"
                if member not in names:
                    stats["missing"] += 1
                    continue
                text = normalize_text(text)
                if len(text) < 3:
                    continue
                y, sr = sf.read(io.BytesIO(z.read(member)), dtype="float32")
                y = process_audio(np.asarray(y, dtype=np.float32), sr)
                dur = len(y) / SR
                if not (a.min_dur <= dur <= a.max_dur):
                    stats["dur"] += 1
                    continue
                spk_name = f"azon_{tag}_{spk}{gender.get(spk, '')}"
                out_name = f"azon_{tag}_{spk}_{Path(fname).stem}.wav"
                sf.write(a.out / "wavs" / out_name, y, SR, subtype="PCM_16")
                rows.append((out_name, spk_name, text))
                spk_sec[spk_name] += dur
    speakers = {s: i for i, s in enumerate(sorted(spk_sec))}
    (a.out / "speakers.json").write_text(json.dumps(speakers, indent=2, ensure_ascii=False), encoding="utf-8")
    with (a.out / "piper_metadata.csv").open("w", encoding="utf-8") as f:
        for fn, spk, text in sorted(rows, key=lambda r: (r[1], r[0])):
            f.write(f"{fn}|{spk}|{text}\n")
    rng = random.Random(a.seed)
    rng.shuffle(rows)
    n_val = max(1, int(len(rows) * a.val_frac))
    for name, subset in (("matcha_val.txt", rows[:n_val]), ("matcha_train.txt", rows[n_val:])):
        with (a.out / name).open("w", encoding="utf-8") as f:
            for fn, spk, text in subset:
                f.write(f"{(a.out / 'wavs' / fn).resolve()}|{speakers[spk]}|{text}\n")
    total = sum(spk_sec.values())
    (a.out / "sources.json").write_text(json.dumps({**SOURCE, "total_hours": round(total / 3600, 2), "items": []}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(rows)} utt, {total/3600:.2f} h, {len(speakers)} mówców -> {a.out}; odrzucone {dict(stats)}")
    for s, sec in sorted(spk_sec.items(), key=lambda x: -x[1])[:10]:
        print(f"  {s:24s} {sec/60:6.1f} min")


if __name__ == "__main__":
    main()
