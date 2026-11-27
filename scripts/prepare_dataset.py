#!/usr/bin/env python3
"""
Przygotowanie polskiego zbioru TTS do treningu Pipera i Matcha-TTS.

Źródła (dowolne kombinacje):
  --mls           facebook/multilingual_librispeech (config "polish"), CC BY 4.0
                  --mls-split train|dev|test  (dev ≈ 2 h, wielu mówców -> idealny na smoke test)
  --nemo          amu-cai/nEMO, CC BY-NC-SA 4.0 (tylko do eksperymentów!)
  --ljspeech DIR  lokalny katalog: DIR/wavs/*.wav + DIR/metadata.csv (id|text lub id|speaker|text)

Wyjście (--out):
  wavs/<utt>.wav                 22050 Hz, mono, 16-bit, przycięta cisza, znormalizowana głośność
  piper_metadata.csv             utt.wav|speaker|text   (piper1-gpl multi-speaker; posortowane po mówcy,
                                 więc Piper nadaje ID w tej samej kolejności co speakers.json)
  matcha_train.txt / matcha_val.txt  /abs/path.wav|spk_id|text   (Matcha-TTS multi-speaker)
  speakers.json                  {speaker_name: spk_id}

Instalacja:
  pip install "datasets<4" soundfile librosa numpy tqdm
  (datasets>=4 dekoduje audio przez torchcodec+ffmpeg – na aarch64 bez ffmpeg nie działa)

Uwaga: MLS train ma ~100 h, wypowiedzi głównie 10-20 s (stąd --max-dur 20). Do smoke testu użyj --mls-split dev (2 h)
albo --max-total-hours.
"""
import argparse
import csv
import json
import random
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from tqdm import tqdm

SR = 22050


# ---------------------------------------------------------------- tekst
_WS = re.compile(r"\s+")
_ALLOWED = re.compile(r"[^0-9a-ząćęłńóśźżA-ZĄĆĘŁŃÓŚŹŻ .,!?;:\-'\"…()]")


def normalize_text(t: str) -> str:
    t = unicodedata.normalize("NFC", t)
    t = t.replace("—", "-").replace("–", "-").replace("„", '"').replace("”", '"').replace("’", "'")
    t = _ALLOWED.sub(" ", t)
    t = _WS.sub(" ", t).strip()
    # końcówka: usuń wiszące , ; : - (fragmenty napisów YODAS), potem dopisz kropkę jeśli brak znaku końca zdania
    t = re.sub(r"[\s,;:\-]+$", "", t)
    t = re.sub(r"[,;:\-]\s*([.!?…])$", r"\1", t)  # 'zachwytem, .' -> 'zachwytem.'
    if t and t[-1] not in ".!?…":
        t += "."
    return t


# ---------------------------------------------------------------- audio
def process_audio(y: np.ndarray, sr: int, trim_db: float = 40.0) -> np.ndarray:
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    y, _ = librosa.effects.trim(y, top_db=trim_db)
    peak = np.abs(y).max() if len(y) else 0.0
    if peak > 0:
        y = y / peak * 0.95
    # 50 ms ciszy na końcach – VITS/Matcha lubią mieć margines
    pad = np.zeros(int(0.05 * SR), dtype=y.dtype)
    return np.concatenate([pad, y, pad]).astype(np.float32)


# ---------------------------------------------------------------- źródła
def iter_mls(max_hours_per_speaker: float, split: str, max_total_hours: float, max_utts: int):
    import io

    from datasets import Audio, load_dataset

    ds = load_dataset("facebook/multilingual_librispeech", "polish", split=split, streaming=True)
    # decode=False: surowe bajty (opus/flac) – dekodujemy tylko zaakceptowane przykłady. Inaczej datasets dekoduje
    # KAŻDY przykład, a mówcy z 30 h nagrań po wyczerpaniu budżetu kosztują minuty CPU na skipy.
    ds = ds.cast_column("audio", Audio(decode=False))
    budget = defaultdict(float)
    total = 0.0
    n = 0
    for ex in ds:
        spk = f"mls_{ex.get('speaker_id', ex.get('speaker'))}"
        dur = ex.get("audio_duration")
        if dur is None:
            dur = ex["end_time"] - ex["begin_time"] if "end_time" in ex else 0.0
        if budget[spk] + dur > max_hours_per_speaker * 3600:
            continue
        a = ex["audio"]
        if isinstance(a, dict) and a.get("bytes") is not None:
            y, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32")
        elif isinstance(a, dict) and "array" in a:
            y, sr = a["array"], a["sampling_rate"]
        else:
            y, sr = sf.read(a["path"], dtype="float32")
        budget[spk] += dur
        total += dur
        n += 1
        text = ex.get("transcript") or ex.get("text") or ""
        utt = str(ex.get("id") or ex.get("original_path") or f"{spk}_{n}").replace("/", "_")
        yield utt, spk, text, y, sr
        if (max_total_hours and total >= max_total_hours * 3600) or (max_utts and n >= max_utts):
            return


def iter_nemo(style_as_speaker: bool):
    from datasets import load_dataset

    ds = load_dataset("amu-cai/nEMO", split="train")
    for ex in ds:
        spk = f"nemo_{ex['speaker_id']}"
        if style_as_speaker:
            spk += f"_{ex['emotion']}"  # trik: emocja jako osobny "mówca"
        yield ex["file_id"], spk, ex["raw_text"], ex["audio"]["array"], ex["audio"]["sampling_rate"]


def iter_ljspeech(root: Path):
    meta = root / "metadata.csv"
    with meta.open(encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="|", quoting=csv.QUOTE_NONE):
            if len(row) == 2:
                utt, text = row
                spk = root.name
            elif len(row) >= 3:
                utt, spk, text = row[0], row[1], row[2]
            else:
                continue
            wav = root / "wavs" / f"{utt}.wav"
            if not wav.exists():
                continue
            y, sr = sf.read(wav, dtype="float32")
            yield f"{root.name}_{utt}", f"{spk}", text, y, sr


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--mls", action="store_true")
    ap.add_argument("--mls-split", default="train", choices=["train", "dev", "test"])
    ap.add_argument("--nemo", action="store_true")
    ap.add_argument("--nemo-style-as-speaker", action="store_true",
                    help="nEMO: speaker = aktor_emocja zamiast aktor")
    ap.add_argument("--ljspeech", type=Path, action="append", default=[])
    ap.add_argument("--max-hours-per-speaker", type=float, default=5.0)
    ap.add_argument("--max-total-hours", type=float, default=0.0, help="MLS: przerwij po tylu godzinach (0 = bez limitu)")
    ap.add_argument("--max-utts", type=int, default=0, help="MLS: przerwij po tylu wypowiedziach (0 = bez limitu)")
    ap.add_argument("--min-dur", type=float, default=1.0)
    ap.add_argument("--max-dur", type=float, default=20.0, help="MLS ma głównie 10-20 s; przy 12 s odpada ~75%% zbioru")
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    out = args.out
    wav_dir = out / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    sources = []
    if args.mls:
        sources.append(iter_mls(args.max_hours_per_speaker, args.mls_split, args.max_total_hours, args.max_utts))
    if args.nemo:
        sources.append(iter_nemo(args.nemo_style_as_speaker))
    for lj in args.ljspeech:
        sources.append(iter_ljspeech(lj))
    if not sources:
        ap.error("podaj przynajmniej jedno źródło")

    rows = []  # (utt, spk, text)
    total = defaultdict(float)
    for src in sources:
        for utt, spk, text, y, sr in tqdm(src, desc="processing"):
            text = normalize_text(text)
            if len(text) < 3:
                continue
            y = process_audio(np.asarray(y, dtype=np.float32), sr)
            dur = len(y) / SR
            if not (args.min_dur <= dur <= args.max_dur):
                continue
            fname = f"{utt}.wav"
            sf.write(wav_dir / fname, y, SR, subtype="PCM_16")
            rows.append((fname, spk, text))
            total[spk] += dur

    if not rows:
        raise SystemExit("0 wypowiedzi – sprawdź źródło / nazwy pól datasetu")

    speakers = {s: i for i, s in enumerate(sorted(total))}
    (out / "speakers.json").write_text(json.dumps(speakers, indent=2, ensure_ascii=False), encoding="utf-8")

    # Piper: utt.wav|speaker_name|text – posortowane po mówcy, żeby Piper (ID wg pierwszego wystąpienia)
    # nadał te same ID co speakers.json (posortowane nazwy)
    with (out / "piper_metadata.csv").open("w", encoding="utf-8") as f:
        for fname, spk, text in sorted(rows, key=lambda r: (r[1], r[0])):
            f.write(f"{fname}|{spk}|{text}\n")

    # Matcha: /abs/path.wav|spk_id|text
    random.Random(args.seed).shuffle(rows)
    n_val = max(1, int(len(rows) * args.val_frac))
    for name, subset in (("matcha_val.txt", rows[:n_val]), ("matcha_train.txt", rows[n_val:])):
        with (out / name).open("w", encoding="utf-8") as f:
            for fname, spk, text in subset:
                f.write(f"{(wav_dir / fname).resolve()}|{speakers[spk]}|{text}\n")

    hours = sum(total.values()) / 3600
    print(f"\n{len(rows)} utt, {hours:.2f} h, {len(speakers)} speakers -> {out}")
    for s, d in sorted(total.items(), key=lambda x: -x[1])[:15]:
        print(f"  {s:30s} {d/60:6.1f} min")
    print(f"\nn_spks dla Matcha/Pipera: {len(speakers)}")


if __name__ == "__main__":
    main()
