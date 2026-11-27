#!/usr/bin/env python3
"""
Ingest WolneLektury-TTS-Polish (HF: datadriven-company/WolneLektury-TTS-Polish, CC BY-SA 3.0 PL) do formatu tts-pl
+ automatyczna atrybucja (API wolnelektury.pl: autor, tytuł, lektor, reżyser).

Mówca = LEKTOR (pole `artist` z API), nie audiobook – ten sam aktor czyta wiele książek.
Selekcja: dnsmos >= --min-dnsmos, czas 2–15 s, preferencja dialogów (?, !, cudzysłowy, myślnik dialogowy),
cap godzin na lektora, cel łączny --target-hours. Shardy próbkowane równomiernie (różni narratorzy).

Wyjście (--out): wavs/ (22050 Hz mono), piper_metadata.csv, matcha_train.txt, matcha_val.txt, speakers.json,
sources.json (atrybucja per audiobook: slug, autor, tytuł, url, lektor, reżyser, licencja, sekundy użyte).

Użycie (venv Matcha):
  python scripts/ingest_wolnelektury.py --out data/wl --target-hours 60 --max-hours-per-speaker 2.5
"""
import argparse
import io
import json
import random
import re
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_dataset import SR, normalize_text, process_audio  # noqa: E402

REPO = "datadriven-company/WolneLektury-TTS-Polish"
LICENSE = "CC BY-SA 3.0 PL"
_DIALOG = re.compile(r"[?!„”\"«»]|^\s*[—–-]\s|\s[—–]\s")


def wl_meta(slug: str, cache: dict, cache_path: Path) -> dict:
    if slug in cache:
        return cache[slug]
    url = f"https://wolnelektury.pl/api/books/{slug}/?format=json"
    meta = {"slug": slug, "url": f"https://wolnelektury.pl/katalog/lektura/{slug}/", "license": LICENSE}
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=20) as r:
                d = json.load(r)
            mp3 = [m for m in d.get("media", []) if m.get("type") == "mp3"]
            meta.update(
                title=d.get("title", ""),
                authors=", ".join(a.get("name", "") for a in d.get("authors", [])),
                artist=(mp3[0].get("artist") if mp3 else "") or "",
                director=(mp3[0].get("director") if mp3 else "") or "",
                url=d.get("url", meta["url"]),
            )
            break
        except Exception as e:  # noqa: BLE001
            meta.setdefault("error", str(e))
            time.sleep(2)
    cache[slug] = meta
    cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--target-hours", type=float, default=60.0)
    ap.add_argument("--max-hours-per-speaker", type=float, default=2.5)
    ap.add_argument("--min-dnsmos", type=float, default=3.5)
    ap.add_argument("--min-dur", type=float, default=2.0)
    ap.add_argument("--max-dur", type=float, default=15.0)
    ap.add_argument("--keep-nondialog", type=float, default=0.35, help="prawdopodobieństwo zachowania zdania bez cech dialogu")
    ap.add_argument("--max-shards", type=int, default=120)
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    out = a.out
    (out / "wavs").mkdir(parents=True, exist_ok=True)
    cache_path = out / "wl_api_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    files = [f for f in HfApi().list_repo_files(REPO, repo_type="dataset") if f.endswith(".parquet")]
    by_suffix = defaultdict(list)
    for f in files:
        by_suffix[f.rsplit("-of-", 1)[-1]].append(f)
    suffix, shards = max(by_suffix.items(), key=lambda kv: len(kv[1]))
    shards = sorted(shards)
    print(f"{len(files)} parquetów, komplet '{suffix}': {len(shards)} shardów")
    step = max(1, len(shards) // a.max_shards)
    shards = shards[::step][: a.max_shards]
    rng.shuffle(shards)

    rows = []
    spk_sec = defaultdict(float)
    src_sec = defaultdict(float)
    total = 0.0
    stats = defaultdict(int)
    for si, shard in enumerate(shards):
        if total >= a.target_hours * 3600:
            break
        path = hf_hub_download(REPO, shard, repo_type="dataset")
        tbl = pq.read_table(path, columns=["__key__", "mp3", "text", "speaker_id", "dnsmos"])
        for key, mp3, text, slug, dnsmos in zip(*(tbl.column(c).to_pylist() for c in ["__key__", "mp3", "text", "speaker_id", "dnsmos"])):
            stats["seen"] += 1
            if dnsmos is None or dnsmos < a.min_dnsmos:
                stats["dnsmos"] += 1
                continue
            text = normalize_text(text or "")
            if len(text) < 3:
                continue
            if not _DIALOG.search(text) and rng.random() > a.keep_nondialog:
                stats["nondialog_skip"] += 1
                continue
            meta = wl_meta(slug, cache, cache_path)
            spk = meta.get("artist") or slug
            if spk_sec[spk] >= a.max_hours_per_speaker * 3600:
                stats["spk_cap"] += 1
                continue
            b = mp3.get("bytes") if isinstance(mp3, dict) else None
            if not b:
                stats["nobytes"] += 1
                continue
            y, sr = sf.read(io.BytesIO(b), dtype="float32")
            dur = len(y) / sr
            if not (a.min_dur <= dur <= a.max_dur):
                stats["dur"] += 1
                continue
            y = process_audio(np.asarray(y, dtype=np.float32), sr)
            dur = len(y) / SR
            fname = f"wl_{slug}_{key}.wav"
            sf.write(out / "wavs" / fname, y, SR, subtype="PCM_16")
            rows.append((fname, spk, text))
            spk_sec[spk] += dur
            src_sec[slug] += dur
            total += dur
            if total >= a.target_hours * 3600:
                break
        print(f"[{si+1}/{len(shards)}] {shard.split('/')[-1]}: razem {total/3600:.2f} h, {len(spk_sec)} lektorów, {len(src_sec)} audiobooków", flush=True)

    speakers = {s: i for i, s in enumerate(sorted(spk_sec))}
    (out / "speakers.json").write_text(json.dumps(speakers, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out / "piper_metadata.csv").open("w", encoding="utf-8") as f:
        for fname, spk, text in sorted(rows, key=lambda r: (r[1], r[0])):
            f.write(f"{fname}|{spk}|{text}\n")
    rng.shuffle(rows)
    n_val = max(1, int(len(rows) * a.val_frac))
    for name, subset in (("matcha_val.txt", rows[:n_val]), ("matcha_train.txt", rows[n_val:])):
        with (out / name).open("w", encoding="utf-8") as f:
            for fname, spk, text in subset:
                f.write(f"{(out / 'wavs' / fname).resolve()}|{speakers[spk]}|{text}\n")

    sources = {
        "dataset": "WolneLektury-TTS-Polish (repack: datadriven-company, HF) <- Wolne Lektury (wolnelektury.pl)",
        "license": LICENSE,
        "license_url": "https://creativecommons.org/licenses/by-sa/3.0/pl/",
        "modifications": "segmentacja (repack), resampling 24 kHz -> 22.05 kHz, trim ciszy, normalizacja poziomu, użyte jako dane treningowe",
        "total_hours": round(total / 3600, 2),
        "items": [
            {**{k: cache.get(slug, {}).get(k, "") for k in ("slug", "title", "authors", "artist", "director", "url", "license")},
             "seconds_used": round(sec, 1)}
            for slug, sec in sorted(src_sec.items(), key=lambda kv: -kv[1])
        ],
    }
    (out / "sources.json").write_text(json.dumps(sources, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n{len(rows)} utt, {total/3600:.2f} h, {len(speakers)} lektorów, {len(src_sec)} audiobooków -> {out}")
    print("odrzucone:", dict(stats))
    for s, sec in sorted(spk_sec.items(), key=lambda x: -x[1])[:15]:
        print(f"  {s:30s} {sec/60:6.1f} min")


if __name__ == "__main__":
    main()
