#!/usr/bin/env python3
"""Pobiera z API Wolnych Lektur rodzaj/gatunek/epokę każdej książki (do wykluczenia wierszy i dramatów).

  python scripts/wl_book_meta.py dgx-mirror/data/wl/wl_api_cache.json --out data_v2/wl_books.json
Wyjście: {slug: {title, artist, director, kinds:[...], genres:[...], epochs:[...], is_prose: bool}}
"""
import argparse
import json
import time
import urllib.request
from pathlib import Path

PROSE_KINDS = {"Epika"}          # Liryka = wiersze, Dramat = sztuki → wykluczamy
BAD_GENRES = {"Wiersz", "Poemat", "Poemat dygresyjny", "Epos", "Sonet", "Ballada", "Hymn", "Pieśń", "Fraszka", "Tren", "Bajka", "Satyra"}


def fetch(slug):
    url = f"https://wolnelektury.pl/api/books/{slug}/"
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "tts-pl/0.1"}), timeout=30) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    src = json.loads(a.cache.read_text())
    out = json.loads(a.out.read_text()) if a.out.exists() else {}
    for i, (slug, meta) in enumerate(src.items()):
        if slug in out and "kinds" in out[slug]:
            continue
        try:
            d = fetch(slug)
        except Exception as e:  # noqa: BLE001
            print("ERR", slug, e)
            out[slug] = {**meta, "kinds": [], "genres": [], "epochs": [], "is_prose": None}
            continue
        kinds = [k["name"] for k in d.get("kinds", [])]
        genres = [g["name"] for g in d.get("genres", [])]
        epochs = [e["name"] for e in d.get("epochs", [])]
        is_prose = bool(kinds) and all(k in PROSE_KINDS for k in kinds) and not (set(genres) & BAD_GENRES)
        out[slug] = {"title": meta.get("title"), "artist": meta.get("artist"), "director": meta.get("director"),
                     "license": meta.get("license"), "kinds": kinds, "genres": genres, "epochs": epochs, "is_prose": is_prose}
        if i % 20 == 0:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1))
            print(f"{i}/{len(src)}", flush=True)
        time.sleep(0.3)
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    n_prose = sum(1 for v in out.values() if v.get("is_prose"))
    print(f"{len(out)} książek, proza: {n_prose}, nie-proza: {sum(1 for v in out.values() if v.get('is_prose') is False)}, brak danych: {sum(1 for v in out.values() if v.get('is_prose') is None)}")


if __name__ == "__main__":
    main()
