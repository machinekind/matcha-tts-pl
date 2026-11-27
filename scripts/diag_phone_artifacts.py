#!/usr/bin/env python3
"""
Które głoski niosą artefakty? Synteza Matchą (alignment z modelu: ramka mel -> fonem), wokoder HiFi-GAN, a potem na każdą ramkę:
  - roughness: średnie |Δ log-mel| między sąsiednimi ramkami w górnych pasmach (40–79 ≈ 2–8 kHz) w PRZEWIDYWANYM melu (migotanie = artefakt)
  - flatness: płaskość widmowa 2–8 kHz w fali po wokoderze (wysoka w głoskach dźwięcznych = szum na harmonicznych)
  - voiced: udział ramek dźwięcznych (pyin) – frykatywy są szumowe z natury, więc patrzymy na dźwięczne
Wynik: tabela per fonem (tylko ≥ N ramek), posortowana po roughness, osobno dla każdego głosu; najgorsze słowa (średnia roughness).
  python scripts/diag_phone_artifacts.py --ckpt runs_wcss/matcha_v2_target_q/checkpoints/final.ckpt --voices "6" "3" "0.5*6+0.5*3" \
      --sentences samples/sentences_diag.txt samples/sentences_c3.txt --out samples/diag_noise/phones
"""
import argparse
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(os.environ.get("MATCHA_ROOT", REPO / "Matcha-TTS")).resolve()))
from matcha.cli import load_vocoder  # noqa: E402
from matcha.models.matcha_tts import MatchaTTS  # noqa: E402
from matcha.text import text_to_sequence  # noqa: E402
from matcha.text.symbols import symbols  # noqa: E402
from matcha.utils.utils import intersperse  # noqa: E402

SR = 22050


def parse_voice(spec):
    terms = re.findall(r"([0-9.]+)\s*\*\s*(\d+)", spec)
    return [(int(i), float(w)) for w, i in terms] if terms else [(int(spec), 1.0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--voices", nargs="+", default=["6", "3", "0.5*6+0.5*3"])
    ap.add_argument("--sentences", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--min-frames", type=int, default=25)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    _load = torch.load
    torch.load = lambda *x, **k: _load(*x, **{**k, "weights_only": False})
    model = MatchaTTS.load_from_checkpoint(a.ckpt, map_location="cpu").eval()
    torch.load = _load
    voc, _ = load_vocoder("hifigan_univ_v1", str(REPO / "checkpoints/g_02500000"), "cpu")
    sents = [l.strip() for f in a.sentences for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    tmp_id = model.n_spks - 1
    report = []
    for vspec in a.voices:
        voice = parse_voice(vspec)
        with torch.inference_mode():
            emb = model.spk_emb.weight.detach()
            w = torch.tensor([w for _, w in voice]); w = w / w.sum()
            vec = (w[:, None] * emb[torch.tensor([i for i, _ in voice])]).sum(0)
            saved = model.spk_emb.weight[tmp_id].clone(); model.spk_emb.weight[tmp_id] = vec
        per_phone = defaultdict(lambda: {"n": 0, "rough": 0.0, "flat": 0.0, "voiced": 0.0})
        words = []
        for si, text in enumerate(sents):
            torch.manual_seed(1234)
            seq, _ = text_to_sequence(text, ["polish_cleaners"])
            ids = intersperse(seq, 0)
            x = torch.tensor(ids, dtype=torch.long)[None]
            with torch.inference_mode():
                out = model.synthesise(x, torch.tensor([x.shape[1]]), n_timesteps=a.steps, temperature=a.temperature,
                                       spks=torch.tensor([tmp_id]), length_scale=0.9)
                mel = out["mel"][0]                      # (80, T) log-mel
                attn = out["attn"][0]                    # (T_x, T_y) lub (1, T_x, T_y)
                if attn.dim() == 3:
                    attn = attn[0]
                wav = voc(out["mel"]).clamp(-1, 1).squeeze().numpy().astype(np.float32)
            T = mel.shape[1]
            phone_of_frame = attn[:, :T].argmax(0).numpy()  # indeks w ids
            # roughness w przewidywanym melu (górne pasma), na ramkę
            d = np.abs(np.diff(mel[40:, :].numpy(), axis=1)).mean(0); rough = np.concatenate([[d[0]], d])
            # płaskość 2–8 kHz i dźwięczność z fali (ta sama siatka ramek: hop 256)
            S = np.abs(librosa.stft(wav, n_fft=1024, hop_length=256, center=True))
            f = librosa.fft_frequencies(sr=SR, n_fft=1024)
            flat = librosa.feature.spectral_flatness(S=S[(f >= 2000) & (f <= 8000)])[0]
            f0, vflag, _ = librosa.pyin(wav, fmin=60, fmax=400, sr=SR, frame_length=1024, hop_length=256, center=True)
            n = min(T, len(flat), len(vflag))
            # słowa: mapowanie fonem -> słowo przez pozycję spacji w sekwencji ipa (przybliżone: liczymy spacje przed indeksem)
            sym = [symbols[i] for i in ids]
            word_idx = np.cumsum([1 if s == " " else 0 for s in sym])
            wtxt = text.split()
            wrough = defaultdict(list)
            for t in range(n):
                pi = int(phone_of_frame[t]); s = sym[pi]
                if s == "_" or pi >= len(sym):
                    continue
                if s == " ":
                    continue
                e = per_phone[s]; e["n"] += 1; e["rough"] += float(rough[t]); e["flat"] += float(flat[t]); e["voiced"] += float(bool(vflag[t]))
                wi = int(word_idx[pi]);
                if wi < len(wtxt):
                    wrough[(si, wi)].append(float(rough[t]))
            for (si_, wi), vals in wrough.items():
                if len(vals) >= 6:
                    words.append((np.mean(vals), wtxt[wi], si_))
            sf.write(a.out / f"{vspec.replace('*', 'x').replace('+', '_')}_s{si + 1:02d}.wav", wav, SR)
        with torch.inference_mode():
            model.spk_emb.weight[tmp_id] = saved
        rows = [(k, v["n"], v["rough"] / v["n"], v["flat"] / v["n"], v["voiced"] / v["n"]) for k, v in per_phone.items() if v["n"] >= a.min_frames]
        rows.sort(key=lambda r: -r[2])
        report.append(f"\n## głos {vspec}  (kroki {a.steps}, T {a.temperature}, {len(sents)} zdań)\n")
        report.append("| fonem | ramki | roughness ↑ | flatness 2–8k | dźwięczne % |\n|---|---|---|---|---|")
        for k, n, r, fl, vo in rows:
            report.append(f"| `{k}` | {n} | {r:.3f} | {fl:.2f} | {100 * vo:.0f} |")
        words.sort(key=lambda t: -t[0])
        report.append("\nnajbardziej „migoczące” słowa: " + ", ".join(f"{w} ({r:.2f}, zd. {si + 1})" for r, w, si in words[:12]))
    (a.out / "report.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
