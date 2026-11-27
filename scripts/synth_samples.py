#!/usr/bin/env python3
"""
Synteza zestawu zdań z checkpointu Matcha (torch, GPU) + HiFi-GAN univ – do paczek odsłuchowych (C1–C4).
Obsługuje głosy interpolowane: --voice "0.5*3+0.3*9+0.2*10" (wagi × id mówców; normalizowane do sumy 1).

Użycie (cwd dowolne, venv Matcha, MATCHA_ROOT wskazuje na Matcha-TTS):
  python scripts/synth_samples.py --ckpt runs/matcha_pl_ms8/checkpoints/last.ckpt --out samples/c1/m0 \
      --sentences samples/sentences_c1.txt --speakers 0 9 10 --voice "0.5*0+0.5*9" --steps 4 --temperature 0.667 --length-scale 0.9
Nazwy plików: <tag>_spk<id|mix>_s<nr>.wav; --tag domyślnie = nazwa katalogu runu. Pisze też manifest.csv (plik|mówca|zdanie).
"""
import argparse
import csv
import os
import re
import sys
from pathlib import Path

import soundfile as sf
import torch

MATCHA_ROOT = Path(os.environ.get("MATCHA_ROOT", Path(__file__).resolve().parent.parent / "Matcha-TTS")).resolve()
sys.path.insert(0, str(MATCHA_ROOT))
os.environ.setdefault("PHONEMIZER_ESPEAK_LIBRARY", next((p for p in ("/lib/aarch64-linux-gnu/libespeak-ng.so.1", "/usr/lib/aarch64-linux-gnu/libespeak-ng.so.1") if Path(p).exists()), ""))

from matcha.cli import load_vocoder  # noqa: E402
from matcha.models.matcha_tts import MatchaTTS  # noqa: E402
from matcha.text import text_to_sequence  # noqa: E402
from matcha.utils.utils import intersperse  # noqa: E402


def load_bigvgan(ckpt_dir: str, code_dir: str | None, device: str):
    """BigVGAN-v2 (MIT) jako zamiennik HiFi-GAN: to samo wejście (mel 80 x T, log-mel jak w hifigan/meldataset), wyjście [1,1,N]."""
    import json

    if code_dir:
        sys.path.insert(0, code_dir)
    import bigvgan as bv  # noqa: E402
    from env import AttrDict  # noqa: E402

    d = Path(ckpt_dir)
    if (d / "config.json").exists():
        h = AttrDict(json.loads((d / "config.json").read_text()))
        voc = bv.BigVGAN(h, use_cuda_kernel=False)
        sd = torch.load(d / "bigvgan_generator.pt", map_location="cpu")
        voc.load_state_dict(sd["generator"])
    else:  # nazwa repo HF, np. nvidia/bigvgan_v2_22khz_80band_fmax8k_256x
        voc = bv.BigVGAN.from_pretrained(str(ckpt_dir), use_cuda_kernel=False)
    voc.remove_weight_norm()
    return voc.eval().to(device)


def parse_voice(spec: str, emb: torch.Tensor) -> torch.Tensor:
    terms = re.findall(r"([0-9.]+)\s*\*\s*(\d+)", spec)
    if not terms:
        raise SystemExit(f"zły --voice: {spec!r}, oczekiwano np. '0.5*0+0.5*9'")
    w = torch.tensor([float(a) for a, _ in terms], dtype=emb.dtype, device=emb.device)
    w = w / w.sum()
    ids = torch.tensor([int(b) for _, b in terms], device=emb.device)
    vec = (w[:, None] * emb[ids]).sum(0)
    return vec * ((w * emb[ids].norm(dim=1)).sum() / vec.norm().clamp_min(1e-6))   # przeskalowanie do typowej normy głosu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sentences", type=Path, required=True, help="plik, jedno zdanie na linię")
    ap.add_argument("--speakers", type=int, nargs="*", default=[0])
    ap.add_argument("--voice", action="append", default=[], help="interpolacja, np. '0.5*0+0.5*9' (można wiele razy)")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.667)
    ap.add_argument("--length-scale", type=float, default=1.0)
    ap.add_argument("--vocoder", default=str(Path(__file__).resolve().parent.parent / "checkpoints/g_02500000"))
    ap.add_argument("--vocoder-type", choices=["hifigan", "bigvgan"], default="hifigan",
                    help="bigvgan: NVIDIA BigVGAN-v2 22khz_80band_fmax8k_256x (MIT; ta sama siatka mel co Matcha); --vocoder = katalog z bigvgan_generator.pt + config.json albo nazwa repo HF")
    ap.add_argument("--bigvgan-code", default=None, help="ścieżka do klonu github.com/NVIDIA/BigVGAN (import bigvgan)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--cleaner", default="polish_cleaners", help="polish_mixed_cleaners for models trained with {English} spans")
    ap.add_argument("--style", type=int, default=None, help="token stylu (modele z n_styles>0); nazwa pliku dostaje _stN")
    a = ap.parse_args()

    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    _load = torch.load
    torch.load = lambda *x, **k: _load(*x, **{**k, "weights_only": False})
    model = MatchaTTS.load_from_checkpoint(a.ckpt, map_location=device).eval()
    if a.vocoder_type == "bigvgan":
        vocoder = load_bigvgan(a.vocoder, a.bigvgan_code, device)
    else:
        vocoder, _ = load_vocoder("hifigan_univ_v1", a.vocoder, device)
    torch.load = _load
    tag = a.tag or Path(a.ckpt).resolve().parents[1].name
    if a.vocoder_type == "bigvgan" and not a.tag:
        tag += "_bigvgan"
    sentences = [l.strip() for l in a.sentences.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    a.out.mkdir(parents=True, exist_ok=True)

    voices = [(f"spk{s}", model.spk_emb.weight[s].detach()) for s in a.speakers] if model.n_spks > 1 else [("spk0", None)]
    for i, spec in enumerate(a.voice):
        voices.append((f"mix{i}", parse_voice(spec, model.spk_emb.weight.detach())))

    manifest = []
    with torch.inference_mode():
        for vname, vec in voices:
            for si, text in enumerate(sentences, 1):
                x = torch.tensor(intersperse(text_to_sequence(text, [a.cleaner])[0], 0), dtype=torch.long, device=device)[None]
                x_len = torch.tensor([x.shape[1]], dtype=torch.long, device=device)
                if vec is None:
                    spk_in = None
                else:
                    # synthesise() robi self.spk_emb(spks) – podajemy embedding przez tymczasowy wiersz tabeli
                    tmp_id = model.n_spks - 1
                    saved = model.spk_emb.weight[tmp_id].clone()
                    model.spk_emb.weight[tmp_id] = vec
                    spk_in = torch.tensor([tmp_id], device=device)
                kw = {"styles": torch.tensor([a.style], device=device)} if a.style is not None and getattr(model, "n_styles", 0) else {}
                out = model.synthesise(x, x_len, n_timesteps=a.steps, temperature=a.temperature, spks=spk_in, length_scale=a.length_scale, **kw)
                if vec is not None:
                    model.spk_emb.weight[tmp_id] = saved
                wav = vocoder(out["mel"]).clamp(-1, 1).squeeze().cpu().numpy()
                fname = f"{tag}_{vname}{('_st' + str(a.style)) if a.style is not None else ''}_s{si:02d}.wav"
                sf.write(a.out / fname, wav, 22050)
                manifest.append((fname, vname + (f"_st{a.style}" if a.style is not None else ""), text))
    with (a.out / "manifest.csv").open("w", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="|")
        w.writerows(manifest)
    print(f"{len(manifest)} plików -> {a.out}")


if __name__ == "__main__":
    main()
