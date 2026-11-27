#!/usr/bin/env python3
"""
Mele „teacher-forced” z Matchy do fine-tune'u HiFi-GAN: dla każdego klipu MAS-alignment na prawdziwym melu → mu_y o długości
GT → dekoder ODE (10 kroków, T=0.5) → predykcja mel o dokładnie tej samej długości co nagranie. Zapis .npy [80, T]
(log-mel w skali HiFi-GAN = ta sama co Matcha) + konwersja FLAC→WAV 22.05 kHz do katalogu wavs (hifi-gan czyta WAV).

  python scripts/gen_mels_tf.py --ckpt runs/matcha_v3_target/checkpoints/final.ckpt --filelist data/mix_v3_target/matcha_train.txt \
      --out vocoder_ft --max-clips 3000 --device cuda
Filelista *_style.txt (4. kolumna = token stylu) → warunkowanie mówca + styl klipu, jak w treningu Matchy.
Wyjście: vocoder_ft/wavs/<id>.wav, vocoder_ft/mels/<id>.npy, vocoder_ft/train.txt, vocoder_ft/val.txt (format hifi-gan: "<id>|")
"""
import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(os.environ.get("MATCHA_ROOT", REPO / "Matcha-TTS")).resolve()))
from matcha.data.text_mel_datamodule import TextMelDataset  # noqa: E402
from matcha.models.matcha_tts import MatchaTTS  # noqa: E402
from matcha.text import text_to_sequence  # noqa: E402
from matcha.utils.model import fix_len_compatibility  # noqa: E402
from matcha.utils.utils import intersperse  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--filelist", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-clips", type=int, default=3000)
    ap.add_argument("--val", type=int, default=50)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cleaner", default="polish_cleaners", help="polish_mixed_cleaners for filelists with {English} spans")
    ap.add_argument("--stats", choices=["data", "buffers"], default="data",
                    help="mel normalisation for the alignment target and the output: 'data' = the hyper-parameters' data_statistics the "
                         "model was trained with (correct); 'buffers' = the checkpoint's mel_mean/mel_std buffers, which in this project "
                         "are inherited VCTK values (fix_mel_level.py) -> misaligned, ~0.9 log units too quiet (all TF mels before 2026-10-14)")
    a = ap.parse_args()
    dev = a.device
    _load = torch.load
    torch.load = lambda *x, **k: _load(*x, **{**k, "weights_only": False})
    model = MatchaTTS.load_from_checkpoint(a.ckpt, map_location=dev).eval()
    torch.load = _load
    ds_ = model.hparams.get("data_statistics") if a.stats == "data" else None
    stats = {"mel_mean": float(ds_["mel_mean"]), "mel_std": float(ds_["mel_std"])} if ds_ else {"mel_mean": float(model.mel_mean), "mel_std": float(model.mel_std)}
    print("mel normalisation:", a.stats, stats, flush=True)
    ds = TextMelDataset(filelist_path=a.filelist, n_spks=model.n_spks, cleaners=[a.cleaner], data_parameters=stats)
    lines = list({l.split("|")[0]: l for l in Path(a.filelist).read_text(encoding="utf-8").splitlines()}.values())
    random.Random(0).shuffle(lines)
    lines = lines[: a.max_clips]
    (a.out / "wavs").mkdir(parents=True, exist_ok=True)
    (a.out / "mels").mkdir(exist_ok=True)
    ids = []
    with torch.inference_mode():
        for i, l in enumerate(lines):
            p, spk, text = l.split("|")[:3]
            style = l.split("|")[3] if len(l.split("|")) > 3 and model.n_styles > 0 else None   # *_style.txt: style token per clip
            cid = Path(p).stem
            try:
                seq, _ = text_to_sequence(text, [a.cleaner])
                x = torch.tensor(intersperse(seq, 0), dtype=torch.long, device=dev)[None]
                mel = ds.get_mel(p)[None].to(dev)
                T = mel.shape[-1]
                mel_p = torch.nn.functional.pad(mel, (0, fix_len_compatibility(T) - T))
                spks = torch.tensor([int(spk)], device=dev)
                styles = torch.tensor([int(style)], device=dev) if style is not None else None
                _, _, _, attn = model(x, torch.tensor([x.shape[1]], device=dev), mel_p, torch.tensor([T], device=dev), spks=spks, out_size=None, styles=styles)
                # mu_y z prawdziwego alignmentu, dekoder ODE do długości GT
                spk_emb = model.spk_emb(spks)
                if styles is not None:
                    spk_emb = spk_emb + model.style_emb(styles)
                mu_x, _, x_mask = model.encoder(x, torch.tensor([x.shape[1]], device=dev), spk_emb)
                mu_y = torch.matmul(attn.squeeze(1).transpose(1, 2), mu_x.transpose(1, 2)).transpose(1, 2)
                y_mask = torch.ones(1, 1, mu_y.shape[-1], device=dev)
                dec = model.decoder(mu_y, y_mask, a.steps, a.temperature, spk_emb)
                mel_hat = dec[:, :, :T] * stats["mel_std"] + stats["mel_mean"]   # denormalizacja -> skala log-mel HiFi-GAN
                np.save(a.out / "mels" / f"{cid}.npy", mel_hat[0].float().cpu().numpy())
                y, sr = sf.read(p, dtype="float32")
                if y.ndim > 1:
                    y = y.mean(1)
                sf.write(a.out / "wavs" / f"{cid}.wav", y, sr, subtype="PCM_16")
                ids.append(cid)
            except Exception as e:  # noqa: BLE001
                print("skip", cid, type(e).__name__, str(e)[:80], flush=True)
            if i % 200 == 0:
                print(f"{i}/{len(lines)}", flush=True)
    (a.out / "train.txt").write_text("\n".join(f"{c}|" for c in ids[a.val:]) + "\n")
    (a.out / "val.txt").write_text("\n".join(f"{c}|" for c in ids[: a.val]) + "\n")
    print(f"{len(ids)} par mel/wav -> {a.out}")


if __name__ == "__main__":
    main()
