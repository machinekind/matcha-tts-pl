#!/usr/bin/env python3
"""
Copy-synthesis (test wokodera bez modelu akustycznego): prawdziwy klip -> log-mel (siatka Matchy/HiFi-GAN: 1024/80/22050/256/1024/0-8k)
-> HiFi-GAN univ v1 i BigVGAN-v2 -> WAV + UTMOS oryginału i obu rekonstrukcji. Jeśli BigVGAN psuje już tu, problem jest w wokoderze/
środowisku, nie w melach Matchy.
  python scripts/diag_vocoder_copy.py --out samples/diag_noise/copy CLIP.wav [CLIP2.wav ...]
"""
import argparse
import os
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(os.environ.get("MATCHA_ROOT", REPO / "Matcha-TTS")).resolve()))
sys.path.insert(0, str(REPO / "scripts"))
from matcha.utils.audio import mel_spectrogram  # noqa: E402
from matcha.cli import load_vocoder  # noqa: E402
from synth_samples import load_bigvgan  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hifigan", default=str(REPO / "checkpoints/g_02500000"))
    ap.add_argument("--bigvgan", default=str(REPO / "checkpoints/bigvgan_ckpt"))
    ap.add_argument("--bigvgan-code", default=str(REPO / "BigVGAN"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    hifi, _ = load_vocoder("hifigan_univ_v1", a.hifigan, "cpu")  # (vocoder, denoiser)
    big = load_bigvgan(a.bigvgan, a.bigvgan_code, "cpu")
    utmos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).eval()

    def mos(y, sr):
        y16 = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=16000)
        with torch.inference_mode():
            return float(utmos(torch.from_numpy(y16)[None], 16000))

    print("| klip | UTMOS oryg. | HiFi-GAN | BigVGAN | BigVGAN RMS | HiFi RMS |")
    print("|---|---|---|---|---|---|")
    for c in a.clips:
        y, _ = librosa.load(c, sr=22050, mono=True)
        yt = torch.from_numpy(y)[None]
        mel = mel_spectrogram(yt, 1024, 80, 22050, 256, 1024, 0, 8000, center=False)  # log-mel w skali HiFi-GAN
        with torch.inference_mode():
            yh = hifi(mel).squeeze().clamp(-1, 1).numpy()
            yb = big(mel).squeeze().clamp(-1, 1).numpy()
        stem = Path(c).stem[:40]
        sf.write(a.out / f"{stem}_orig.wav", y, 22050)
        sf.write(a.out / f"{stem}_hifigan.wav", yh, 22050)
        sf.write(a.out / f"{stem}_bigvgan.wav", yb, 22050)
        print(f"| {stem} | {mos(y, 22050):.2f} | {mos(yh, 22050):.2f} | {mos(yb, 22050):.2f} | {np.sqrt((yb**2).mean()):.3f} | {np.sqrt((yh**2).mean()):.3f} |")


if __name__ == "__main__":
    main()
