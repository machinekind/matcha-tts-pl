#!/usr/bin/env python3
"""
ONNX graphs for the CPU profile (scripts/bench_cpu_profile.py), one voice (all voices share the architecture):
  export/bench_cpu/mel_t{1,2,4}.onnx   Matcha only: text encoder + duration predictor + flow-matching decoder (n ODE steps) -> mel
  export/bench_cpu/full_t{1,2,4}.onnx  Matcha + the voice's HiFi-GAN in one graph (as in the Space)
  export/bench_cpu/voc_v1.onnx         the voice's HiFi-GAN (v1 architecture, 13.9 M parameters) alone: mel -> wav
  export/bench_cpu/voc_v2.onnx, voc_v3.onnx  the lighter HiFi-GAN V2 / V3 architectures (random weights: timing only)

  .venv-mac/bin/python scripts/bench_cpu_export.py [--voice male_voxcpm_2 --vocoder runs_voices/male_voxcpm_2/hifigan/g_02505000]
"""
import argparse
import inspect
import os
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
_orig_export = torch.onnx.export
if "dynamo" in inspect.signature(_orig_export).parameters:
    def _export(*a, **kw):
        kw.setdefault("dynamo", False)
        return _orig_export(*a, **kw)
    torch.onnx.export = _export
_l = torch.load; torch.load = lambda *a, **k: _l(*a, **{**k, "weights_only": False})
os.environ.setdefault("MATCHA_ROOT", str(REPO / "Matcha-TTS"))
import sys; sys.path.insert(0, str(REPO / "Matcha-TTS"))   # noqa: E402,E702
from matcha.cli import load_matcha, load_vocoder  # noqa: E402
from matcha.hifigan.config import v1  # noqa: E402
from matcha.hifigan.env import AttrDict  # noqa: E402
from matcha.hifigan.models import Generator  # noqa: E402

V2 = {**v1, "upsample_rates": [8, 8, 2, 2], "upsample_kernel_sizes": [16, 16, 4, 4], "upsample_initial_channel": 128,
      "resblock": "1", "resblock_kernel_sizes": [3, 7, 11], "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]]}
V3 = {**v1, "upsample_rates": [8, 8, 4], "upsample_kernel_sizes": [16, 16, 8], "upsample_initial_channel": 256,
      "resblock": "2", "resblock_kernel_sizes": [3, 5, 7], "resblock_dilation_sizes": [[1, 2], [2, 6], [3, 12]]}


class Mel(torch.nn.Module):
    def __init__(self, matcha, n, vocoder=None):
        super().__init__(); self.matcha, self.n, self.vocoder = matcha, n, vocoder

    def forward(self, x, x_lengths, scales, spk_emb):
        out = self.matcha.synthesise(x, x_lengths, self.n, scales[0], spk_emb, scales[1])
        if self.vocoder is None:
            return out["mel"], out["mel_lengths"]
        return self.vocoder(out["mel"]).clamp(-1, 1).squeeze(1), out["mel_lengths"] * 256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", default="male_voxcpm_2")
    ap.add_argument("--vocoder", default="runs_voices/male_voxcpm_2/hifigan/g_02505000")
    a = ap.parse_args()
    out = REPO / "export/bench_cpu"; out.mkdir(parents=True, exist_ok=True)
    matcha = load_matcha("matcha", REPO / f"runs_voices/{a.voice}/matcha/checkpoints/step_step=007499.ckpt", "cpu")
    voc, _ = load_vocoder("hifigan_univ_v1", str(REPO / a.vocoder), "cpu")
    spk = matcha.spk_emb.weight.detach()[20:21].clone(); matcha.n_spks = 1
    x = torch.randint(1, 20, (1, 50), dtype=torch.long); inp = (x, torch.LongTensor([50]), torch.tensor([0.8, 0.8]), spk)
    names = dict(input_names=["x", "x_lengths", "scales", "spk_emb"], opset_version=15, do_constant_folding=True)
    dyn = {"x": {0: "b", 1: "t"}, "x_lengths": {0: "b"}, "spk_emb": {0: "b"}}
    def fresh():   # the rotary position embedding caches its cos/sin tables: a cached table would be traced as a constant
        for m in matcha.modules():   # (fixed input length) into every graph after the first, so clear it before each export
            if hasattr(m, "cos_cached"):
                m.cos_cached = None; m.sin_cached = None
    with torch.no_grad():
        for n in (1, 2, 4):
            fresh()
            torch.onnx.export(Mel(matcha, n).eval(), inp, str(out / f"mel_t{n}.onnx"), output_names=["mel", "mel_lengths"],
                              dynamic_axes={**dyn, "mel": {0: "b", 2: "f"}, "mel_lengths": {0: "b"}}, **names)
            fresh()
            torch.onnx.export(Mel(matcha, n, voc).eval(), inp, str(out / f"full_t{n}.onnx"), output_names=["wav", "wav_lengths"],
                              dynamic_axes={**dyn, "wav": {0: "b", 1: "s"}, "wav_lengths": {0: "b"}}, **names)
            print("exported mel/full", n, "steps")
        mel = torch.randn(1, 80, 200)
        for name, g in (("voc_v1", voc), ("voc_v2", Generator(AttrDict(V2)).eval()), ("voc_v3", Generator(AttrDict(V3)).eval())):
            if name != "voc_v1":
                g.remove_weight_norm()
            torch.onnx.export(g, (mel,), str(out / f"{name}.onnx"), input_names=["mel"], output_names=["wav"],
                              dynamic_axes={"mel": {0: "b", 2: "f"}, "wav": {0: "b", 2: "s"}}, opset_version=15, do_constant_folding=True)
            print("exported", name, sum(p.numel() for p in g.parameters()) / 1e6, "M params")


if __name__ == "__main__":
    main()
