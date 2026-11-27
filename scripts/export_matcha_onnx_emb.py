#!/usr/bin/env python3
"""
Export Matcha-TTS (+ vocoder) to ONNX with a **speaker-embedding input** instead of a speaker id, so any voice blend
and style can be formed at run time:  spk_emb = Σ w_i · E_spk[i] / Σ w_i  (+ E_style[k]).

Inputs:  x (int64 [B,T]), x_lengths (int64 [B]), scales (float32 [2] = temperature, length_scale), spk_emb (float32 [B,64])
Outputs: wav (float32 [B,N]), wav_lengths (int64 [B])
Also writes <out>.voices.json with the speaker and style embedding tables (needed to build spk_emb).

  python scripts/export_matcha_onnx_emb.py runs_vast/matcha_v3_target/checkpoints/final.ckpt export/matcha_v3/matcha_pl_t4.onnx \
      --n-timesteps 4 --vocoder runs_vocft/hifigan_ft/g_02530000 --speaker-map data_v2/mix_v3_target/speaker_map.json \
      --style-map data_v2/mix_v3_target/style_map.json
"""
import argparse
import inspect
import json
from pathlib import Path

import torch

_orig_export = torch.onnx.export
if "dynamo" in inspect.signature(_orig_export).parameters:  # legacy exporter handles the ODE loop + dynamic axes
    def _export(*a, **kw):
        kw.setdefault("dynamo", False)
        return _orig_export(*a, **kw)
    torch.onnx.export = _export
_orig_load = torch.load
torch.load = lambda *a, **kw: _orig_load(*a, **{**kw, "weights_only": False})

from matcha.cli import load_matcha, load_vocoder  # noqa: E402


class MatchaEmb(torch.nn.Module):
    def __init__(self, matcha, vocoder, n_timesteps):
        super().__init__()
        self.matcha, self.vocoder, self.n = matcha, vocoder, n_timesteps

    def forward(self, x, x_lengths, scales, spk_emb):
        out = self.matcha.synthesise(x, x_lengths, self.n, scales[0], spk_emb, scales[1])   # n_spks=1 -> spk_emb used as is
        wav = self.vocoder(out["mel"]).clamp(-1, 1).squeeze(1)
        return wav, out["mel_lengths"] * 256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"); ap.add_argument("out")
    ap.add_argument("--n-timesteps", type=int, default=4)
    ap.add_argument("--vocoder", required=True)
    ap.add_argument("--speaker-map", type=Path, required=True)
    ap.add_argument("--style-map", type=Path, required=True)
    ap.add_argument("--opset", type=int, default=15)
    a = ap.parse_args()
    matcha = load_matcha("matcha", Path(a.ckpt), "cpu")
    vocoder, _ = load_vocoder("hifigan_univ_v1", a.vocoder, "cpu")
    spk = matcha.spk_emb.weight.detach().clone()
    sty = matcha.style_emb.weight.detach().clone() if getattr(matcha, "n_styles", 0) else None
    matcha.n_spks = 1          # skip the id lookup in synthesise(); encoder/decoder keep their own n_spks and still take the embedding
    model = MatchaEmb(matcha, vocoder, a.n_timesteps).eval()
    x = torch.randint(1, 20, (1, 50), dtype=torch.long)
    inputs = (x, torch.LongTensor([50]), torch.tensor([0.667, 1.0]), spk[1:2].clone())
    with torch.no_grad():
        torch.onnx.export(model, inputs, a.out, input_names=["x", "x_lengths", "scales", "spk_emb"], output_names=["wav", "wav_lengths"],
                          dynamic_axes={"x": {0: "batch_size", 1: "time"}, "x_lengths": {0: "batch_size"}, "spk_emb": {0: "batch_size"},
                                        "wav": {0: "batch_size", 1: "time"}, "wav_lengths": {0: "batch_size"}},
                          opset_version=a.opset, do_constant_folding=True)
    smap = json.loads(a.speaker_map.read_text(encoding="utf-8"))
    stymap = json.loads(a.style_map.read_text(encoding="utf-8"))
    tables = {
        "speakers": {str(i): {"name": smap.get(str(i), {}).get("speaker", f"spk{i}"), "emb": [round(float(v), 6) for v in spk[i]]} for i in range(spk.shape[0])},
        "styles": {k: {"label": v["label"], "emb": [round(float(u), 6) for u in sty[int(k)]]} for k, v in stymap.items() if k.isdigit()} if sty is not None else {},
    }
    Path(a.out + ".voices.json").write_text(json.dumps(tables, ensure_ascii=False))
    print("exported", a.out, "| speakers", spk.shape[0], "| styles", 0 if sty is None else sty.shape[0])


if __name__ == "__main__":
    main()
