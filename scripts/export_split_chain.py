#!/usr/bin/env python3
"""
The Lite acoustic model split for streaming (E72), male_voxcpm_2:
  export/split/encdur.onnx   x, x_lengths, scales, spk_emb -> mu (normalised mel prior, frames = sum of durations), mel_lengths
                             (text encoder + duration predictor + length regulation; the decoder replaced by identity)
  export/split/dec_t{2,4}.onnx  mu [1,80,L], mask [1,1,L], z [1,80,L], spk_emb, temperature -> mel [1,80,L] (2 / 4 Euler steps of the
                             flow-matching decoder + de-normalisation; L a multiple of 4, padded frames masked)
  *_int8.onnx                static int8 QDQ as the Lite-INT8 release (calibration: the 40 calib sentences; decoder on chunks of
                             44-100 frames) + optimize_matcha_onnx.py
  .venv-mac/bin/python scripts/export_split_chain.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import bench_cpu_export as E  # noqa: E402  (torch.onnx / torch.load patches, Matcha path)
from bench_cpu_quant import degemm  # noqa: E402
from bench_quant import Reader  # noqa: E402
from matcha.utils.model import denormalize, fix_len_compatibility  # noqa: E402
from optimize_matcha_onnx import optimize  # noqa: E402

OUT = REPO / "export/split"; V = "male_voxcpm_2"; LITE = REPO / "release/Matcha-TTS-PL-Lite"


class EncDur(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, x, x_lengths, scales, spk_emb):
        self.m.decoder.forward = lambda mu, mask, n, temperature=1.0, spks=None, cond=None: mu
        o = self.m.synthesise(x, x_lengths, 1, scales[0], spk_emb, scales[1])
        return o["decoder_outputs"], o["mel_lengths"]


class Dec(torch.nn.Module):
    def __init__(self, m, n=2):
        super().__init__(); self.m, self.n = m, n

    def forward(self, mu, mask, z, spk_emb, temperature):
        ts = torch.linspace(0, 1, self.n + 1)
        y = self.m.decoder.solve_euler(z * temperature, t_span=ts, mu=mu, mask=mask, spks=spk_emb, cond=None)
        return denormalize(y, self.m.mel_mean, self.m.mel_std) * mask


NAMES = {"encdur": "encdur", "dec_t2": "dec_t2", "dec_t4": "dec_t4"}   # export/split names; the Edge release uses encoder / decoder_t2 / decoder_t4


def export(V=V, OUT=OUT, names=NAMES):
    """split graphs of one voice -> OUT/<name>.onnx, OUT/<name>_int8.onnx (+ spk_emb.npy: speaker + neutral style 8)"""
    OUT = Path(OUT); OUT.mkdir(parents=True, exist_ok=True)
    m = E.load_matcha("matcha", LITE / f"model/matcha_pl_lite_{V}.ckpt", "cpu"); m.n_spks = 1
    vj = json.loads((LITE / f"onnx/{V}/voices.json").read_text())
    spk = torch.tensor((np.array(vj["speakers"]["0"]["emb"]) + np.array(vj["styles"]["8"]["emb"])).astype(np.float32))[None]
    np.save(OUT / "spk_emb.npy", spk.numpy())
    for mod in m.modules():
        if hasattr(mod, "cos_cached"):
            mod.cos_cached = None; mod.sin_cached = None
    x = torch.randint(1, 20, (1, 50)); sc = torch.tensor([0.8, 0.8])
    with torch.no_grad():
        torch.onnx.export(EncDur(m).eval(), (x, torch.LongTensor([50]), sc, spk), str(OUT / f"{names['encdur']}.onnx"), input_names=["x", "x_lengths", "scales", "spk_emb"],
                          output_names=["mu", "mel_lengths"], dynamic_axes={"x": {1: "t"}, "mu": {2: "f"}}, opset_version=15, do_constant_folding=True)
    for n in (2, 4):
        m2 = E.load_matcha("matcha", LITE / f"model/matcha_pl_lite_{V}.ckpt", "cpu"); m2.n_spks = 1
        L = 64; mu = torch.randn(1, 80, L); mask = torch.ones(1, 1, L); z = torch.randn(1, 80, L)
        with torch.no_grad():
            torch.onnx.export(Dec(m2, n).eval(), (mu, mask, z, spk, torch.tensor(0.8)), str(OUT / f"{names[f'dec_t{n}']}.onnx"), input_names=["mu", "mask", "z", "spk_emb", "temperature"],
                              output_names=["mel"], dynamic_axes={"mu": {2: "f"}, "mask": {2: "f"}, "z": {2: "f"}, "mel": {2: "f"}}, opset_version=15, do_constant_folding=True)
    # calibration feeds
    import onnxruntime as ort
    from onnxruntime.quantization import QuantFormat, QuantType, quantize_static
    ids = json.loads((REPO / "bench/quant_inputs.json").read_text())["calib"]["matcha"]
    se = ort.InferenceSession(str(OUT / f"{names['encdur']}.onnx"), providers=["CPUExecutionProvider"])
    efeeds = [{"x": np.array([i], np.int64), "x_lengths": np.array([len(i)], np.int64), "scales": np.array([0.8, 0.8], np.float32), "spk_emb": spk.numpy()} for i in ids]
    rng = np.random.default_rng(0); dfeeds = []
    for f in efeeds:
        mu_ = se.run(None, f)[0]; T = mu_.shape[-1]
        for Lc in (44, 60, 76, 100):
            if T < Lc:
                continue
            s = int(rng.integers(0, T - Lc + 1)); d = {"mu": np.ascontiguousarray(mu_[:, :, s:s + Lc]), "mask": np.ones((1, 1, Lc), np.float32),
                                                       "z": rng.standard_normal((1, 80, Lc)).astype(np.float32), "spk_emb": spk.numpy(), "temperature": np.array(0.8, np.float32)}
            dfeeds.append(d)
    for key, feeds in (("encdur", efeeds), ("dec_t2", dfeeds), ("dec_t4", dfeeds)):
        name = names[key]
        mm = onnx.load(OUT / f"{name}.onnx"); degemm(mm.graph, {t.name: t for t in mm.graph.initializer}); tmp = OUT / "_tmp.onnx"; onnx.save(mm, tmp)
        quantize_static(tmp, OUT / f"{name}_int8.onnx", Reader(feeds), quant_format=QuantFormat.QDQ, per_channel=True, activation_type=QuantType.QInt8,
                        weight_type=QuantType.QInt8, op_types_to_quantize=["Conv", "ConvTranspose", "MatMul"], extra_options={"CalibMovingAverage": True})
        tmp.unlink(); optimize(OUT / f"{name}_int8.onnx", OUT / f"{name}_int8.onnx", quantized=True)
    for key in ("encdur", "dec_t2", "dec_t4"):   # fp32 graphs: the Mish rewrite (E68) too
        optimize(OUT / f"{names[key]}.onnx", OUT / f"{names[key]}.onnx", quantized=False)
    print(V, "calibration:", len(efeeds), "sentences,", len(dfeeds), "decoder chunks")
    return spk.numpy()


def main():
    export()


if __name__ == "__main__":
    main()
