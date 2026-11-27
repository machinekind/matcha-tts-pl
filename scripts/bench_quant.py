#!/usr/bin/env python3
"""
CPU quantisation test (ONNX Runtime) of the TTS graphs, for edge CPUs. Per graph (voc_v1 = our HiFi-GAN v1, vocos =
BSC-LT Vocos, mel_t2 = Matcha 2 ODE steps, piper = Piper VITS end to end) it builds
  fp32    the original graph
  dyn8    dynamic int8, MatMul + Conv weights (ConvInteger / MatMulInteger + on-the-fly activation quantisation)
  dyn8mm  dynamic int8, MatMul only (transformer / linear layers; convolutions stay fp32)
  qdq8    static int8 QDQ (per-channel int8 weights, int8 activations calibrated on 40 sentences)
  fp16    float16 weights and compute (inputs/outputs stay fp32)
then times each (median of --runs after a warm-up, short + medium sentence, --threads) and writes the 12 eval sentences
as wavs (export/bench_quant/wavs/) for UTMOS on the Mac; for the deterministic vocoders also the SNR against fp32.
Needs onnxruntime, onnx, onnxconverter-common, numpy, soundfile and the files of bench_cpu_export.py / bench_quant_prep.py.

  taskset -c 0-4,10-14 python bench_quant.py --threads 1 4 --out bench/quant_a725.json
"""
import argparse
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_dynamic, quantize_static

from bench_cpu_profile import istft, session
from bench_cpu_quant import degemm
from fix_mel_level import fix as fix_level

R = Path(".")
B = R / "export/bench_cpu"; Q = R / "export/bench_quant"; W = Q / "wavs"
SRC = {"voc_v1": B / "voc_v1.onnx", "vocos": B / "vocos/vocoder-models/vocos-22khz-univ.onnx", "mel_t2": B / "mel_t2.onnx",
       "piper": R / "export/piper_v2_target/pl_PL-tts-pl.onnx"}
VARIANTS = ("fp32", "dyn8", "dyn8mm", "qdq8", "fp16")
# *_keep variants: the same, but the most sensitive layers stay fp32 (Vocos: the output layer that predicts magnitude + phase;
# HiFi-GAN: the first and the last convolution)
KEEP = {"vocos": ["/head/out/MatMul"], "voc_v1": ["/conv_pre/Conv", "/conv_post/Conv"]}


class Reader(CalibrationDataReader):
    def __init__(self, feeds):
        self.it = iter(feeds)

    def get_next(self):
        return next(self.it, None)


def build(g, v, calib):
    src, dst = SRC[g], Q / f"{g}_{v}.onnx"
    if v == "fp32" or dst.exists():
        return src if v == "fp32" else dst
    m = onnx.load(src); degemm(m.graph, {t.name: t for t in m.graph.initializer}); tmp = Q / f"{g}_nogemm.onnx"; onnx.save(m, tmp)
    excl = KEEP.get(g, []) if v.endswith("_keep") else []
    v = v.removesuffix("_keep")
    try:
        if v == "dyn8":
            quantize_dynamic(tmp, dst, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Conv"])
        elif v == "dyn8mm":
            quantize_dynamic(tmp, dst, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"], nodes_to_exclude=excl)
        elif v == "qdq8":
            quantize_static(tmp, dst, Reader(calib), quant_format=QuantFormat.QDQ, per_channel=True, activation_type=QuantType.QInt8,
                            weight_type=QuantType.QInt8, op_types_to_quantize=["Conv", "ConvTranspose", "MatMul"], nodes_to_exclude=excl,
                            extra_options={"CalibMovingAverage": True})
        elif v == "fp16":
            from onnxconverter_common import float16
            onnx.save(float16.convert_float_to_float16(onnx.load(tmp), keep_io_types=True, op_block_list=["RandomNormalLike", "RandomNormal"]), dst)
    finally:
        tmp.unlink(missing_ok=True)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--graphs", nargs="+", default=list(SRC))
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--quality-only", action="store_true")
    ap.add_argument("--fix-mel-level", action="store_true", help="feed the vocoders level-fixed Matcha mels (fix_mel_level.py); "
                    "variants go to export/bench_quant_fixed")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    global Q, W
    if a.fix_mel_level:
        Q = R / "export/bench_quant_fixed"; W = Q / "wavs"
    Q.mkdir(parents=True, exist_ok=True); W.mkdir(exist_ok=True)
    inp = json.loads((R / "bench/quant_inputs.json").read_text()); bi = json.loads((R / "bench/cpu_inputs.json").read_text())
    vj = json.loads((R / "bench/male_voxcpm_2_voices.json").read_text())
    spk = (np.array(vj["speakers"]["0"]["emb"]) + np.array(vj["styles"]["8"]["emb"])).astype(np.float32)[None]   # male_voxcpm_2, neutral style
    mfeed = lambda ids: {"x": np.array([ids], np.int64), "x_lengths": np.array([len(ids)], np.int64), "scales": np.array([0.8, 0.8], np.float32), "spk_emb": spk}   # noqa: E731
    pfeed = lambda ids: {"input": np.array([ids], np.int64), "input_lengths": np.array([len(ids)], np.int64), "scales": np.array([0.667, 1.0, 0.8], np.float32), "sid": np.array([0], np.int64)}   # noqa: E731
    # fp32 Matcha mels (fixed once): calibration + eval inputs of the vocoders
    s = session(SRC["mel_t2"], 8)
    mel = lambda ids: (lambda o: o[0][:, :, :int(o[1][0])].astype(np.float32))(s.run(None, mfeed(ids)))   # noqa: E731
    mp = R / "bench/quant_eval_mels.npz"   # Matcha samples noise: fix the vocoders' inputs once, so every run compares the same mels
    if mp.exists():
        z = np.load(mp); mels = {k: [z[f"{k}{i}"] for i in range(len(inp[k]["text"]))] for k in ("calib", "eval")}
    else:
        mels = {k: [mel(ids) for ids in inp[k]["matcha"]] for k in ("calib", "eval")}
        np.savez(mp, **{f"{k}{i}": m for k, v in mels.items() for i, m in enumerate(v)})
    tmel = {k: mel(bi["matcha"][k]) for k in ("short", "medium")}
    if a.fix_mel_level:
        mels = {k: [fix_level(m) for m in v] for k, v in mels.items()}; tmel = {k: fix_level(m) for k, m in tmel.items()}
    del s
    vin = {"voc_v1": "mel", "vocos": "mels"}
    calib = {"voc_v1": [{"mel": m[:, :, :400]} for m in mels["calib"]], "vocos": [{"mels": m[:, :, :400]} for m in mels["calib"]],
             "mel_t2": [mfeed(i) for i in inp["calib"]["matcha"]], "piper": [pfeed(i) for i in inp["calib"]["piper"]]}
    res = json.loads(Path(a.out).read_text()) if Path(a.out).exists() else {"rows": [], "quality": {}}
    res["cpu"] = os.popen("lscpu | grep 'Model name' | head -1").read().strip(); res["affinity"] = sorted(os.sched_getaffinity(0)); res["ort"] = ort.__version__
    ref = {}
    for g in a.graphs:
        for v in a.variants:
            try:
                path = build(g, v, calib[g])
            except Exception as e:  # noqa: BLE001
                print(g, v, "BUILD FAILED", type(e).__name__, str(e)[:200], flush=True); res["quality"][f"{g}_{v}"] = {"error": "build: " + str(e)[:200]}; continue
            def run(sess, k_or_ids, kind):
                if g in vin:
                    o = sess.run(None, {vin[g]: k_or_ids})
                    return istft(*o) if g == "vocos" else o[0].reshape(-1)
                if g == "mel_t2":
                    return sess.run(None, mfeed(k_or_ids))[0]
                return sess.run(None, pfeed(k_or_ids))[0].reshape(-1)
            try:
                for th in ([] if a.quality_only else a.threads):
                    sess = session(path, th)
                    for k in ("short", "medium"):
                        x = tmel[k] if g in vin else bi["piper" if g == "piper" else "matcha"][k]
                        run(sess, x, k); ts = []
                        for _ in range(a.runs):
                            t0 = time.perf_counter(); run(sess, x, k); ts.append((time.perf_counter() - t0) * 1000)
                        dur = (tmel[k].shape[2] * 256 if g != "piper" else run(sess, x, k).size) / 22050
                        row = {"graph": g, "variant": v, "threads": th, "sentence": k, "ms": round(float(np.median(ts)), 1), "audio_s": round(dur, 2),
                               "rtf": round(float(np.median(ts)) / 1000 / dur, 4), "mb": round(os.path.getsize(path) / 1e6, 1)}
                        res["rows"] = [r for r in res["rows"] if not all(r[q] == row[q] for q in ("graph", "variant", "threads", "sentence"))] + [row]
                        print(row, flush=True)
                # quality: 12 eval sentences
                sess = session(path, 4); q = {}
                voc = session(SRC["vocos"], 4)
                snr = []
                for i in range(len(inp["eval"]["text"])):
                    if g in vin:
                        w = run(sess, mels["eval"][i], "")
                        if v == "fp32" or (g, i) not in ref:
                            ref[(g, i)] = w
                        else:
                            r_ = ref[(g, i)][: len(w)]; snr.append(10 * np.log10(np.sum(r_ ** 2) / max(np.sum((r_ - w[: len(r_)]) ** 2), 1e-12)))
                    elif g == "mel_t2":
                        m = run(sess, inp["eval"]["matcha"][i], ""); m = fix_level(m) if a.fix_mel_level else m
                        w = istft(*voc.run(None, {"mels": m.astype(np.float32)}))
                    else:
                        w = run(sess, inp["eval"]["piper"][i], "")
                    sf.write(W / f"{g}_{v}_e{i + 1:02d}.wav", np.clip(w, -1, 1), 22050)
                if snr:
                    q["snr_db"] = round(float(np.mean(snr)), 1)
                res["quality"][f"{g}_{v}"] = q
            except Exception as e:  # noqa: BLE001
                print(g, v, "RUN FAILED", type(e).__name__, str(e)[:300], flush=True); traceback.print_exc()
                res["quality"][f"{g}_{v}"] = {"error": "run: " + str(e)[:300]}
            Path(a.out).write_text(json.dumps(res, indent=1))
    print("ALL DONE quant", flush=True)


if __name__ == "__main__":
    main()
