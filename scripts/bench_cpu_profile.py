#!/usr/bin/env python3
"""
CPU profile of Matcha-TTS-PL vs Piper with ONNX Runtime (CPU EP), per stage and end to end, batch 1, one utterance at a time.
Needs only onnxruntime + numpy and the files from bench_cpu_export.py / bench_cpu_prep.py (copy export/bench_cpu,
bench/cpu_inputs.json and export/piper_v2_target to another machine to compare CPUs).

Per thread count and sentence (short ≈ 2.5 s, medium ≈ 5 s, long ≈ 12 s of speech), median of RUNS after a warm-up:
  mel_tN   Matcha acoustic model with N ODE steps (encoder + durations + decoder), mel output
  voc_*    vocoder alone on the mel of mel_t2: v1 = our HiFi-GAN (13.9 M), v2 / v3 = lighter HiFi-GAN architectures (timing)
  full_tN  the Space's graph (Matcha + HiFi-GAN v1). Without streaming, TTFB = this latency for the first sentence.
  piper    Piper VITS (end to end, its own vocoder)
  *_int8   ONNX Runtime dynamic int8 quantisation of the same graph, if present (bench_cpu_quant)
RTF = compute time / audio duration.

  python bench_cpu_profile.py --threads 1 2 4 --runs 5 --out bench/cpu_mac.json [--root .]
"""
import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


def session(path, threads):
    so = ort.SessionOptions(); so.intra_op_num_threads = threads; so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL; so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def istft(mag, x, y, n_fft=1024, hop=256):
    """numpy inverse STFT for Vocos' (magnitude, cos, sin) output: hann window, center=True, overlap-add"""
    spec = (mag * (x + 1j * y))[0]                        # [513, frames]
    frames = np.fft.irfft(spec, n=n_fft, axis=0)          # [n_fft, frames]
    w = np.hanning(n_fft + 1)[:-1].astype(np.float32)[:, None]
    frames *= w
    n = hop * (frames.shape[1] - 1) + n_fft
    out = np.zeros(n, np.float32); norm = np.zeros(n, np.float32)
    for i in range(frames.shape[1]):
        out[i * hop:i * hop + n_fft] += frames[:, i]; norm[i * hop:i * hop + n_fft] += w[:, 0] ** 2
    out /= np.maximum(norm, 1e-8)
    return out[n_fft // 2:-(n_fft // 2)]


def timeit(fn, runs):
    fn()   # warm-up
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter(); r = fn(); ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts)), r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", default=None, help="subset of graphs, e.g. full_t2 piper")
    a = ap.parse_args()
    R = Path(a.root); B = R / "export/bench_cpu"
    inp = json.loads((R / "bench/cpu_inputs.json").read_text())
    spk = np.random.default_rng(0).standard_normal((1, 64)).astype(np.float32) * 0.5   # timing only: the embedding does not change the cost
    graphs = [g for g in ("mel_t1", "mel_t2", "mel_t4", "full_t1", "full_t2", "full_t4", "voc_v1", "voc_v2", "voc_v3",
                          "mel_t2_int8", "full_t2_int8", "voc_v1_int8", "vocos", "piper") if a.only is None or g in a.only]
    res = {"host": platform.node(), "machine": platform.machine(), "processor": platform.processor(), "ort": ort.__version__, "rows": []}
    try:
        res["cpu"] = Path("/proc/cpuinfo").read_text().split("model name")[1].split("\n")[0].strip(" :") if Path("/proc/cpuinfo").exists() else os.popen("sysctl -n machdep.cpu.brand_string").read().strip()
    except Exception:
        res["cpu"] = ""
    for th in a.threads:
        mel_cache = {}
        for g in graphs:
            path = (R / "export/piper_v2_target/pl_PL-tts-pl.onnx" if g == "piper" else
                    B / "vocos/vocoder-models/vocos-22khz-univ.onnx" if g == "vocos" else B / f"{g}.onnx")
            if not path.exists():
                continue
            s = session(path, th)
            for k, ids in (inp["piper"] if g == "piper" else inp["matcha"]).items():
                x = np.array([ids], np.int64); xl = np.array([len(ids)], np.int64)
                if g == "piper":
                    feeds = {"input": x, "input_lengths": xl, "scales": np.array([0.667, 1.0, 0.8], np.float32), "sid": np.array([0], np.int64)}
                    ms, out = timeit(lambda: s.run(None, feeds), a.runs); dur = out[0].size / 22050
                elif g == "vocos":   # Vocos (sherpa-onnx vocos-22khz-univ, BSC-LT) + numpy inverse STFT, on the mel of mel_t2
                    mel = mel_cache[k]
                    ms, out = timeit(lambda: istft(*s.run(None, {"mels": mel})), a.runs); dur = mel.shape[2] * 256 / 22050
                elif g.startswith("voc_"):
                    mel = mel_cache[k]
                    ms, out = timeit(lambda: s.run(None, {"mel": mel}), a.runs); dur = mel.shape[2] * 256 / 22050
                else:
                    feeds = {"x": x, "x_lengths": xl, "scales": np.array([0.8, 0.8], np.float32), "spk_emb": spk}
                    ms, out = timeit(lambda: s.run(None, feeds), a.runs)
                    if g.startswith("mel_"):
                        dur = int(out[1][0]) * 256 / 22050
                        if g == "mel_t2":
                            mel_cache[k] = out[0][:, :, :int(out[1][0])].astype(np.float32)
                    else:
                        dur = int(out[1][0]) / 22050
                row = {"threads": th, "graph": g, "sentence": k, "ms": round(ms, 1), "audio_s": round(dur, 2), "rtf": round(ms / 1000 / dur, 4)}
                res["rows"].append(row); print(row, flush=True)
            del s
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
