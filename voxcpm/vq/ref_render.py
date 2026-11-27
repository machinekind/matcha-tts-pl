#!/usr/bin/env python3
"""Render Matcha-Pretrain readers (ONNX, CPU) from token ids: <out>/ref/<sid>/r<i>.wav.
  python ref_render.py --ids ids.json --onnx matcha_pl_t4.onnx --voices voices.json --out <run> --readers Pro,Mas,... --shard i/n"""
import argparse, json
from pathlib import Path
import numpy as np
TAG = ["Bie", "Fas", "Mas", "Gło", "Sta", "Pro", "Kop", "Krz", "Sew", "Gaw", "Sas", "Pan", "Zar", "Dom", "Maz"]
ap = argparse.ArgumentParser()
for k in ("ids", "onnx", "voices", "out", "readers"): ap.add_argument("--" + k, required=True)
ap.add_argument("--shard", default="0/1"); a = ap.parse_args()
import os
if os.environ.get("REF_GPU"):
    import torch  # noqa: F401  loads the CUDA 13 / cuDNN libraries from the venv's nvidia wheels, which ORT's CUDA provider needs
import onnxruntime as ort
import soundfile as sf
so = ort.SessionOptions(); so.intra_op_num_threads = 2; so.inter_op_num_threads = 1
import os
sess = ort.InferenceSession(a.onnx, so, providers=(["CUDAExecutionProvider"] if os.environ.get("REF_GPU") else []) + ["CPUExecutionProvider"])
vj = json.loads(Path(a.voices).read_text()); neutral = np.array(vj["styles"]["7"]["emb"], np.float32)
ids = json.loads(Path(a.ids).read_text()); si, sn = map(int, a.shard.split("/"))
readers = [TAG.index(t) for t in a.readers.split(",")]
for j, (sid, x) in enumerate(sorted(ids.items())):
    if j % sn != si: continue
    od = Path(a.out) / "ref" / sid; od.mkdir(parents=True, exist_ok=True)
    xx = np.array(x, np.int64)[None]
    for i in readers:
        f = od / f"r{i}.wav"
        if f.exists(): continue
        emb = np.array(vj["speakers"][str(i)]["emb"], np.float32) + neutral
        wav, n = sess.run(None, {"x": xx, "x_lengths": np.array([xx.shape[1]]), "scales": np.array([0.0, 1.0], np.float32), "spk_emb": emb[None]})
        sf.write(f, wav.reshape(-1)[:int(np.array(n).reshape(-1)[0])] if np.ndim(n) else wav.reshape(-1), 22050)
