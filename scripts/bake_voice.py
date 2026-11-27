#!/usr/bin/env python3
"""Dopisuje do checkpointu Matcha wiersze pseudo-mówców = blend embeddingów (+ opcjonalnie token stylu),
żeby eksport ONNX/TensorRT obsługiwał mix głosów przez zwykłe wejście `spks`.

  python scripts/bake_voice.py runs_wcss/matcha_v2_target_q/checkpoints/final.ckpt export/matcha_v2/final_voices.ckpt \
      --voice kopa=6 --voice mix3="0.5*6+0.3*3+0.2*1" --voice mix3_calm="0.5*6+0.3*3+0.2*1@0"
Wypisuje mapę nazwa -> id wiersza (zapis też do <out>.voices.json).
"""
import argparse
import json
import re
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--voice", action="append", default=[], help='nazwa=spec; spec: "id" lub "w*id+w*id[@style]"')
    a = ap.parse_args()
    ck = torch.load(a.src, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    emb = sd["spk_emb.weight"]
    style = sd.get("style_emb.weight")
    rows, voices = [], {}
    for v in a.voice:
        name, spec = v.split("=", 1)
        st = None
        if "@" in spec:
            spec, st = spec.split("@")
            st = int(st)
        terms = re.findall(r"([0-9.]*)\s*\*?\s*(\d+)", spec)
        w = torch.tensor([float(x) if x else 1.0 for x, _ in terms])
        w = w / w.sum()
        ids = torch.tensor([int(i) for _, i in terms])
        vec = (w[:, None] * emb[ids]).sum(0)
        if st is not None and style is not None:
            vec = vec + style[st]
        rows.append(vec)
        voices[name] = {"id": emb.shape[0] + len(rows) - 1, "spec": spec, "style": st}
    sd["spk_emb.weight"] = torch.cat([emb, torch.stack(rows)], 0)
    ck["hyper_parameters"]["n_spks"] = sd["spk_emb.weight"].shape[0]
    torch.save(ck, a.out)
    Path(a.out + ".voices.json").write_text(json.dumps(voices, indent=1))
    print(json.dumps(voices))


if __name__ == "__main__":
    main()
