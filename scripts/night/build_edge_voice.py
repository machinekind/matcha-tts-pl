#!/usr/bin/env python3
"""
Edge build for a voice trained tonight, with the published build code (scripts/build_lite_release.py, build_edge_release.py,
export_split_chain.py in the main checkout) but every output redirected to tts-pl-realref/export_new/<tag>/ (never into
release/). Inputs: the trained Matcha checkpoint (step 7499) and the small HiFi-GAN generator.
  python scripts/night/build_edge_voice.py --voice barista --ckpt <step_7499.ckpt> --voc <g_0257xxxx> \
      --template female_voxcpm_2 --anchor <voice reference wav> [--no-metrics]
Out: export_new/<tag>/edge/<voice>/ (encoder/decoder fp32+int8, vocoder fp32/fp16, pytorch/, voices.json, samples) + root code.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

MAIN = Path(__file__).resolve().parents[2]  # data and models live in the repo root
sys.path.insert(0, str(MAIN / "scripts")); sys.path.insert(0, str(MAIN / "voxcpm"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--voc", required=True)
    ap.add_argument("--template", default="female_voxcpm_2"); ap.add_argument("--anchor", required=True)
    ap.add_argument("--tag", default="night_20261117"); ap.add_argument("--gender", default="female"); ap.add_argument("--no-metrics", action="store_true")
    a = ap.parse_args()
    import torch
    out = Path(__file__).resolve().parents[2] / "export_new" / a.tag
    fake = out / "main"; v = a.voice
    (fake / "model").mkdir(parents=True, exist_ok=True); (fake / "onnx" / v).mkdir(parents=True, exist_ok=True)
    # the "published" checkpoint = tonight's step 7499, stripped of the optimizer state
    c = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    c = {k: c[k] for k in ("state_dict", "hyper_parameters", "pytorch-lightning_version", "epoch", "global_step") if k in c}
    torch.save(c, fake / "model" / f"matcha_pl_v2_{v}.ckpt")
    sd = c["state_dict"]
    vj = json.loads((MAIN / f"release/Matcha-TTS-PL-v2/onnx/{a.template}/voices.json").read_text(encoding="utf-8"))
    vj["default"] = v; vj["presets"] = {v: vj["presets"][a.template]}
    vj["speakers"] = {"0": {"name": v, "emb": sd["spk_emb.weight"][20].float().tolist()}}
    for k in vj["styles"]:
        vj["styles"][k]["emb"] = sd["style_emb.weight"][int(k)].float().tolist()
    (fake / "onnx" / v / "voices.json").write_text(json.dumps(vj, ensure_ascii=False, indent=1), encoding="utf-8")
    import build_lite_release as L
    import build_edge_release as B
    import export_split_chain as X
    L.MAIN = fake; L.LITE, L.INT8 = out / "lite", out / "lite_int8"
    B.EDGE = out / "edge"; B.LITE, B.INT8 = L.LITE, L.INT8; B.VOICES = (v,)
    X.LITE = L.LITE
    L.export_voice(v, Path(a.voc))
    B.EDGE.mkdir(parents=True, exist_ok=True)
    B.export_voice(v); B.voices_json(v)
    # root code (B.code reads the published voices_index for gender / description -> written here instead)
    shutil.copy(MAIN / "scripts/edge/tts.py", B.EDGE / "tts.py")
    fe = B.EDGE / "frontend"; fe.mkdir(exist_ok=True)
    shutil.copy(MAIN / "scripts/edge/text.py", fe / "text.py")
    for f in ("english_detect.py", "english_words.txt", "english_phrase_words.txt"):
        shutil.copy(MAIN / "voxcpm" / f, fe / f)
    idx = B.EDGE / "voices_index.json"
    vs = json.loads(idx.read_text())["voices"] if idx.exists() else []
    vs = [x for x in vs if x["id"] != v] + [{"id": v, "label": v, "gender": a.gender, "path": f"{v}/", "voices_json": f"{v}/voices.json",
                                            "description": f"{v}: VoxCPM2 voice, new recipe (night 2026-11-17)",
                                            "defaults": {"temperature": 0.8, "length_scale": 0.8, "style": 8}, "rev": a.tag}]
    idx.write_text(json.dumps({"default": vs[0]["id"], "voices": vs}, indent=1, ensure_ascii=False))
    # samples: the 12 held-out eval sentences with the default Edge setting (int8, 2 steps, streamed) and fp32 4 steps whole
    sys.path.insert(0, str(B.EDGE))
    import tts as T
    sdir = B.EDGE / v / "samples"; sdir.mkdir(exist_ok=True)
    for prec, steps, stream, tag in (("int8", 2, True, "e"), ("fp32", 4, False, "f")):
        tts = T.EdgeTTS(v, prec, steps, threads=4, root=B.EDGE)
        for k, t in enumerate(B.S, 1):
            T.write_wav(sdir / f"{tag}{k:02d}.wav", tts.synthesize(t, stream=stream, seed=k))
    (sdir / "texts.txt").write_text("\n".join(f"e{k:02d}\t{t}" for k, t in enumerate(B.S, 1)) + "\n", encoding="utf-8")
    print("->", B.EDGE / v)


if __name__ == "__main__":
    main()
