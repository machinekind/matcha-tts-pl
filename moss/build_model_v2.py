#!/usr/bin/env python3
"""
Matcha-TTS-PL-v2 model repo (E79-v4 models, HF machinekind/Matcha-TTS-PL-v2), one voice per call, into
release/next_v2/Matcha-TTS-PL-v2 (same layout as the Matcha-TTS-PL repo, the v4 models instead of the v3 ones):
  onnx/<voice>/matcha_pl_sdp_t{4,2}.onnx   full chain (Matcha + the voice's v4 HiFi-GAN v1), stochastic durations (default):
                                            inputs x, x_lengths, scales [temperature, length_scale, dur_temperature], spk_emb,
                                            z_dur [1,1,T] standard normal (one per token); outputs wav, wav_lengths
  onnx/<voice>/matcha_pl_t{4,2}.onnx       the same chain with the deterministic duration predictor (Matcha-TTS-PL's interface)
  onnx/<voice>/voices.json                 speaker + style vectors, defaults, graph map, durations block
  model/matcha_pl_v2_<voice>.ckpt (mel statistics = the training data's, as in Edge), model/sdp_v2_<voice>.pt, vocoder/<voice>/generator + config.json
  samples/<voice>/eNN.wav (+ the VoxCPM2 teacher takes of the same 12 sentences from Matcha-TTS-PL), english/, data/
  onnx/voices_index.json lists every voice built so far. README / ATTRIBUTION / LICENSE: moss/write_v2_cards.py.

  MATCHA_ROOT=.../Matcha-TTS PYTHONPATH=.../Matcha-TTS .venv-mac/bin/python moss/build_model_v2.py --voice male_voxcpm_2 \
      --vocoder-ckpt runs_v4/hifigan_v1_v4/g_02512500
"""
import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

REPO = Path(__file__).resolve().parent.parent
os.environ.setdefault("ESPEAK_DATA_PATH", "/opt/homebrew/share/espeak-ng-data"); os.environ.setdefault("PHONEMIZER_ESPEAK_LIBRARY", "/opt/homebrew/lib/libespeak-ng.dylib")
sys.path.insert(0, str(REPO / "moss")); sys.path.insert(0, str(REPO / "voxcpm"))
import build_edge_v4 as B  # noqa: E402  (VOICE_CFG, length_factor, DUR_T / DUR_STEPS, torch.load / onnx patches, Matcha path)
from matcha.cli import load_matcha, load_vocoder  # noqa: E402
from matcha.models.components.duration_predictors import load_sdp, save_sdp  # noqa: E402

OLD = REPO / "release/Matcha-TTS-PL-v2"   # local copy of HF machinekind/Matcha-TTS-PL (template: english/, data/, teacher takes, voice text)
DST = REPO / "release/next_v2/Matcha-TTS-PL-v2"
ORDER = ["male_voxcpm_2", "female_voxcpm_2"]
REV = "v2-20261023"   # browser cache key of the graphs (the Space): bump on every rebuild of published files
DEFAULTS = {"temperature": 0.8, "length_scale": 0.8, "dur_temperature": B.DUR_T, "style": 8}


class FullChain(torch.nn.Module):
    """synthesise() + vocoder; sdp: durations from z_dur by the SDP's Euler steps (as Edge's encoder_sdp), else encoder.proj_w"""
    def __init__(self, matcha, vocoder, n_timesteps, sdp=None, lf=1.0):
        super().__init__(); self.m, self.voc, self.n, self.sdp, self.lf = matcha, vocoder, n_timesteps, sdp, lf

    def forward(self, x, x_lengths, scales, spk_emb, z_dur=None):
        kw = {}
        if self.sdp is not None:
            _, _, x_mask, h_x = self.m.encoder(x, x_lengths, spk_emb, return_hidden=True)
            w = z_dur * scales[2]
            for k in range(B.DUR_STEPS):
                w = w + (1.0 / B.DUR_STEPS) * self.sdp.estimator(w, x_mask, h_x, torch.tensor(k / B.DUR_STEPS))
            w = torch.clamp_min(torch.round(torch.exp(w * x_mask) * x_mask), 1.0) * x_mask * self.lf
            kw["durations"] = w.squeeze(1)      # synthesise() multiplies by length_scale
        out = self.m.synthesise(x, x_lengths, self.n, scales[0], spk_emb, scales[1], duration_mode="deterministic", **kw)
        return self.voc(out["mel"]).clamp(-1, 1).squeeze(1), out["mel_lengths"] * 256


def export(model, path, sdp):
    for mod in model.modules():   # rotary embeddings cache cos/sin of the longest input seen; a cache left by an earlier trace becomes a fixed-length constant
        if hasattr(mod, "cos_cached"):
            mod.cos_cached = mod.sin_cached = None
    x = torch.randint(1, 20, (1, 50), dtype=torch.long)
    spk = torch.randn(1, model.m.spk_emb.weight.shape[1]) * 0.1
    args = (x, torch.LongTensor([50]), torch.tensor([0.667, 1.0, B.DUR_T] if sdp else [0.667, 1.0]), spk) + ((torch.randn(1, 1, 50),) if sdp else ())
    names = ["x", "x_lengths", "scales", "spk_emb"] + (["z_dur"] if sdp else [])
    dyn = {"x": {0: "batch_size", 1: "time"}, "x_lengths": {0: "batch_size"}, "spk_emb": {0: "batch_size"},
           "wav": {0: "batch_size", 1: "time"}, "wav_lengths": {0: "batch_size"}} | ({"z_dur": {0: "batch_size", 2: "time"}} if sdp else {})
    with torch.no_grad():
        torch.onnx.export(model, args, str(path), input_names=names, output_names=["wav", "wav_lengths"], dynamic_axes=dyn,
                          opset_version=15, do_constant_folding=True, dynamo=False)


def ids(text):
    from english_detect import mark_english
    from matcha.text import text_to_sequence
    from matcha.utils.utils import intersperse
    return np.array(intersperse(text_to_sequence(re.sub(r"\s+\?", "?", mark_english(text)), ["polish_mixed_cleaners"])[0], 0), np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", default="male_voxcpm_2", choices=ORDER)
    ap.add_argument("--vocoder-ckpt", type=Path, required=True, help="the voice's v4 HiFi-GAN v1 generator (g_xxxxxxxx)")
    ap.add_argument("--no-export", action="store_true", help="reuse the ONNX graphs already in the output (voices.json, samples, index only)")
    a = ap.parse_args()
    V, cfg = a.voice, B.VOICE_CFG[a.voice]
    lf = B.length_factor(cfg["sdp"])
    od = DST / f"onnx/{V}"; od.mkdir(parents=True, exist_ok=True)
    for d in ("model", f"vocoder/{V}", f"samples/{V}"):
        (DST / d).mkdir(parents=True, exist_ok=True)

    # PyTorch files: stripped checkpoint, SDP with its tempo factor, vocoder
    ck = torch.load(cfg["ckpt"], map_location="cpu", weights_only=False)
    for k in ("optimizer_states", "lr_schedulers", "loops", "callbacks"):
        ck.pop(k, None)
    # mel level: the training data's statistics in the buffers (E58; the warm start left Matcha's VCTK ones, ~15 dB too quiet),
    # the level the v4 vocoders were fine-tuned on (teacher-forced mels with --stats data) and the Edge checkpoints use
    ck["state_dict"]["mel_mean"] = torch.tensor(B.D_MEAN); ck["state_dict"]["mel_std"] = torch.tensor(B.D_STD)
    torch.save(ck, DST / f"model/matcha_pl_v2_{V}.ckpt")
    sdp = load_sdp(cfg["sdp"] / "sdp_best.pt"); sdp.length_factor = lf; sdp.config["length_factor"] = lf
    save_sdp(sdp, DST / f"model/sdp_v2_{V}.pt", trained_on="the encoder features of this voice's Matcha checkpoint", dur_temperature=B.DUR_T, steps=B.DUR_STEPS)
    shutil.copy(a.vocoder_ckpt, DST / f"vocoder/{V}/generator"); shutil.copy(a.vocoder_ckpt.parent / "config.json", DST / f"vocoder/{V}/config.json")

    matcha = load_matcha("matcha", DST / f"model/matcha_pl_v2_{V}.ckpt", "cpu")
    vocoder, _ = load_vocoder("hifigan_univ_v1", str(a.vocoder_ckpt), "cpu")
    spk = matcha.spk_emb.weight[20].detach().float().numpy(); sty = matcha.style_emb.weight.detach().float().numpy()
    matcha.n_spks = 1          # spk_emb is passed as is (speaker row 20 + a style row, from voices.json)
    graphs = {"sdp": {n: f"matcha_pl_sdp_t{n}.onnx" for n in (4, 2)}, "deterministic": {n: f"matcha_pl_t{n}.onnx" for n in (4, 2)}}
    if not a.no_export:
        for mode, files in graphs.items():
            for n, f in files.items():
                export(FullChain(matcha, vocoder, n, sdp if mode == "sdp" else None, lf).eval(), od / f, mode == "sdp")
                print("exported", f, f"{(od / f).stat().st_size / 1e6:.0f} MB", flush=True)

    old = json.loads((OLD / f"onnx/{V}/voices.json").read_text(encoding="utf-8"))
    vj = {"default": V, "targets": [], "presets": {V: {"label": f"{V} (synthetic voice)", "weights": {"0": 1.0}}},
          "speakers": {"0": {"name": V, "emb": [round(float(v), 7) for v in spk]}},
          "styles": {k: {"label": s["label"], "emb": [round(float(v), 7) for v in sty[int(k)]]} for k, s in old["styles"].items()},
          "formula": old["formula"], "defaults": DEFAULTS,
          "graphs": {"stochastic": {f"t{n}": f for n, f in graphs["sdp"].items()}, "deterministic": {f"t{n}": f for n, f in graphs["deterministic"].items()},
                     "inputs": {"stochastic": "x [1,T] int64, x_lengths [1], scales [temperature, length_scale, dur_temperature], spk_emb [1,64], "
                                              "z_dur [1,1,T] standard normal -> wav [1,N] 22.05 kHz, wav_lengths",
                                "deterministic": "x, x_lengths, scales [temperature, length_scale], spk_emb -> wav, wav_lengths"}},
          "durations": {"default": "stochastic", "sdp": {"dur_temperature": B.DUR_T, "steps": B.DUR_STEPS, "length_factor": lf,
                        "note": "flow-matching duration predictor (10 Euler steps baked into the graph); length calibrated so the mean tempo matches the deterministic path"}},
          "model": "v2: conversational dataset (VoxCPM2 CFG 2.5), 20k steps, the voice's own HiFi-GAN v1"}
    (od / "voices.json").write_text(json.dumps(vj, ensure_ascii=False), encoding="utf-8")

    # check: the exported graph's length equals the PyTorch wrapper's for the same z_dur (decoder noise differs, length must not)
    import onnxruntime as ort
    S = [l.strip() for l in open(REPO / "samples/sentences_fav2_eval.txt", encoding="utf-8") if l.strip()]
    e = (spk + sty[8]).astype(np.float32)[None]
    sess = ort.InferenceSession(str(od / graphs["sdp"][4]))
    ref = FullChain(matcha, vocoder, 4, sdp, lf).eval()
    t = ids(S[6]); z = np.random.default_rng(0).standard_normal((1, 1, t.size)).astype(np.float32)
    sc = np.array([DEFAULTS["temperature"], DEFAULTS["length_scale"], B.DUR_T], np.float32)
    _, n_onnx = sess.run(None, {"x": t[None], "x_lengths": np.array([t.size]), "scales": sc, "spk_emb": e, "z_dur": z})
    with torch.no_grad():
        _, n_pt = ref(torch.from_numpy(t[None]), torch.tensor([t.size]), torch.from_numpy(sc), torch.from_numpy(e), torch.from_numpy(z))
    assert int(n_onnx[0]) == int(n_pt[0]), (n_onnx, n_pt)
    print("check: wav_lengths onnx == torch", int(n_onnx[0]), flush=True)
    for mode, files in graphs.items():   # every graph at lengths other than the 50-token trace
        for f in files.values():
            g = ort.InferenceSession(str(od / f))
            for T in (3, 171):
                feed = {"x": np.random.randint(1, 60, (1, T)).astype(np.int64), "x_lengths": np.array([T]), "spk_emb": e,
                        "scales": sc if mode == "sdp" else sc[:2]} | ({"z_dur": np.random.randn(1, 1, T).astype(np.float32)} if mode == "sdp" else {})
                g.run(None, feed)
    print("check: all graphs run at 3 and 171 tokens", flush=True)

    # samples: the 12 held-out sentences at the defaults (t4, stochastic), seed i; the teacher takes from Matcha-TTS-PL
    sd = DST / f"samples/{V}"
    rows = [f"| # | text | {V} (v2) | VoxCPM2 teacher |", "|---|---|---|---|"]
    for i, s in enumerate(S):
        t = ids(s); z = np.random.default_rng(i).standard_normal((1, 1, t.size)).astype(np.float32)
        wav, n = sess.run(None, {"x": t[None], "x_lengths": np.array([t.size]), "scales": sc, "spk_emb": e, "z_dur": z})
        sid = f"e{i + 1:02d}"; sf.write(sd / f"{sid}.wav", wav[0, :n[0]], 22050)
        tch = OLD / f"samples/{V}/{sid}_teacher.wav"
        if tch.exists():
            shutil.copy(tch, sd / f"{sid}_teacher.wav")
        rows.append(f"| {sid} | {s} | [model]({sid}.wav) | " + (f"[teacher]({sid}_teacher.wav) |" if tch.exists() else "– |"))
    (sd / "README.md").write_text(f"Held-out test sentences (not in the training set), synthesized with `onnx/{V}/matcha_pl_sdp_t4.onnx` at the voice's defaults "
                                  f"(temperature 0.8, tempo 0.8, stochastic durations at {B.DUR_T}, style 8, z_dur seed = sentence index); teacher = VoxCPM2 "
                                  f"with the frozen {V} voice.\n\n" + "\n".join(rows) + "\n", encoding="utf-8")
    print(len(S), "samples", flush=True)

    # shared files and the index of every voice built so far
    for d in ("english", "data"):
        if not (DST / d).exists():
            shutil.copytree(OLD / d, DST / d)
    old_idx = {v["id"]: v for v in json.loads((OLD / "onnx/voices_index.json").read_text(encoding="utf-8"))["voices"]}
    built = [v for v in ORDER if (DST / f"onnx/{v}/voices.json").exists()]
    index = {"default": built[0], "voices": [{"id": v, "label": v, "gender": old_idx[v]["gender"], "path": f"onnx/{v}/",
                                              "description": old_idx[v]["description"], "defaults": DEFAULTS, "durations": "stochastic", "rev": REV} for v in built]}
    (DST / "onnx/voices_index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    print("voices_index:", built)


if __name__ == "__main__":
    main()
