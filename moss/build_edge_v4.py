#!/usr/bin/env python3
"""
Local v4 build of Matcha-TTS-PL-Edge (E79-v4): the same layout and graphs as the published Edge repo, for the v4
male_voxcpm_2 model (conversational dataset, 20k steps) — NOT published, lives in runs_v4/Matcha-TTS-PL-Edge-v4.
  male_voxcpm_2/
    encoder(.onnx|_int8.onnx)          text encoder + deterministic duration predictor (as published)
    encoder_sdp(.onnx|_int8.onnx)      text encoder + the flow-matching duration predictor (E64), 10 Euler steps baked in;
                                       extra input z_dur [1,1,T] (standard normal, one per token), scales [temperature,
                                       length_scale, dur_temperature]; same outputs as encoder (mu, mel_lengths)
    decoder_t2 / decoder_t4 (+_int8)   flow-matching decoder, 2 / 4 ODE steps, whole mel or a chunk (streaming)
    vocoder.onnx / vocoder_fp16.onnx   small HiFi-GAN V2: --vocoder-ckpt (the v4 fine-tune) or the published one as a stand-in
    pytorch/                           Matcha checkpoint (data statistics in the buffers), sdp_v4.pt, HiFi-GAN V2 generator
    voices.json                        v4 speaker + style vectors, defaults, graph map, durations (default stochastic), streaming
    samples/eNN.wav                    the 12 eval sentences, default setting (int8, 2 steps, stochastic, streamed)
  tts.py (scripts/edge/tts.py, --durations), frontend/, requirements.txt, voices_index.json
  .venv-mac/bin/python moss/build_edge_v4.py [--vocoder-ckpt PATH_TO_g_xxxxxxxx] [--no-export]
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
os.environ.setdefault("ESPEAK_DATA_PATH", "/opt/homebrew/share/espeak-ng-data"); os.environ.setdefault("PHONEMIZER_ESPEAK_LIBRARY", "/opt/homebrew/lib/libespeak-ng.dylib")
sys.path.insert(0, str(REPO / "scripts")); sys.path.insert(0, str(REPO / "voxcpm"))
import bench_cpu_export as E  # noqa: E402  (torch.onnx / torch.load patches, Matcha path)
import export_split_chain as X  # noqa: E402
from fix_mel_level import D_MEAN, D_STD  # noqa: E402
sys.path.insert(0, os.environ.get("MATCHA_ROOT", str(REPO / "Matcha-TTS")))   # a worktree's own Matcha-TTS may be an empty submodule
from matcha.models.components.duration_predictors import load_sdp, save_sdp  # noqa: E402
from matcha.utils.model import fix_len_compatibility, generate_path, sequence_mask  # noqa: E402

V4 = REPO / "runs_v4"
PUB = REPO / "release/Matcha-TTS-PL-Edge"   # the published Edge repo (template: code, frontend, stand-in vocoder)
# per voice: v4 Matcha checkpoint, its stochastic duration predictor (+ validation cache for the tempo calibration), v4 small V2
VOICE_CFG = {"male_voxcpm_2": {"ckpt": V4 / "matcha_v4_male_voxcpm_2/final.ckpt", "sdp": V4 / "sdp_v4"},
             "female_voxcpm_2": {"ckpt": V4 / "matcha_v4_female_voxcpm_2/final.ckpt", "sdp": V4 / "sdp_v4f"}}
DUR_T, DUR_STEPS = 0.667, 10
V = OUT = D = CKPT = SDP = LENGTH_FACTOR = None; TAG = "v4"; RELEASE = False


def length_factor(sdp_dir):
    """E64 tempo calibration: deterministic mean length (ceil) / stochastic mean length (round) on the validation features"""
    f = sdp_dir / "length_factor.json"
    if f.exists():
        return json.loads(f.read_text())["length_factor"]
    sdp = load_sdp(sdp_dir / "sdp_best.pt"); val = torch.load(sdp_dir / "val.pt", weights_only=False)
    det = np.mean([float(torch.ceil(v.exp()).sum()) for v in val["logw_det"]]); tot = []
    with torch.no_grad():
        for s_ in range(3):
            g = torch.Generator().manual_seed(s_)
            for h in val["hidden"]:
                h = h.float()[None]; m = torch.ones(1, 1, h.shape[-1])
                tot.append(float(torch.clamp_min(sdp.sample(h, m, temperature=DUR_T, generator=g).exp().round(), 1).sum()))
    lf = float(det / np.mean(tot)); f.write_text(json.dumps({"length_factor": round(lf, 4), "dur_temperature": DUR_T}))
    return round(lf, 4)


class EncDurSDP(torch.nn.Module):
    """synthesise()'s stochastic branch with the decoder removed: encoder -> SDP Euler steps from z_dur -> round -> length regulation"""
    def __init__(self, m, sdp):
        super().__init__(); self.m, self.sdp = m, sdp

    def forward(self, x, x_lengths, scales, spk_emb, z_dur):
        mu_x, logw, x_mask, h_x = self.m.encoder(x, x_lengths, spk_emb, return_hidden=True)
        w = z_dur * scales[2]
        for k in range(DUR_STEPS):
            w = w + (1.0 / DUR_STEPS) * self.sdp.estimator(w, x_mask, h_x, torch.tensor(k / DUR_STEPS))
        logw = w * x_mask
        w_r = torch.clamp_min(torch.round(torch.exp(logw) * x_mask), 1.0) * x_mask * (scales[1] * LENGTH_FACTOR)
        y_lengths = torch.clamp_min(torch.sum(w_r, [1, 2]), 1).long()
        y_max = y_lengths.max(); y_max_ = fix_len_compatibility(y_max)
        y_mask = sequence_mask(y_lengths, y_max_).unsqueeze(1).to(x_mask.dtype)
        attn = generate_path(w_r.squeeze(1), (x_mask.unsqueeze(-1) * y_mask.unsqueeze(2)).squeeze(1)).unsqueeze(1)
        mu_y = torch.matmul(attn.squeeze(1).transpose(1, 2), mu_x.transpose(1, 2)).transpose(1, 2)
        return mu_y[:, :, :y_max], y_lengths


def prepare():
    """v4 checkpoint with the data statistics in the buffers (the Lite / Edge mel level), SDP with its tempo factor, a
    LITE-shaped staging dir so export_split_chain.export() runs unchanged, and voices.json with v4's own vectors"""
    (D / "pytorch/hifigan_v2").mkdir(parents=True, exist_ok=True)
    c = torch.load(CKPT, map_location="cpu", weights_only=False)
    c["state_dict"]["mel_mean"] = torch.tensor(D_MEAN); c["state_dict"]["mel_std"] = torch.tensor(D_STD)
    torch.save(c, D / f"pytorch/matcha_pl_edge_{TAG}_{V}.ckpt")
    sdp = load_sdp(SDP); sdp.length_factor = LENGTH_FACTOR; sdp.config["length_factor"] = LENGTH_FACTOR
    save_sdp(sdp, D / f"pytorch/sdp_{TAG}.pt", trained_on="the encoder features of this voice's Matcha checkpoint", dur_temperature=DUR_T, steps=DUR_STEPS)
    sd = c["state_dict"]
    spk = sd["spk_emb.weight"][20].float().numpy(); sty = sd["style_emb.weight"].float().numpy()
    vj = json.loads((PUB / V / "voices.json").read_text(encoding="utf-8"))
    vj["speakers"]["0"]["emb"] = [round(float(v), 7) for v in spk]
    for k in vj["styles"]:
        vj["styles"][k]["emb"] = [round(float(v), 7) for v in sty[int(k)]]
    vj["graphs"]["fp32"]["encoder_sdp"] = "encoder_sdp.onnx"; vj["graphs"]["int8"]["encoder_sdp"] = "encoder_sdp_int8.onnx"
    vj["graphs"]["inputs"]["encoder_sdp"] = ("x [1,T] int64, x_lengths [1], scales [temperature, length_scale, dur_temperature], spk_emb [1,D], "
                                             "z_dur [1,1,T] standard normal -> mu [1,80,F], mel_lengths")
    vj["durations"] = {"default": "stochastic", "sdp": {"dur_temperature": DUR_T, "steps": DUR_STEPS, "length_factor": LENGTH_FACTOR,
                       "note": "flow-matching duration predictor (EXPERIMENTS.md E64, E79-v4); length calibrated so the mean tempo matches the deterministic path"}}
    vj["model"] = ("v2: conversational dataset (VoxCPM2 CFG 2.5), 20k steps" if RELEASE else
                   "v4: conversational dataset (VoxCPM2 CFG 2.5), 20k steps, EXPERIMENTS.md E79-v4 — local build, not published")
    (D / "voices.json").write_text(json.dumps(vj, ensure_ascii=False, indent=1), encoding="utf-8")
    st = V4 / f"_stage_lite_{V}"; (st / "model").mkdir(parents=True, exist_ok=True); (st / f"onnx/{V}").mkdir(parents=True, exist_ok=True)
    shutil.copy(D / f"pytorch/matcha_pl_edge_{TAG}_{V}.ckpt", st / f"model/matcha_pl_lite_{V}.ckpt")
    shutil.copy(D / "voices.json", st / f"onnx/{V}/voices.json")
    return st


def export_graphs(stage):
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import QuantFormat, QuantType, quantize_static
    from bench_cpu_quant import degemm
    from bench_quant import Reader
    from optimize_matcha_onnx import optimize
    X.LITE = stage
    spk = X.export(V, D, {"encdur": "encoder", "dec_t2": "decoder_t2", "dec_t4": "decoder_t4"}); (D / "spk_emb.npy").unlink(missing_ok=True)
    m = E.load_matcha("matcha", stage / f"model/matcha_pl_lite_{V}.ckpt", "cpu"); m.n_spks = 1
    for mod in m.modules():
        if hasattr(mod, "cos_cached"):
            mod.cos_cached = None; mod.sin_cached = None
    sdp = load_sdp(D / f"pytorch/sdp_{TAG}.pt")
    x = torch.randint(1, 20, (1, 50)); sc = torch.tensor([0.8, 0.8, DUR_T]); zd = torch.randn(1, 1, 50); spk_t = torch.tensor(spk)
    with torch.no_grad():
        torch.onnx.export(EncDurSDP(m, sdp).eval(), (x, torch.LongTensor([50]), sc, spk_t, zd), str(D / "encoder_sdp.onnx"),
                          input_names=["x", "x_lengths", "scales", "spk_emb", "z_dur"], output_names=["mu", "mel_lengths"],
                          dynamic_axes={"x": {1: "t"}, "z_dur": {2: "t"}, "mu": {2: "f"}}, opset_version=15, do_constant_folding=True)
    ids = json.loads((REPO / "bench/quant_inputs.json").read_text())["calib"]["matcha"]
    rng = np.random.default_rng(0)
    feeds = [{"x": np.array([i], np.int64), "x_lengths": np.array([len(i)], np.int64), "scales": np.array([0.8, 0.8, DUR_T], np.float32),
              "spk_emb": spk, "z_dur": rng.standard_normal((1, 1, len(i))).astype(np.float32)} for i in ids]
    mm = onnx.load(D / "encoder_sdp.onnx"); degemm(mm.graph, {t.name: t for t in mm.graph.initializer}); tmp = D / "_tmp.onnx"; onnx.save(mm, tmp)
    quantize_static(tmp, D / "encoder_sdp_int8.onnx", Reader(feeds), quant_format=QuantFormat.QDQ, per_channel=True, activation_type=QuantType.QInt8,
                    weight_type=QuantType.QInt8, op_types_to_quantize=["Conv", "ConvTranspose", "MatMul"], extra_options={"CalibMovingAverage": True})
    tmp.unlink(); optimize(D / "encoder_sdp_int8.onnx", D / "encoder_sdp_int8.onnx", quantized=True); optimize(D / "encoder_sdp.onnx", D / "encoder_sdp.onnx", quantized=False)
    # check: encoder_sdp (fp32) vs the PyTorch stochastic path with the same noise
    s = ort.InferenceSession(str(D / "encoder_sdp.onnx"), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = EncDurSDP(m, sdp).eval()(torch.tensor(feeds[0]["x"]), torch.tensor(feeds[0]["x_lengths"]), torch.tensor(feeds[0]["scales"]), spk_t, torch.tensor(feeds[0]["z_dur"]))
    mu, ml = s.run(None, feeds[0])
    print(f"encoder_sdp check: frames onnx {int(ml[0])} vs torch {int(ref[1][0])}, max |Δmu| {float(np.abs(mu - ref[0].numpy()).max()):.2e}", flush=True)


def vocoder(ckpt):
    """small HiFi-GAN V2 -> vocoder.onnx + vocoder_fp16.onnx (as the Lite build); without a checkpoint: the published one"""
    if ckpt is None:
        for f in ("vocoder.onnx", "vocoder_fp16.onnx"):
            shutil.copy(PUB / V / f, D / f)
        for f in ("generator_v2", "config.json"):
            shutil.copy(PUB / V / f"pytorch/hifigan_v2/{f}", D / f"pytorch/hifigan_v2/{f}")
        return "published small HiFi-GAN V2 70k (stand-in until the v4 fine-tune)"
    import onnx
    from onnxconverter_common import float16
    from matcha.hifigan.env import AttrDict
    from matcha.hifigan.models import Generator
    ckpt = Path(ckpt); cfg = json.loads((ckpt.parent / "config.json").read_text())
    g = Generator(AttrDict(cfg)); g.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["generator"]); g.eval(); g.remove_weight_norm()
    torch.save({"generator": g.state_dict()}, D / "pytorch/hifigan_v2/generator_v2"); (D / "pytorch/hifigan_v2/config.json").write_text(json.dumps(cfg, indent=2))
    with torch.no_grad():
        torch.onnx.export(g, (torch.randn(1, 80, 200),), str(D / "vocoder.onnx"), input_names=["mel"], output_names=["wav"],
                          dynamic_axes={"mel": {2: "f"}, "wav": {2: "t"}}, opset_version=15, do_constant_folding=True)
    onnx.save(float16.convert_float_to_float16(onnx.load(D / "vocoder.onnx"), keep_io_types=True), D / "vocoder_fp16.onnx")
    return f"v4 fine-tune {ckpt.parent.name}/{ckpt.name}"


def code(voc_note):
    shutil.copy(REPO / "scripts/edge/tts.py", OUT / "tts.py")
    if (OUT / "frontend").exists():
        shutil.rmtree(OUT / "frontend")
    shutil.copytree(PUB / "frontend", OUT / "frontend")
    shutil.copy(PUB / "requirements.txt", OUT / "requirements.txt")
    vs = [v for v in ("male_voxcpm_2", "female_voxcpm_2") if (OUT / v / "voices.json").exists()]
    pub = {v["id"]: v for v in json.loads((PUB / "voices_index.json").read_text(encoding="utf-8"))["voices"]}   # the published format (the Space reads it)
    rev = "v2-20261023" if RELEASE else "v4-local"   # browser cache key (the Space): bump on every rebuild of published files
    (OUT / "voices_index.json").write_text(json.dumps({"default": vs[0], "voices": [
        {**pub[v], "defaults": json.loads((OUT / v / "voices.json").read_text(encoding="utf-8"))["defaults"], "durations": "stochastic", "rev": rev} for v in vs]},
        ensure_ascii=False, indent=1))
    if RELEASE:
        return   # cards: moss/write_v2_cards.py
    (OUT / "BUILD.md").write_text(f"""# Matcha-TTS-PL-Edge — local v4 build (not published)

Same layout, graphs and tts.py as the published Matcha-TTS-PL-Edge, for one voice: male_voxcpm_2 trained on the v4
conversational dataset (EXPERIMENTS.md E79-v4). Additions: `encoder_sdp(.onnx|_int8.onnx)` = stochastic durations (E64), used by
default (`voices.json` "durations"); `python tts.py --durations deterministic` gives the published behaviour.
Vocoder: {voc_note}.

    python tts.py "Dzień dobry! Czy mogę w czymś pomóc?" -o out.wav             # int8, 2 steps, streamed, stochastic durations
    python tts.py "…" --precision fp32 --steps 4 --durations deterministic --no-stream
""", encoding="utf-8")


def samples():
    sys.path.insert(0, str(OUT)); sys.path.insert(0, str(OUT / "frontend"))
    import importlib
    tts = importlib.import_module("tts")
    (D / "samples").mkdir(exist_ok=True)
    S = [l.strip() for l in open(REPO / "samples/sentences_fav2_eval.txt", encoding="utf-8") if l.strip()]
    t = tts.EdgeTTS(V, "int8", 2, root=OUT); t.warmup()
    for i, s in enumerate(S):
        tts.write_wav(D / f"samples/e{i + 1:02d}.wav", t.synthesize(s, seed=i))
    print(len(S), "samples (int8, 2 steps, stochastic, streamed)")


def main():
    global V, OUT, D, CKPT, SDP, LENGTH_FACTOR, TAG, RELEASE
    ap = argparse.ArgumentParser(); ap.add_argument("--vocoder-ckpt"); ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--voice", default="male_voxcpm_2", choices=list(VOICE_CFG))
    ap.add_argument("--out", type=Path, default=V4 / "Matcha-TTS-PL-Edge-v4", help="repo root; release/next_v2/Matcha-TTS-PL-Edge-v2 for the v2 release")
    ap.add_argument("--release", action="store_true", help="v2 release naming (file tags v2, no BUILD.md: the cards come from moss/write_v2_cards.py)")
    a = ap.parse_args()
    V, OUT, RELEASE = a.voice, a.out, a.release; TAG = "v2" if RELEASE else "v4"; D = OUT / V
    CKPT, SDP = VOICE_CFG[V]["ckpt"], VOICE_CFG[V]["sdp"] / "sdp_best.pt"; LENGTH_FACTOR = length_factor(VOICE_CFG[V]["sdp"])
    print(V, "length factor", LENGTH_FACTOR, flush=True)
    D.mkdir(parents=True, exist_ok=True)
    stage = prepare()
    if not a.no_export:
        export_graphs(stage)
    note = vocoder(a.vocoder_ckpt)
    code(note)
    samples()
    shutil.rmtree(stage, ignore_errors=True)
    print("built", D, "| vocoder:", note)


if __name__ == "__main__":
    main()
