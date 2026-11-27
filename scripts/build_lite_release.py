#!/usr/bin/env python3
"""
Build the local copies of two HF model repos (not pushed by this script):
  release/Matcha-TTS-PL-Lite        Matcha-TTS-PL voices with the mel-level fix baked in + the small HiFi-GAN V2 vocoder (0.93 M),
                                    fp32 ONNX (acoustic model 2 / 4 ODE steps + vocoder) and PyTorch checkpoints
  release/Matcha-TTS-PL-Lite-INT8   the same voices as the edge chain benchmarked in EXPERIMENTS.md E65: acoustic model static
                                    int8 (QDQ, per-channel, calibrated on 40 sentences) + vocoder fp16
Per voice: graphs, voices.json (copied from Matcha-TTS-PL + chain description), 12 eval samples, metrics (UTMOS, Whisper WER,
similarity) -> release/_lite_metrics.json. README / ATTRIBUTION / LICENSE are written by write_lite_cards.py.
  .venv-mac/bin/python scripts/build_lite_release.py --voices male_voxcpm_2 [female_voxcpm_2]
"""
import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf
import torch

REPO = Path(__file__).resolve().parent.parent
os.environ.setdefault("ESPEAK_DATA_PATH", "/opt/homebrew/share/espeak-ng-data"); os.environ.setdefault("PHONEMIZER_ESPEAK_LIBRARY", "/opt/homebrew/lib/libespeak-ng.dylib")
sys.path.insert(0, str(REPO / "scripts")); sys.path.insert(0, str(REPO / "voxcpm"))
import bench_cpu_export as E  # noqa: E402  (torch.onnx patches, Matcha path, Mel wrapper)
from bench_cpu_quant import degemm  # noqa: E402
from fix_mel_level import D_MEAN, D_STD  # noqa: E402
from matcha.hifigan.env import AttrDict  # noqa: E402
from matcha.hifigan.models import Generator  # noqa: E402
from matcha.text import text_to_sequence  # noqa: E402
from matcha.utils.utils import intersperse  # noqa: E402
from english_detect import mark_english  # noqa: E402

MAIN = REPO / "release/Matcha-TTS-PL-v2"
LITE, INT8 = REPO / "release/Matcha-TTS-PL-Lite", REPO / "release/Matcha-TTS-PL-Lite-INT8"
CKPT = {v: REPO / f"runs_voices/{v}/matcha/checkpoints/step_step=007499.ckpt" for v in ("male_voxcpm_2", "female_voxcpm_2", "female_voxcpm_1")}
SMALL = {"male_voxcpm_2": REPO / "runs_voices/male_voxcpm_2/hifigan_small/hifigan_v2_vast/g_02570000",
         "female_voxcpm_2": REPO / "runs_voices/female_voxcpm_2/hifigan_small/hifigan_v2/g_02570000"}
OWN = {"male_voxcpm_2": REPO / "runs_voices/male_voxcpm_2/hifigan/g_02505000", "female_voxcpm_2": REPO / "runs_voices/female_voxcpm_2/hifigan/g_02515000"}
S = [l.strip() for l in open(REPO / "samples/sentences_fav2_eval.txt", encoding="utf-8") if l.strip()]


def ids_of(t):
    return intersperse(text_to_sequence(re.sub(r"\s+\?", "?", mark_english(t)), ["polish_mixed_cleaners"])[0], 0)


def export_voice(v, vocoder_ckpt):
    lo, io_ = LITE / "onnx" / v, INT8 / "onnx" / v
    lo.mkdir(parents=True, exist_ok=True); io_.mkdir(parents=True, exist_ok=True)
    # PyTorch checkpoints: Matcha with the data statistics in its buffers + the small vocoder
    c = torch.load(MAIN / "model" / f"matcha_pl_v2_{v}.ckpt", map_location="cpu", weights_only=False)   # the published (stripped) checkpoint = step 7.5k
    c["state_dict"]["mel_mean"] = torch.tensor(D_MEAN); c["state_dict"]["mel_std"] = torch.tensor(D_STD)
    (LITE / "model").mkdir(parents=True, exist_ok=True); torch.save(c, LITE / "model" / f"matcha_pl_lite_{v}.ckpt")
    vd = LITE / "vocoder" / v; vd.mkdir(parents=True, exist_ok=True)
    shutil.copy(vocoder_ckpt, vd / "generator_v2"); shutil.copy(vocoder_ckpt.parent / "config.json", vd / "config.json")
    # ONNX: acoustic model (2 / 4 steps) with spk_emb input, vocoder
    matcha = E.load_matcha("matcha", LITE / "model" / f"matcha_pl_lite_{v}.ckpt", "cpu")
    spk = matcha.spk_emb.weight.detach()[20:21].clone(); matcha.n_spks = 1
    x = torch.randint(1, 20, (1, 50), dtype=torch.long); inp = (x, torch.LongTensor([50]), torch.tensor([0.8, 0.8]), spk)
    dyn = {"x": {0: "b", 1: "t"}, "x_lengths": {0: "b"}, "spk_emb": {0: "b"}, "mel": {0: "b", 2: "f"}, "mel_lengths": {0: "b"}}
    with torch.no_grad():
        for n in (2, 4):
            for m in matcha.modules():
                if hasattr(m, "cos_cached"):
                    m.cos_cached = None; m.sin_cached = None
            torch.onnx.export(E.Mel(matcha, n).eval(), inp, str(lo / f"acoustic_t{n}.onnx"), input_names=["x", "x_lengths", "scales", "spk_emb"],
                              output_names=["mel", "mel_lengths"], dynamic_axes=dyn, opset_version=15, do_constant_folding=True)
        cfg = json.loads((vocoder_ckpt.parent / "config.json").read_text())
        g = Generator(AttrDict(cfg)); g.load_state_dict(torch.load(vocoder_ckpt, map_location="cpu", weights_only=False)["generator"]); g.eval(); g.remove_weight_norm()
        torch.onnx.export(g, (torch.randn(1, 80, 200),), str(lo / "vocoder.onnx"), input_names=["mel"], output_names=["wav"],
                          dynamic_axes={"mel": {0: "b", 2: "f"}, "wav": {0: "b", 2: "s"}}, opset_version=15, do_constant_folding=True)
    # voices.json: the main repo's (speaker + style vectors, defaults), plus how this repo's graphs chain
    vj = json.loads((MAIN / "onnx" / v / "voices.json").read_text(encoding="utf-8"))
    emb = lambda style: (np.array(vj["speakers"]["0"]["emb"]) + np.array(vj["styles"][str(style)]["emb"])).astype(np.float32)[None]   # noqa: E731
    # INT8 repo: static int8 acoustic model (calibration: 40 sentences, this voice, neutral style), fp16 vocoder
    from bench_quant import Reader
    from onnxconverter_common import float16
    from onnxruntime.quantization import QuantFormat, QuantType, quantize_static
    calib_ids = json.loads((REPO / "bench/quant_inputs.json").read_text())["calib"]["matcha"]
    for n in (2, 4):
        m = onnx.load(lo / f"acoustic_t{n}.onnx"); degemm(m.graph, {t.name: t for t in m.graph.initializer}); tmp = io_ / "_tmp.onnx"; onnx.save(m, tmp)
        feeds = [{"x": np.array([i], np.int64), "x_lengths": np.array([len(i)], np.int64), "scales": np.array([0.8, 0.8], np.float32), "spk_emb": emb(8)} for i in calib_ids]
        quantize_static(tmp, io_ / f"acoustic_t{n}_int8.onnx", Reader(feeds), quant_format=QuantFormat.QDQ, per_channel=True, activation_type=QuantType.QInt8,
                        weight_type=QuantType.QInt8, op_types_to_quantize=["Conv", "ConvTranspose", "MatMul"], extra_options={"CalibMovingAverage": True})
        tmp.unlink()
    onnx.save(float16.convert_float_to_float16(onnx.load(lo / "vocoder.onnx"), keep_io_types=True), io_ / "vocoder_fp16.onnx")
    # graph fixes (EXPERIMENTS.md E68, numerically equivalent up to rounding): Mish via exp ops in both repos; in the int8 graphs also
    # the tied ODE-step weights read from the first step's per-channel int8 tensors instead of being re-quantised at every call
    from optimize_matcha_onnx import optimize
    for n in (2, 4):
        optimize(lo / f"acoustic_t{n}.onnx", lo / f"acoustic_t{n}.onnx", quantized=False)
        optimize(io_ / f"acoustic_t{n}_int8.onnx", io_ / f"acoustic_t{n}_int8.onnx", quantized=True)
    for d, chain in ((lo, {"acoustic": {"2": "acoustic_t2.onnx", "4": "acoustic_t4.onnx"}, "vocoder": "vocoder.onnx", "precision": "fp32"}),
                     (io_, {"acoustic": {"2": "acoustic_t2_int8.onnx", "4": "acoustic_t4_int8.onnx"}, "vocoder": "vocoder_fp16.onnx", "precision": "acoustic int8 (static QDQ), vocoder fp16"})):
        out = dict(vj); out["graphs"] = chain
        out["mel_level"] = "data statistics (fixed); the mel goes straight into the vocoder"
        out.pop("highpass_hz", None)
        (d / "voices.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return emb


def synth(d, n, emb, text, threads=4):
    vj = json.loads((d / "voices.json").read_text())
    so = ort.SessionOptions(); so.intra_op_num_threads = threads
    a = ort.InferenceSession(str(d / vj["graphs"]["acoustic"][str(n)]), so, providers=["CPUExecutionProvider"])
    voc = ort.InferenceSession(str(d / vj["graphs"]["vocoder"]), so, providers=["CPUExecutionProvider"])
    i = ids_of(text)
    mel, ml = a.run(None, {"x": np.array([i], np.int64), "x_lengths": np.array([len(i)], np.int64), "scales": np.array([0.8, 0.8], np.float32), "spk_emb": emb(8)})
    return np.clip(voc.run(None, {"mel": mel[:, :, :int(ml[0])].astype(np.float32)})[0].reshape(-1), -1, 1)


def samples_and_metrics(v, emb):
    import librosa
    from faster_whisper import WhisperModel
    from resemblyzer import VoiceEncoder, preprocess_wav
    from eval_ckpt import edit, norm
    utmos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).eval(); enc = VoiceEncoder(verbose=False)
    asr = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8", cpu_threads=8)
    anchor = enc.embed_utterance(preprocess_wav(REPO / f"voxcpm/voices/{v}.wav"))
    res = {}
    from matcha.cli import load_vocoder
    from matcha.models.matcha_tts import MatchaTTS
    _l = torch.load; torch.load = lambda *a_, **k: _l(*a_, **{**k, "weights_only": False})
    base = MatchaTTS.load_from_checkpoint(CKPT[v], map_location="cpu").eval()
    own = load_vocoder("hifigan_univ_v1", str(OWN[v]), "cpu")[0]
    torch.load = _l

    def released(t, k):   # the Matcha-TTS-PL chain as published: original mel level + the voice's own HiFi-GAN v1, 4 steps
        x = torch.tensor(ids_of(t))[None]
        with torch.inference_mode():
            torch.manual_seed(k)
            mel = base.synthesise(x, torch.tensor([x.shape[1]]), n_timesteps=4, temperature=0.8, spks=torch.tensor([20]), length_scale=0.8, styles=torch.tensor([8]))["mel"]
            return own(mel).clamp(-1, 1).squeeze().numpy()
    for repo, n in (("released", 4), (LITE, 4), (LITE, 2), (INT8, 2), (INT8, 4)):
        name = repo if isinstance(repo, str) else repo.name
        if not isinstance(repo, str):
            d = repo / "onnx" / v; sd = repo / "samples" / v; sd.mkdir(parents=True, exist_ok=True)
        u, s, we, wn = [], [], 0, 0
        for k, t in enumerate(S, 1):
            w = released(t, k) if isinstance(repo, str) else synth(d, n, emb, t)
            if (repo is LITE and n == 4) or (repo is INT8 and n == 2):   # the published samples: Lite at 4 steps, INT8 at 2 steps (its edge setting)
                sf.write(sd / f"e{k:02d}.wav", w, 22050)
            w16 = librosa.resample(w, orig_sr=22050, target_sr=16000)
            with torch.inference_mode():
                u.append(float(utmos(torch.from_numpy(w16)[None], 16000)))
            s.append(float(np.dot(enc.embed_utterance(preprocess_wav(w16, 16000)), anchor)))
            segs, _ = asr.transcribe(w16, language="pl", beam_size=1, condition_on_previous_text=False, without_timestamps=True)
            hyp = " ".join(x.text for x in segs); ref = re.sub(r"[{}]", "", t)
            we += edit(norm(ref), norm(hyp)); wn += len(norm(ref))
        res[f"{name}_t{n}"] = {"utmos": round(float(np.mean(u)), 3), "wer": round(we / max(1, wn), 4), "sim": round(float(np.mean(s)), 3)}
        print(v, name, n, res[f"{name}_t{n}"], flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--voices", nargs="+", required=True); ap.add_argument("--no-metrics", action="store_true")
    ap.add_argument("--metrics-only", action="store_true", help="keep the graphs, redo samples + metrics")
    a = ap.parse_args()
    mp = REPO / "release/_lite_metrics.json"; metrics = json.loads(mp.read_text()) if mp.exists() else {}
    for v in a.voices:
        if a.metrics_only:
            vj = json.loads((MAIN / "onnx" / v / "voices.json").read_text(encoding="utf-8"))
            emb = lambda style, vj=vj: (np.array(vj["speakers"]["0"]["emb"]) + np.array(vj["styles"][str(style)]["emb"])).astype(np.float32)[None]   # noqa: E731
        else:
            emb = export_voice(v, SMALL[v]); print(v, "graphs ok", flush=True)
        if not a.no_metrics:
            metrics[v] = samples_and_metrics(v, emb); mp.write_text(json.dumps(metrics, indent=1))
    for repo in (LITE, INT8):   # index of the voices present in this repo (order: male_voxcpm_2 first)
        vs = [v for v in ("male_voxcpm_2", "female_voxcpm_2") if (repo / "onnx" / v / "voices.json").exists()]
        (repo / "onnx/voices_index.json").write_text(json.dumps({"default": vs[0], "voices": [{"id": v, "path": f"onnx/{v}/voices.json"} for v in vs]}, indent=1))


if __name__ == "__main__":
    main()
