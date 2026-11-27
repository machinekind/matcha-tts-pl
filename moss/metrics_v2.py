#!/usr/bin/env python3
"""
Card metrics of the v2 release (the published cards' method: scripts/build_edge_release.py samples_and_metrics): UTMOS22,
Whisper large-v3-turbo letter error rate, Resemblyzer similarity to the voice's anchor, on the 12 held-out sentences
(samples/sentences_fav2_eval.txt), temperature 0.8, tempo 0.8, style 8, seed = sentence index; Mac CPU.
  Edge-v2: int8/fp32 · 2/4 steps · streamed/whole, stochastic durations (default) and the int8 default with deterministic ones
  Matcha-TTS-PL-v2: the full-chain graphs, stochastic t4 / t2 and deterministic t4
-> release/next_v2/_metrics_v2.json (voice -> setting -> {utmos, wer, sim}); cards: moss/write_v2_cards.py.
  MATCHA_ROOT=... PYTHONPATH=... .venv-mac/bin/python moss/metrics_v2.py --voices male_voxcpm_2
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "voxcpm")); sys.path.insert(0, str(REPO / "moss"))
NV = REPO / "release/next_v2"; EDGE = NV / "Matcha-TTS-PL-Edge-v2"; MODEL = NV / "Matcha-TTS-PL-v2"
S = [l.strip() for l in open(REPO / "samples/sentences_fav2_eval.txt", encoding="utf-8") if l.strip()]
EDGE_SETTINGS = {"int8_t2_stream": ("int8", 2, True, "stochastic"), "int8_t2_whole": ("int8", 2, False, "stochastic"),
                 "fp32_t2_stream": ("fp32", 2, True, "stochastic"), "fp32_t2_whole": ("fp32", 2, False, "stochastic"),
                 "fp32_t4_whole": ("fp32", 4, False, "stochastic"), "int8_t2_stream_det": ("int8", 2, True, "deterministic")}
MODEL_SETTINGS = {"model_sdp_t4": "matcha_pl_sdp_t4.onnx", "model_sdp_t2": "matcha_pl_sdp_t2.onnx", "model_det_t4": "matcha_pl_t4.onnx"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--voices", nargs="+", default=["male_voxcpm_2"])
    ap.add_argument("--only", nargs="+", help="settings to (re)score; the others keep their stored results"); a = ap.parse_args()
    import librosa
    import onnxruntime as ort
    import torch
    from faster_whisper import WhisperModel
    from resemblyzer import VoiceEncoder, preprocess_wav
    from eval_ckpt import edit, norm
    sys.path.insert(0, str(EDGE)); import tts as T
    from build_model_v2 import ids
    utmos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).eval(); enc = VoiceEncoder(verbose=False)
    asr = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8", cpu_threads=8)
    mp = NV / "_metrics_v2.json"; res = json.loads(mp.read_text()) if mp.exists() else {}
    for v in a.voices:
        anchor = enc.embed_utterance(preprocess_wav(REPO / f"voxcpm/voices/{v}.wav")); res[v] = res.get(v, {}) if a.only else {}

        def score(name, synth):
            u, s, we, wn = [], [], 0, 0
            for k, t in enumerate(S, 1):
                w16 = librosa.resample(synth(k, t), orig_sr=22050, target_sr=16000)
                with torch.inference_mode():
                    u.append(float(utmos(torch.from_numpy(w16)[None], 16000)))
                s.append(float(np.dot(enc.embed_utterance(preprocess_wav(w16, 16000)), anchor)))
                segs, _ = asr.transcribe(w16, language="pl", beam_size=1, condition_on_previous_text=False, without_timestamps=True)
                hyp = " ".join(x.text for x in segs); ref = re.sub(r"[{}]", "", t); we += edit(norm(ref), norm(hyp)); wn += len(norm(ref))
            res[v][name] = {"utmos": round(float(np.mean(u)), 3), "wer": round(we / max(1, wn), 4), "sim": round(float(np.mean(s)), 3)}
            print(v, name, res[v][name], flush=True); mp.write_text(json.dumps(res, indent=1))

        for name, (prec, steps, stream, dur) in EDGE_SETTINGS.items():
            if a.only and name not in a.only:
                continue
            tts = T.EdgeTTS(v, prec, steps, threads=4, root=EDGE, durations=dur)
            score(name, lambda k, t: tts.synthesize(t, stream=stream, seed=k))
        vj = json.loads((MODEL / f"onnx/{v}/voices.json").read_text(encoding="utf-8"))
        e = (np.array(vj["speakers"]["0"]["emb"], np.float32) + np.array(vj["styles"]["8"]["emb"], np.float32))[None]
        for name, f in MODEL_SETTINGS.items():
            if a.only and name not in a.only:
                continue
            sess = ort.InferenceSession(str(MODEL / f"onnx/{v}/{f}")); sdp = "sdp" in f

            def synth(k, t):
                x = ids(t); rng = np.random.default_rng(k)
                feed = {"x": x[None], "x_lengths": np.array([x.size]), "spk_emb": e,
                        "scales": np.array([0.8, 0.8, vj["durations"]["sdp"]["dur_temperature"]] if sdp else [0.8, 0.8], np.float32)}
                if sdp:
                    feed["z_dur"] = rng.standard_normal((1, 1, x.size)).astype(np.float32)
                wav, n = sess.run(None, feed)
                return wav[0, :n[0]]
            score(name, synth)


if __name__ == "__main__":
    main()
