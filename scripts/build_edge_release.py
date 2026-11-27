#!/usr/bin/env python3
"""
Build release/Matcha-TTS-PL-Edge (E76): one repo for edge CPUs with every precision and streaming, replacing the local Lite /
Lite-INT8 builds. Per voice (male_voxcpm_2, female_voxcpm_2):
  encoder(.onnx|_int8.onnx)        text encoder + duration predictor (export_split_chain.py, Lite checkpoint = mel-level fix)
  decoder_t2 / decoder_t4 (+_int8) flow-matching decoder, 2 / 4 ODE steps, on the whole mel or a chunk
  vocoder.onnx / vocoder_fp16.onnx HiFi-GAN V2 (the voice's own, 70k steps)
  pytorch/                         Matcha checkpoint (data statistics in the buffers) + HiFi-GAN V2 generator, for fine-tuning
  voices.json                      speaker + style vectors, defaults, graph map, streaming defaults
  samples/eNN.wav                  12 held-out sentences, the default setting (int8, 2 steps, streamed)
Root: tts.py (scripts/edge/tts.py), frontend/ (text.py + english_detect.py + word lists), requirements.txt, voices_index.json.
Metrics (UTMOS, Whisper WER, similarity) per setting -> release/_edge_metrics.json. Cards: write_edge_cards.py.
  .venv-mac/bin/python scripts/build_edge_release.py [--voices ...] [--no-export] [--no-metrics]
"""
import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
os.environ.setdefault("ESPEAK_DATA_PATH", "/opt/homebrew/share/espeak-ng-data"); os.environ.setdefault("PHONEMIZER_ESPEAK_LIBRARY", "/opt/homebrew/lib/libespeak-ng.dylib")
EDGE = REPO / "release/Matcha-TTS-PL-Edge"; LITE, INT8 = REPO / "release/Matcha-TTS-PL-Lite", REPO / "release/Matcha-TTS-PL-Lite-INT8"
VOICES = ("male_voxcpm_2", "female_voxcpm_2")
STREAM = {"chunk": 43, "ode_ctx": 16, "voc_ctx": 12, "min_sentence_chars": 40,
          "suggested": {"chunk": [43, 86], "ode_ctx": [8, 32], "voc_ctx": [8, 12]},
          "note": "frames of 11.6 ms; voc_ctx 12 = bit-exact vocoder; smaller chunks starve playback on Pi-class CPUs (EXPERIMENTS.md E74)"}
S = [l.strip() for l in open(REPO / "samples/sentences_fav2_eval.txt", encoding="utf-8") if l.strip()]
SETTINGS = {"fp32_t4_whole": ("fp32", 4, False), "fp32_t2_whole": ("fp32", 2, False), "int8_t2_whole": ("int8", 2, False),
            "fp32_t2_stream": ("fp32", 2, True), "int8_t2_stream": ("int8", 2, True)}


def export_voice(v):
    sys.path.insert(0, str(REPO / "scripts"))
    import export_split_chain as X
    d = EDGE / v
    X.export(v, d, {"encdur": "encoder", "dec_t2": "decoder_t2", "dec_t4": "decoder_t4"}); (d / "spk_emb.npy").unlink(missing_ok=True)
    shutil.copy(LITE / f"onnx/{v}/vocoder.onnx", d / "vocoder.onnx"); shutil.copy(INT8 / f"onnx/{v}/vocoder_fp16.onnx", d / "vocoder_fp16.onnx")
    (d / "pytorch/hifigan_v2").mkdir(parents=True, exist_ok=True)
    shutil.copy(LITE / f"model/matcha_pl_lite_{v}.ckpt", d / f"pytorch/matcha_pl_edge_{v}.ckpt")
    for f in ("generator_v2", "config.json"):
        shutil.copy(LITE / f"vocoder/{v}/{f}", d / f"pytorch/hifigan_v2/{f}")


def voices_json(v):
    vj = json.loads((LITE / f"onnx/{v}/voices.json").read_text(encoding="utf-8")); vj.pop("graphs", None)
    vj["graphs"] = {"fp32": {"encoder": "encoder.onnx", "decoder": {"2": "decoder_t2.onnx", "4": "decoder_t4.onnx"}, "vocoder": "fp32"},
                    "int8": {"encoder": "encoder_int8.onnx", "decoder": {"2": "decoder_t2_int8.onnx", "4": "decoder_t4_int8.onnx"}, "vocoder": "fp16"},
                    "vocoder": {"fp32": "vocoder.onnx", "fp16": "vocoder_fp16.onnx"},
                    "inputs": {"encoder": "x [1,T] int64, x_lengths [1], scales [temperature, length_scale], spk_emb [1,D] -> mu [1,80,F] (normalised mel prior), mel_lengths",
                               "decoder": "mu, mask [1,1,L], z (noise) [1,80,L], spk_emb, temperature -> mel [1,80,L] (L a multiple of 4; padded frames masked)",
                               "vocoder": "mel [1,80,F] -> wav [1,1,256*F]"}}
    vj["stream"] = STREAM
    vj["mel_level"] = "data statistics (fixed); the decoder's mel goes straight into the vocoder"
    (EDGE / v / "voices.json").write_text(json.dumps(vj, ensure_ascii=False, indent=1), encoding="utf-8")


def code():
    shutil.copy(REPO / "scripts/edge/tts.py", EDGE / "tts.py")
    fe = EDGE / "frontend"; fe.mkdir(exist_ok=True)
    shutil.copy(REPO / "scripts/edge/text.py", fe / "text.py")
    for f in ("english_detect.py", "english_words.txt", "english_phrase_words.txt"):
        shutil.copy(REPO / "voxcpm" / f, fe / f)
    (EDGE / "requirements.txt").write_text("onnxruntime>=1.18\nnumpy\nphonemizer>=3.2   # + libespeak-ng (brew / apt install espeak-ng)\nwordfreq          # recommended: English words that are not on the curated list\nsounddevice       # optional: --play\n")
    vs = [v for v in VOICES if (EDGE / v / "voices.json").exists()]
    main = {x["id"]: x for x in json.loads((REPO / "release/Matcha-TTS-PL-v2/onnx/voices_index.json").read_text())["voices"]}
    (EDGE / "voices_index.json").write_text(json.dumps({"default": vs[0], "voices": [
        {"id": v, "label": v, "gender": main[v]["gender"], "path": f"{v}/", "voices_json": f"{v}/voices.json", "description": main[v]["description"],
         "defaults": {"temperature": 0.8, "length_scale": 0.8, "style": 8}, "rev": "edge-20261020"} for v in vs]}, indent=1, ensure_ascii=False))


def samples_and_metrics(v):
    import librosa
    import torch
    from faster_whisper import WhisperModel
    from resemblyzer import VoiceEncoder, preprocess_wav
    sys.path.insert(0, str(REPO / "voxcpm")); sys.path.insert(0, str(EDGE))
    from eval_ckpt import edit, norm
    import tts as T
    utmos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).eval(); enc = VoiceEncoder(verbose=False)
    asr = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8", cpu_threads=8)
    anchor = enc.embed_utterance(preprocess_wav(REPO / f"voxcpm/voices/{v}.wav")); res = {}
    sd = EDGE / v / "samples"; sd.mkdir(exist_ok=True)
    for name, (prec, steps, stream) in SETTINGS.items():
        tts = T.EdgeTTS(v, prec, steps, threads=4, root=EDGE); u, s, we, wn = [], [], 0, 0
        for k, t in enumerate(S, 1):
            w = tts.synthesize(t, stream=stream, seed=k)
            if name == "int8_t2_stream":
                T.write_wav(sd / f"e{k:02d}.wav", w)
            w16 = librosa.resample(w, orig_sr=22050, target_sr=16000)
            with torch.inference_mode():
                u.append(float(utmos(torch.from_numpy(w16)[None], 16000)))
            s.append(float(np.dot(enc.embed_utterance(preprocess_wav(w16, 16000)), anchor)))
            segs, _ = asr.transcribe(w16, language="pl", beam_size=1, condition_on_previous_text=False, without_timestamps=True)
            hyp = " ".join(x.text for x in segs); ref = re.sub(r"[{}]", "", t); we += edit(norm(ref), norm(hyp)); wn += len(norm(ref))
        res[name] = {"utmos": round(float(np.mean(u)), 3), "wer": round(we / max(1, wn), 4), "sim": round(float(np.mean(s)), 3)}
        print(v, name, res[name], flush=True)
    (sd / "texts.txt").write_text("\n".join(f"e{k:02d}\t{t}" for k, t in enumerate(S, 1)) + "\n", encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--voices", nargs="+", default=list(VOICES))
    ap.add_argument("--no-export", action="store_true"); ap.add_argument("--no-metrics", action="store_true"); a = ap.parse_args()
    EDGE.mkdir(parents=True, exist_ok=True)
    mp = REPO / "release/_edge_metrics.json"; metrics = json.loads(mp.read_text()) if mp.exists() else {}
    for v in a.voices:
        if not a.no_export:
            export_voice(v)
        voices_json(v)
    code()
    if not a.no_metrics:
        for v in a.voices:
            metrics[v] = samples_and_metrics(v); mp.write_text(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
