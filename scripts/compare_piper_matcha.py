#!/usr/bin/env python3
"""
Matcha vs Piper trained on the same voice data (male_voxcpm_2): where do they differ outside the vocoder? Systems:
  teacher        VoxCPM2 recordings of the 12 eval sentences (release samples eNN_teacher.wav)
  matcha_prod    Matcha (current mel level) + own HiFi-GAN, 4 ODE steps, T 0.8, tempo 0.8 (the released chain)
  matcha_fixed   Matcha with the mel level fix + universal HiFi-GAN v1
  piper_<name>   Piper ONNX models given with --piper name=path.onnx (defaults: noise 0.667, noise_w 0.8, length 1.0)
Metrics on the 12 eval sentences: UTMOS, Resemblyzer similarity to the voice anchor, duration ratio to the teacher, F0 (pyin)
spread per utterance (std and 5-95 % range in semitones), F0 contour correlation with the teacher (time-normalised to 100 points,
voiced frames), and on the 8 questions of eval_questions.py the final pitch slope (4 runs each) and how often its direction
matches the teacher. Wavs: samples/piper_vs_matcha/. Results merge into samples/piper_vs_matcha/results.json.
  .venv-mac/bin/python scripts/compare_piper_matcha.py --piper vc2=runs_piper_voices/male_voxcpm_2/pl_PL-male_voxcpm_2.onnx old=export/piper_v2_target/pl_PL-tts-pl.onnx
"""
import argparse
import json
import os
import sys
import wave
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

REPO = Path(__file__).resolve().parent.parent
os.environ.setdefault("ESPEAK_DATA_PATH", "/opt/homebrew/share/espeak-ng-data"); os.environ.setdefault("PHONEMIZER_ESPEAK_LIBRARY", "/opt/homebrew/lib/libespeak-ng.dylib")
sys.path.insert(0, str(REPO / "Matcha-TTS")); sys.path.insert(0, str(REPO / "voxcpm")); sys.path.insert(0, str(REPO / "scripts"))
_l = torch.load; torch.load = lambda *a, **k: _l(*a, **{**k, "weights_only": False})
from matcha.cli import load_vocoder  # noqa: E402
from matcha.models.matcha_tts import MatchaTTS  # noqa: E402
from matcha.text import text_to_sequence  # noqa: E402
from matcha.utils.utils import intersperse  # noqa: E402
from english_detect import mark_english  # noqa: E402
from fix_mel_level import fix  # noqa: E402
from build_mix_v3 import final_slope  # noqa: E402
from eval_questions import Q  # noqa: E402

VOICE = "male_voxcpm_2"; OUT = REPO / "samples/piper_vs_matcha"


def f0(w):
    f, v, _ = librosa.pyin(w, fmin=60, fmax=400, sr=22050, frame_length=1024, hop_length=256)
    return f, v


def stats(w, ref=None):
    f, v = f0(w); st = 12 * np.log2(f[v] / 100.0) if v.any() else np.array([0.0])
    out = {"f0_std_st": float(np.std(st)), "f0_range_st": float(np.percentile(st, 95) - np.percentile(st, 5)), "dur_s": len(w) / 22050}
    if ref is not None:
        fr, vr = f0(ref)
        a = np.interp(np.linspace(0, 1, 100), np.linspace(0, 1, v.sum()), st) if v.sum() > 2 else None
        b = np.interp(np.linspace(0, 1, 100), np.linspace(0, 1, vr.sum()), 12 * np.log2(fr[vr] / 100.0)) if vr.sum() > 2 else None
        out["f0_corr_teacher"] = float(np.corrcoef(a, b)[0, 1]) if a is not None and b is not None else float("nan")
        out["dur_ratio_teacher"] = len(w) / len(ref)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--piper", nargs="*", default=[]); ap.add_argument("--steps", type=int, default=4)
    a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    rp = OUT / "results.json"; res = json.loads(rp.read_text()) if rp.exists() else {}
    from resemblyzer import VoiceEncoder, preprocess_wav
    torch.set_num_threads(8)
    utmos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).eval(); enc = VoiceEncoder(verbose=False)
    anchor = enc.embed_utterance(preprocess_wav(REPO / f"voxcpm/voices/{VOICE}.wav"))
    S = [l.strip() for l in open(REPO / "samples/sentences_fav2_eval.txt", encoding="utf-8") if l.strip()]
    teacher = [librosa.load(REPO / f"release/Matcha-TTS-PL-v2/samples/{VOICE}/e{i + 1:02d}_teacher.wav", sr=22050)[0] for i in range(len(S))]
    qslopes_teacher = json.loads((REPO / f"samples/questions/results_{VOICE}.json").read_text())["teacher"]

    systems = {}
    m = MatchaTTS.load_from_checkpoint(sorted((REPO / f"runs_voices/{VOICE}/matcha/checkpoints").glob("step_*.ckpt"))[-1], map_location="cpu").eval()
    own = load_vocoder("hifigan_univ_v1", str(REPO / f"runs_voices/{VOICE}/hifigan/g_02505000"), "cpu")[0]
    from huggingface_hub import hf_hub_download
    univ = load_vocoder("hifigan_univ_v1", hf_hub_download("AlexAlexBabarika/hifigan-universal-v1", "g_02500000"), "cpu")[0]

    def matcha(text, seed, fixed):
        x = torch.tensor(intersperse(text_to_sequence(mark_english(text), ["polish_mixed_cleaners"])[0], 0))[None]
        with torch.inference_mode():
            torch.manual_seed(seed)
            mel = m.synthesise(x, torch.tensor([x.shape[1]]), n_timesteps=a.steps, temperature=0.8, spks=torch.tensor([20]), length_scale=0.8, styles=torch.tensor([8]))["mel"]
            return (univ(fix(mel)) if fixed else own(mel)).clamp(-1, 1).squeeze().numpy()
    systems["matcha_prod"] = lambda t, s: matcha(t, s, False)
    systems["matcha_fixed"] = lambda t, s: matcha(t, s, True)
    from piper import PiperVoice
    for spec in a.piper:
        name, path = spec.split("=", 1); pv = PiperVoice.load(str(REPO / path))
        def piper(t, s, pv=pv):
            np.random.seed(s); f = OUT / "_tmp.wav"
            with wave.open(str(f), "wb") as wf:
                pv.synthesize_wav(t, wf)
            return librosa.load(f, sr=22050)[0]
        systems[f"piper_{name}"] = piper

    todo = ["teacher"] + list(systems)
    for name in todo:
        if name in res:
            continue
        rows, q = [], []
        for i, s in enumerate(S):
            w = teacher[i] if name == "teacher" else systems[name](s, i)
            if name != "teacher" and i < 4:
                sf.write(OUT / f"sentence{i + 1}_{name}.wav", w, 22050)
            w16 = librosa.resample(w, orig_sr=22050, target_sr=16000)
            with torch.inference_mode():
                r = {"utmos": float(utmos(torch.from_numpy(w16)[None], 16000)), "sim": float(np.dot(enc.embed_utterance(preprocess_wav(w16, 16000)), anchor))}
            r.update(stats(w, None if name == "teacher" else teacher[i])); rows.append(r)
        if name != "teacher":
            agree = 0
            for qi, (_, text) in enumerate(Q):
                sl = []
                for seed in range(4):
                    f = OUT / "_q.wav"; sf.write(f, systems[name](text, 100 + seed), 22050); sl.append(final_slope(str(f))[1])
                med = float(np.median(sl)); tq = qslopes_teacher[str(qi)]["glued"]; agree += int(np.sign(med) == np.sign(tq)); q.append(med)
        keys = rows[0].keys()
        res[name] = {k: round(float(np.nanmean([r[k] for r in rows])), 3) for k in keys}
        if q:
            res[name]["question_slopes_st"] = [round(x, 1) for x in q]; res[name]["question_direction_agree"] = f"{agree}/8"
        print(name, res[name], flush=True); rp.write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
