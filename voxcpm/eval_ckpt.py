#!/usr/bin/env python3
"""
Samples + metrics for one Matcha checkpoint of the male_voxcpm_1 fine-tune (Mac CPU), into the /steps listening page format
(samples/steps/male_voxcpm_1-matcha/<col>/<id>.wav + meta.json): one column per checkpoint, plus the VoxCPM2 teacher's take.

  .venv-mac/bin/python voxcpm/eval_ckpt.py --ckpt runs_fav2/matcha_fav2/checkpoints/step_step=002499.ckpt --col 2500
  .venv-mac/bin/python voxcpm/eval_ckpt.py --teacher        # VoxCPM column (needs voxcpm/.venv; run once)

Synthesis = product settings: speaker 20 (male_voxcpm_1), neutral style 8, 4 ODE steps, temperature 0.8, fine-tuned HiFi-GAN
g_02530000, text through english_detect.mark_english + polish_mixed_cleaners. Metrics per column: UTMOS, Whisper WER
(digits suppressed), similarity to the male_voxcpm_1 anchor (Resemblyzer).
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
VOICE = "male_voxcpm_1"
OUT = REPO / "samples/steps/male_voxcpm_1-matcha"   # set per voice in main() (--voice)
SENT = REPO / "samples/sentences_fav2_eval.txt"
os.environ.setdefault("ESPEAK_DATA_PATH", "/opt/homebrew/share/espeak-ng-data")
os.environ.setdefault("PHONEMIZER_ESPEAK_LIBRARY", "/opt/homebrew/lib/libespeak-ng.dylib")
os.environ.setdefault("MATCHA_ROOT", str(REPO / "Matcha-TTS"))


def norm(t):
    t = unicodedata.normalize("NFD", t.lower().replace("ł", "l"))
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"[^a-z ]", " ", re.sub(r"\s+", " ", t)).split()


def edit(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def metrics(col, rows):
    import librosa, numpy as np, torch
    from faster_whisper import WhisperModel
    from resemblyzer import VoiceEncoder, preprocess_wav
    asr = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8", cpu_threads=6)
    nd = [i for t, i in asr.hf_tokenizer.get_vocab().items() if not t.startswith("<|") and (any(c.isdigit() for c in t) or any(x in t for x in "%$€"))]
    utmos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).eval()
    enc = VoiceEncoder(verbose=False)
    anchor = enc.embed_utterance(preprocess_wav(REPO / f"voxcpm/voices/{VOICE}.wav"))
    res, we, wn = {}, 0, 0
    for r in rows:
        f = OUT / col / f"{r['id']}.wav"
        y, _ = librosa.load(f, sr=16000)
        segs, _ = asr.transcribe(y, language="pl", beam_size=1, condition_on_previous_text=False, without_timestamps=True, suppress_tokens=[-1] + nd)
        hyp = " ".join(s.text for s in segs).strip()
        e = edit(norm(r["text"]), norm(hyp)); we += e; wn += len(norm(r["text"]))
        with torch.inference_mode():
            m = float(utmos(torch.from_numpy(y)[None], 16000).item())
        res[r["id"]] = {"utmos": round(m, 2), "wer": round(e / max(1, len(norm(r["text"]))), 3), "hyp": hyp,
                        "sim": round(float(np.dot(enc.embed_utterance(preprocess_wav(y, 16000)), anchor)), 3)}
    agg = {"utmos": round(sum(v["utmos"] for v in res.values()) / len(res), 3), "wer": round(we / max(1, wn), 3),
           "sim": round(sum(v["sim"] for v in res.values()) / len(res), 3)}
    return res, agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt"); ap.add_argument("--col"); ap.add_argument("--teacher", action="store_true")
    ap.add_argument("--vocoder", default=str(REPO / "runs_vocft/hifigan_ft/g_02530000"))
    ap.add_argument("--length-scale", default="1.0", help="Matcha tempo: < 1 = faster")
    ap.add_argument("--label", default=None, help="column title, e.g. 'Matcha 12.5k + vocoder 10k'")
    ap.add_argument("--voice", default="male_voxcpm_1", help="synthetic voice (anchor, teacher cache, samples/steps/<voice>-matcha)")
    a = ap.parse_args()
    global VOICE, OUT
    VOICE, OUT = a.voice, REPO / f"samples/steps/{a.voice}-matcha"
    sys.path.insert(0, str(REPO / "voxcpm"))
    from english_detect import mark_english
    rows = [{"id": f"e{i + 1:02d}", "cat": "eval", "text": t} for i, t in enumerate(l.strip() for l in SENT.read_text(encoding="utf-8").splitlines() if l.strip())]
    meta_f = OUT / "meta.json"
    meta = json.loads(meta_f.read_text(encoding="utf-8")) if meta_f.exists() else {"voice": f"{VOICE}-matcha", "rows": rows, "steps": [], "times": {},
                                                                                       "labels": {}, "metrics": {}, "col_label": "{label}"}
    col = "teacher" if a.teacher else str(int(a.col))
    d = OUT / f"s{col.zfill(2)}"; d.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if a.teacher:
        subprocess.run([str(REPO / "voxcpm/.venv/bin/python"), "-c", f"""
import sys, torch, numpy as np, soundfile as sf, librosa
from voxcpm import VoxCPM
tm = VoxCPM.from_pretrained('{REPO}/voxcpm/models/VoxCPM2', load_denoiser=False, device='mps').tts_model
cache = torch.load('{REPO}/voxcpm/voices/{VOICE}.pt', weights_only=False)['cache']
for i, t in enumerate({json.dumps([r['text'] for r in rows], ensure_ascii=False)}):
    torch.manual_seed(7 + i)
    w, _, _ = tm.generate_with_prompt_cache(target_text=t, prompt_cache=cache, inference_timesteps=10, cfg_value=2.0, retry_badcase=True)
    w = w.squeeze(0).float().cpu().numpy(); _, (s, e) = librosa.effects.trim(w, top_db=40); w = w[max(0, s - 3840):e + 3840]
    sf.write('{d}/e%02d.wav' % (i + 1), librosa.resample(w, orig_sr=tm.sample_rate, target_sr=22050), 22050)
"""], check=True)
    else:
        txt = d / "_text.txt"
        txt.write_text("\n".join(mark_english(r["text"]) for r in rows) + "\n", encoding="utf-8")
        tmp = d / "_synth"
        proc = subprocess.run([str(REPO / ".venv-mac/bin/python"), str(REPO / "scripts/synth_samples.py"), "--ckpt", a.ckpt, "--out", str(tmp), "--sentences", str(txt),
                        "--speakers", "20", "--steps", "4", "--temperature", "0.8", "--length-scale", a.length_scale, "--vocoder", a.vocoder, "--device", "cpu",
                        "--style", "8", "--cleaner", "polish_mixed_cleaners", "--tag", "c"], capture_output=True, text=True)
        wavs = sorted(tmp.glob("*.wav"))   # judged by the output: torch on macOS sometimes aborts at interpreter exit (recursive_mutex) after writing everything
        assert len(wavs) == len(rows), f"{len(wavs)} wavs for {len(rows)} sentences in {tmp}: {proc.stderr[-600:]}"
        for r, w in zip(rows, wavs):
            w.rename(d / f"{r['id']}.wav")
        for f in tmp.iterdir():
            f.unlink()
        tmp.rmdir()
    gen_s = time.perf_counter() - t0
    res, agg = metrics(f"s{col.zfill(2)}", rows)
    import soundfile as sf
    for r in rows:
        dur = sf.info(d / f"{r['id']}.wav").duration
        meta["times"][f"{col}/{r['id']}"] = {"ms": round(gen_s * 1000 / len(rows)), "dur": round(dur, 2), **res[r["id"]]}
    if col not in [str(s) for s in meta["steps"]]:
        meta["steps"] = sorted(set(meta["steps"]) | {col}, key=lambda s: (s == "live", s != "teacher", int(s) if s.isdigit() else 0))
    meta["labels"][col] = a.label or ("VoxCPM2 teacher" if a.teacher else f"Matcha {int(col) // 1000 if int(col) % 1000 == 0 else round(int(col) / 1000, 1)}k")
    meta["metrics"][col] = agg
    if meta_f.exists():   # merge into the current file: live synthesis or another evaluation may have written meanwhile
        cur = json.loads(meta_f.read_text(encoding="utf-8"))
        for k in ("times", "labels", "metrics"):
            cur.setdefault(k, {}).update({kk: vv for kk, vv in meta[k].items() if kk.startswith(col + "/") or kk == col})
        cur["steps"] = sorted(set(cur.get("steps", [])) | {col}, key=lambda s: (s == "live", s != "teacher", int(s) if s.isdigit() else 0))
        meta = cur
    meta_f.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{meta['labels'][col]}: UTMOS {agg['utmos']}, WER {agg['wer']}, similarity {agg['sim']}")


if __name__ == "__main__":
    main()
