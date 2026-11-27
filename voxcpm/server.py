#!/usr/bin/env python3
"""
VoxCPM2 worker for the local playground (OpenBMB, Apache-2.0; 2B, 30 languages incl. Polish, 48 kHz). Apple GPU (MPS)
when available, else CPU. The model loads on first use (~15 s, ~9 GB RAM).

  voxcpm/.venv/bin/python voxcpm/server.py --port 8774

POST /generate {"text", "out": "/abs/out.wav", "mode": "design" | "clone" | "voice",
                "description": "A calm man with a warm voice",   # design: a voice from a description
                "style": "slightly faster, cheerful",            # optional steering (every mode)
                "ref_wav": "/abs/ref.wav", "ref_text": "...",     # clone: reference clip (+ transcript = closer copy)
                "voice": "name", "cond": "refcont" | "ref",       # voice: a frozen voice from voxcpm/voices/
                "seed": 123, "trim": true, "cfg": 2.0, "steps": 10}
  -> {"dur": s, "sr": 48000, "ms": generation time, "seed": seed}
POST /freeze {"name", "wav": "/abs/anchor.wav", "text": transcript, "meta": {...}}
  -> voxcpm/voices/<name>.pt (prompt cache: VAE latents of the anchor + its transcript), <name>.wav, <name>.json
GET /health -> {"ok": true}
"""
import argparse
import json
import random
import re
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
VOICES = HERE / "voices"
LOCK = threading.Lock()
MODEL = None
CACHES = {}   # voice name -> (mtime, prompt cache)


def model():
    global MODEL
    if MODEL is None:
        from voxcpm import VoxCPM
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        MODEL = VoxCPM.from_pretrained(str(HERE / "models/VoxCPM2"), load_denoiser=False, device=dev)
    return MODEL


def voice_cache(name, cond):
    f = VOICES / f"{name}.pt"
    if not f.is_file():
        raise ValueError(f"no frozen voice {name!r}")
    if name not in CACHES or CACHES[name][0] != f.stat().st_mtime:
        CACHES[name] = (f.stat().st_mtime, torch.load(f, weights_only=False)["cache"])
    c = CACHES[name][1]
    return c if cond == "refcont" else {"ref_audio_feat": c["ref_audio_feat"], "mode": "reference"}


def trim(wav, sr, pad=0.08):
    """drop leading/trailing silence (continuation mode leaves ~0.9 s in front), keep a short pad"""
    import librosa
    _, (a, b) = librosa.effects.trim(wav, top_db=40, frame_length=2048, hop_length=256)
    p = int(pad * sr)
    return wav[max(0, a - p):min(len(wav), b + p)]


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        self._send(200, {"ok": True}) if self.path == "/health" else self._send(404, {"error": "not found"})

    def do_POST(self):
        try:
            r = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/generate":
                return self._send(200, self.generate(r))
            if self.path == "/freeze":
                return self._send(200, self.freeze(r))
            self._send(404, {"error": "not found"})
        except ValueError as e:
            self._send(400, {"error": str(e)})
        except Exception as e:  # noqa: BLE001
            self._send(500, {"error": f"{type(e).__name__}: {e}"})

    def generate(self, r):
        text = r["text"].strip()
        mode = r.get("mode", "design")
        steer = ", ".join(x for x in [r.get("description", "").strip() if mode == "design" else "", r.get("style", "").strip()] if x)
        seed = int(r["seed"]) if r.get("seed") not in (None, "") else random.randrange(1, 10 ** 6)
        with LOCK:
            tm = model().tts_model
            if mode == "voice":
                cache = voice_cache(r.get("voice", ""), r.get("cond", "refcont"))
            elif mode == "clone":
                if not r.get("ref_wav") or not Path(r["ref_wav"]).is_file():
                    raise ValueError("clone mode needs a reference clip")
                cache = tm.build_prompt_cache(prompt_text=r.get("ref_text") or None, prompt_wav_path=r["ref_wav"] if r.get("ref_text") else None,
                                              reference_wav_path=r["ref_wav"])   # with its transcript the model continues the clip: the closest copy
            else:
                cache = None
            torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
            t0 = time.perf_counter()
            wav, _, _ = tm.generate_with_prompt_cache(target_text=(f"({steer})" if steer else "") + text, prompt_cache=cache,
                                                      inference_timesteps=int(r.get("steps", 10)), cfg_value=float(r.get("cfg", 2.0)), retry_badcase=True)
            ms = round((time.perf_counter() - t0) * 1000)
        sr = tm.sample_rate
        wav = wav.squeeze(0).float().cpu().numpy()
        if r.get("trim", True):
            wav = trim(wav, sr)
        sf.write(r["out"], wav, sr)
        return {"dur": round(len(wav) / sr, 2), "sr": sr, "ms": ms, "seed": seed}

    def freeze(self, r):
        name = r.get("name", "")
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", name):
            raise ValueError("name: 1-40 characters a-z 0-9 _ -")
        if not Path(r.get("wav", "")).is_file() or not r.get("text", "").strip():
            raise ValueError("freeze needs the anchor clip and its transcript")
        VOICES.mkdir(exist_ok=True)
        shutil.copyfile(r["wav"], VOICES / f"{name}.wav")
        with LOCK:
            cache = model().tts_model.build_prompt_cache(prompt_text=r["text"].strip(), prompt_wav_path=str(VOICES / f"{name}.wav"),
                                                         reference_wav_path=str(VOICES / f"{name}.wav"))
        torch.save({"cache": cache, "anchor_text": r["text"].strip(), "anchor_wav": f"{name}.wav"}, VOICES / f"{name}.pt")
        meta = {"name": name, "anchor_text": r["text"].strip(), "created": time.strftime("%Y-%m-%d %H:%M"), **(r.get("meta") or {})}
        (VOICES / f"{name}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        CACHES.pop(name, None)
        return meta


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8774); a = ap.parse_args()
    print(f"VoxCPM2 worker on 127.0.0.1:{a.port} (model loads on first use)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
