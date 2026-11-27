#!/usr/bin/env python3
"""
E81-swap: timbre of one voice, prosody of another. Listening showed the two come apart (f_scene_12: promising intonation,
broken timbre; f_scene_01: nice timbre, flat). E78 suggests the per-channel mean / std of the continuation latents
(T x 64, 40 ms frames) carry the static part of the voice and the frame trajectory the dynamic part, so: take the prosody
voice P's (denoised) anchor latents, re-normalise them per channel to the timbre voice T's statistics (AdaIN, alpha = how
far), keep P's transcript, and clone 6 of the consistency sentences with the same seeds as clone_check --texts extra
(so <T>@dn_x and <P>@dn_x are the alpha 0 / plain-T references).
-> <dir>/clone/e81_<pair>_a<alpha>/<tid>.wav; --table: WavLM similarity of every clip to T's and P's anchors, UTMOS,
arousal, F0 SD (run with .venv-vq after score.py / expr.py --adv).

  voxcpm/.venv/bin/python voxcpm/vq/swap.py --dir samples/e77_voice_design
  HF_HOME=.venv-vq/hf .venv-vq/bin/python voxcpm/vq/swap.py --dir samples/e77_voice_design --table
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from clone_check import EXTRA_TEXTS, MODELS, denoised  # noqa: E402
from prompts import ANCHOR_TEXT  # noqa: E402

PAIRS = {   # name: (timbre voice T, prosody voice P)
    "f01x12": ("f_scene_01__a2__c3.5__r0__rs2", "f_scene_12__a5__c3.5__r2"),
    "f01x06": ("f_scene_01__a2__c3.5__r0__rs2", "f_scene_06__a5__c2.5__r4"),
    "mbx02": ("base_male_voxcpm_2", "m_scene_02__c2.5__r0"),
    "m09x02": ("m_scene_09__a5__c2.5__r10", "m_scene_02__c2.5__r0"),
}
TEXTS = ("x01_greet", "x03_sorry", "x06_joke", "x09_doubt", "x11_excite", "x12_long")
ALPHAS = (0.5, 1.0)


def src(d, cid):
    return HERE.parent / "voices" / f"{cid[5:]}.wav" if cid.startswith("base_") else d / "wav" / f"{cid}.wav"


def gen(d):
    import soundfile as sf
    import torch
    from voxcpm import VoxCPM
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tm = VoxCPM.from_pretrained(str(MODELS), load_denoiser=False, device=dev).tts_model
    enc = lambda f: tm._encode_wav(str(f), padding_mode="left").detach().reshape(-1, 64)
    for pair, (t, p) in PAIRS.items():
        zt, zp = enc(denoised(d, t, src(d, t))), enc(denoised(d, p, src(d, p)))
        mt, st, mp, sp = zt.mean(0), zt.std(0), zp.mean(0), zp.std(0)
        txt = src(d, p).with_suffix(".txt")   # first-grid (a0) takes have no sidecar: they read ANCHOR_TEXT
        text = txt.read_text(encoding="utf-8").strip() if txt.exists() else ANCHOR_TEXT
        for al in ALPHAS:
            z = (zp - mp) / sp * ((1 - al) * sp + al * st) + (1 - al) * mp + al * mt
            cache = {"prompt_text": text, "audio_feat": z.reshape(-1, 4, 64).float(), "mode": "continuation"}
            od = d / "clone" / f"e81_{pair}_a{al:.1f}"
            od.mkdir(parents=True, exist_ok=True)
            for k, tid in enumerate(EXTRA_TEXTS):
                f = od / f"{tid}.wav"
                if tid not in TEXTS or f.exists():
                    continue
                seed = 3000 + k   # as clone_check --texts extra
                torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
                y, _, _ = tm.generate_with_prompt_cache(target_text=EXTRA_TEXTS[tid], prompt_cache=cache, inference_timesteps=10, cfg_value=2.0,
                                                        retry_badcase=True)
                sf.write(f, y.squeeze(0).float().cpu().numpy(), tm.sample_rate)
                f.with_suffix(".txt").write_text(EXTRA_TEXTS[tid], encoding="utf-8")
            print(f"swap {pair} a{al} done", flush=True)


def table(d):
    import librosa
    import torch
    from transformers import AutoFeatureExtractor, WavLMForXVector
    fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
    m = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").eval()

    def emb(f):
        with torch.no_grad():
            return torch.nn.functional.normalize(m(**fe(librosa.load(f, sr=16000)[0], sampling_rate=16000, return_tensors="pt")).embeddings, dim=-1)[0]
    sc = {r["id"]: r for r in map(json.loads, open(d / "scores.jsonl"))}
    adv = {r["id"]: r for r in map(json.loads, open(d / "expr_adv.jsonl"))} if (d / "expr_adv.jsonl").exists() else {}
    print("pair    arm      sim->T sim->P  utmos  arousal f0sd  bak")
    body = []
    for pair, (t, p) in PAIRS.items():
        et, ep = emb(denoised(d, t, src(d, t))), emb(denoised(d, p, src(d, p)))
        arms = [("T", f"{t}@dn_x"), *[(f"a{al:.1f}", f"e81_{pair}_a{al:.1f}") for al in ALPHAS], ("P", f"{p}@dn_x")]
        for arm, cd in arms:
            fs = [d / "clone" / cd / f"{tid}.wav" for tid in TEXTS]
            if not all(f.exists() for f in fs):
                continue
            e = [emb(f) for f in fs]
            ids = [f"{cd}/{tid}" for tid in TEXTS]
            mean = lambda src_, k: np.mean([src_[i][k] for i in ids if i in src_ and src_[i].get(k) is not None] or [np.nan])
            print(f"{pair:7s} {arm:7s} {np.mean([float(x @ et) for x in e]):.3f}  {np.mean([float(x @ ep) for x in e]):.3f}  "
                  f"{mean(sc, 'utmos22'):.2f}   {mean(adv, 'arousal'):.3f}  {mean(sc, 'f0_sd_st'):.1f}  {mean(sc, 'dnsmos_bak'):.2f}")
            lab = {"T": f"T {t}", "P": f"P {p}"}.get(arm, f"P frames, T statistics α={arm[1:]}")
            body.append(f"<tr class='{'first' if arm == 'T' else ''}'><td>{pair if arm == 'T' else ''}</td><td>{lab}</td><td>{np.mean([float(x @ et) for x in e]):.2f}</td>"
                        f"<td>{np.mean([float(x @ ep) for x in e]):.2f}</td><td>{mean(sc, 'utmos22'):.2f}</td><td>{mean(adv, 'arousal'):.2f}</td><td>"
                        + " ".join(f"<button data-s='clone/{cd}/{tid}.wav'>{tid[:3]}</button>" for tid in TEXTS) + "</td></tr>")
    sty = ("body{font:13px system-ui;margin:16px;background:#fbfaf8;color:#1d1d1b}td,th{padding:4px 6px;border-bottom:1px solid #e4e2dc;text-align:left;"
           "white-space:nowrap}tr.first td{border-top:2px solid #b9b6ad}button{margin:1px;font:inherit}@media(prefers-color-scheme:dark){body{background:#161615;"
           "color:#ecebe7}td,th{border-color:#2c2b28}tr.first td{border-top-color:#55534d}}")
    (d / "swap.html").write_text(
        f"<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>Timbre Prosody Swap</title><style>{sty}</style>"
        "<h2>E81: timbre of T, prosody of P (latent statistics swap)</h2><p>Per pair: T alone, P's anchor frames re-normalised to T's per-channel latent "
        "mean / std (α = 0.5, 1.0), P alone; same 6 sentences and seeds. sim = WavLM speaker similarity to T's / P's anchor.</p><div style='overflow-x:auto'>"
        "<table><tr><th>pair</th><th>arm</th><th>sim T</th><th>sim P</th><th>utmos</th><th>arousal</th><th>clips</th></tr>" + "".join(body) +
        "</table></div><audio id=a></audio><script>document.addEventListener('click',e=>{const b=e.target.closest('button');if(b){const a="
        "document.getElementById('a');a.src=b.dataset.s;a.play()}})</script>", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    (table if a.table else gen)(Path(a.dir))


if __name__ == "__main__":
    main()
