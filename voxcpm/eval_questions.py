#!/usr/bin/env python3
"""
Question intonation test: final pitch slope (semitones, last third vs first third of F0 over the last 0.9 s; + = rising)
of 8 questions (4 wh-, 4 yes/no), median over 4 seeds, for the VoxCPM2 teacher and for a Matcha checkpoint — with the
"?" glued to the word and with a space before it ("word ?"), to see whether the space trick is still needed.

  voxcpm/.venv/bin/python voxcpm/eval_questions.py --teacher                       # once: reference slopes
  .venv-mac/bin/python voxcpm/eval_questions.py --ckpt <matcha.ckpt> --vocoder <g_…> --label "v2.1 5k"
Results: samples/questions/results.json (+ printed table).
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "samples/questions"
Q = [("wh", "Zapytacie po co to wszystko?"), ("wh", "Zapytacie, po co to wszystko?"), ("wh", "Po co to wszystko?"), ("wh", "Gdzie położyłeś klucze?"),
     ("yn", "Czy mam włączyć światło w kuchni?"), ("yn", "Masz już plany na weekend?"), ("yn", "Zrobiłeś to?"), ("yn", "Czy to wszystko ma sens?")]
SEEDS = 4
sys.path.insert(0, str(REPO / "scripts"))
from build_mix_v3 import final_slope  # noqa: E402


RES = "results.json"   # male_voxcpm_1; other voices: results_<voice>.json (--voice)


def load():
    f = OUT / RES
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def save(res):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / RES).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


def report(res):
    cols = [k for k in res if k != "teacher"]
    print(f"{'question':36s} {'teacher':>8s} " + " ".join(f"{c[:18]:>18s}" for c in cols))
    for i, (kind, t) in enumerate(Q):
        tv = res.get("teacher", {}).get(str(i), {}).get("glued")
        row = f"{t[:36]:36s} {tv if tv is None else f'{tv:+.1f}':>8} "
        for c in cols:
            g, s = res[c][str(i)]["glued"], res[c][str(i)]["spaced"]
            row += f"{f'{g:+.1f} / {s:+.1f}':>18s} "
        print(row)
    for c in cols:
        agree = {f: sum(np.sign(res[c][str(i)][f]) == np.sign(res["teacher"][str(i)]["glued"]) for i in range(len(Q))) for f in ("glued", "spaced")}
        err = {f: np.mean([abs(res[c][str(i)][f] - res["teacher"][str(i)]["glued"]) for i in range(len(Q))]) for f in ("glued", "spaced")}
        print(f"{c}: same direction as the teacher – glued {agree['glued']}/8, spaced {agree['spaced']}/8; mean |difference| glued {err['glued']:.1f} st, spaced {err['spaced']:.1f} st")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", action="store_true"); ap.add_argument("--ckpt"); ap.add_argument("--vocoder"); ap.add_argument("--label")
    ap.add_argument("--temperature", type=float, default=1.0); ap.add_argument("--length-scale", type=float, default=0.8)
    ap.add_argument("--v1", action="store_true", help="v1 model: synthetic voice 1 blend (readers 2:1, 4:.5, 5:.5), Polish-only cleaner")
    ap.add_argument("--voice", default="male_voxcpm_1")
    a = ap.parse_args()
    global RES
    RES = "results.json" if a.voice == "male_voxcpm_1" else f"results_{a.voice}.json"
    res = load(); tmp = OUT / "_wav"; tmp.mkdir(parents=True, exist_ok=True)
    if a.teacher:
        import librosa, soundfile as sf, torch
        from voxcpm import VoxCPM
        tm = VoxCPM.from_pretrained(str(REPO / "voxcpm/models/VoxCPM2"), load_denoiser=False, device="mps").tts_model
        cache = torch.load(REPO / f"voxcpm/voices/{a.voice}.pt", weights_only=False)["cache"]
        res["teacher"] = {}
        for i, (_, t) in enumerate(Q):
            sl = []
            for s in range(SEEDS):
                torch.manual_seed(100 + s)
                w, _, _ = tm.generate_with_prompt_cache(target_text=t, prompt_cache=cache, inference_timesteps=10, cfg_value=2.0, retry_badcase=True)
                w = w.squeeze(0).float().cpu().numpy(); _, (b, e) = librosa.effects.trim(w, top_db=40)
                f = tmp / f"t{a.voice}{i}_{s}.wav"; sf.write(f, w[b:e], tm.sample_rate); sl.append(final_slope(str(f))[1])
            res["teacher"][str(i)] = {"glued": round(float(np.nanmedian(sl)), 2), "all": [round(x, 1) for x in sl]}
            print("teacher", t, res["teacher"][str(i)], flush=True)
    else:
        os.environ.setdefault("ESPEAK_DATA_PATH", "/opt/homebrew/share/espeak-ng-data")
        os.environ.setdefault("PHONEMIZER_ESPEAK_LIBRARY", "/opt/homebrew/lib/libespeak-ng.dylib")
        sys.path.insert(0, str(REPO / "Matcha-TTS")); sys.path.insert(0, str(REPO / "voxcpm"))
        import soundfile as sf, torch
        from matcha.cli import load_vocoder
        from matcha.models.matcha_tts import MatchaTTS
        from matcha.text import text_to_sequence
        from matcha.utils.utils import intersperse
        from english_detect import mark_english
        _l = torch.load; torch.load = lambda *x, **k: _l(*x, **{**k, "weights_only": False})
        m = MatchaTTS.load_from_checkpoint(a.ckpt, map_location="cpu").eval(); voc, _ = load_vocoder("hifigan_univ_v1", a.vocoder, "cpu")
        spk, cleaner = 20, "polish_mixed_cleaners"
        if a.v1:   # same blend formula as the playgrounds: weighted mean rescaled to the weighted norm, in the last row
            emb = m.spk_emb.weight.detach(); ids = [2, 4, 5]; w = torch.tensor([1.0, 0.5, 0.5]); w = w / w.sum()
            vec = (w[:, None] * emb[ids]).sum(0); vec = vec * ((w * emb[ids].norm(dim=1)).sum() / vec.norm())
            spk = m.n_spks - 1
            with torch.no_grad():
                m.spk_emb.weight[spk] = vec
            cleaner = "polish_cleaners"
        res[a.label] = {}
        for i, (_, t) in enumerate(Q):
            r = {}
            for form, txt in (("glued", t), ("spaced", re.sub(r"\s*\?", " ?", t))):
                sl = []
                for s in range(SEEDS):
                    torch.manual_seed(100 + s)
                    x = torch.tensor(intersperse(text_to_sequence(txt if a.v1 else mark_english(txt), [cleaner])[0], 0))[None]
                    with torch.inference_mode():
                        o = m.synthesise(x, torch.tensor([x.shape[1]]), n_timesteps=4, temperature=a.temperature, spks=torch.tensor([spk]), length_scale=a.length_scale)
                        w = voc(o["mel"]).clamp(-1, 1).squeeze().numpy()
                    f = tmp / f"m{i}_{form}_{s}.wav"; sf.write(f, w, 22050); sl.append(final_slope(str(f))[1])
                r[form] = round(float(np.nanmedian(sl)), 2)
            res[a.label][str(i)] = r
    save(res)
    if "teacher" in res and len(res) > 1:
        report(res)


if __name__ == "__main__":
    main()
