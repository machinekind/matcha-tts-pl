#!/usr/bin/env python3
"""
Stochastic duration predictor, step 3: deterministic vs stochastic durations on the production chain of male_voxcpm_2
(Matcha step 7499, own HiFi-GAN g_02505000, 4 ODE steps, T 0.8, speaker 20, style 8 neutral, tempo 0.8).

Tempo matching: the deterministic path uses ceil(exp(logw)) (≈ +0.5 frame per token), the stochastic path rounds
(paper). To compare durations rather than tempo, the SDP length_scale is calibrated on the cached validation features
so the mean utterance length equals the deterministic one (factor stored in results).

  A  held-out text (N val sentences, never trained on; teacher recordings exist): Whisper large-v3-turbo WER, UTMOS,
     utterance length vs the teacher (ratio and Pearson r), for det and SDP at several temperatures (2 draws each).
  B  12 eval sentences × 5 duration seeds with the decoder seed fixed: utterance-length CV, mean |Δ log d| per token
     between draws, pause (blank tokens next to punctuation) length spread; det with 5 decoder seeds as reference.
     Wavs for listening -> samples/sdp/<voice>/.
  C  every synthesis: alignment sanity (each mel frame on exactly one token, monotonic, sum(durations) == mel length,
     wav length == mel length × 256).

  .venv-mac/bin/python scripts/eval_sdp.py --sdp runs_sdp/male_voxcpm_2/sdp_best.pt --n 80
"""
import argparse
import json
import re
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts")); sys.path.insert(0, str(REPO / "voxcpm"))
import compare_piper_matcha as C  # noqa: E402  (env, Matcha + vocoder imports, torch.load patch)
from eval_ckpt import edit, norm  # noqa: E402
from matcha.models.components.duration_predictors import load_sdp  # noqa: E402

from matcha.text import _symbol_to_id  # noqa: E402

PUNCT = {_symbol_to_id[c] for c in ",.?!;:" if c in _symbol_to_id}
VOICE = "male_voxcpm_2"; SPK, STYLE, LS, STEPS, TEMP = 20, 8, 0.8, 4, 0.8


def check_alignment(o, wav):
    attn = o["attn"][0, 0]; n = int(o["mel_lengths"][0]); a = attn[:, :n]
    ok = bool((a.sum(0) == 1).all())
    tok = a.argmax(0); ok &= bool((tok[1:] >= tok[:-1]).all())
    ok &= abs(float(o["durations"].sum() * o["_ls"]) - n) < 1  # y_length = floor(sum(frames × length_scale))
    ok &= len(wav) == n * 256
    return ok


@torch.no_grad()
def calibrate(sdp, cache, temperatures, seeds=3):
    val = torch.load(cache / "val.pt", weights_only=False)
    det = np.mean([float(torch.ceil(v.exp()).sum()) for v in val["logw_det"]])
    out = {}
    for T in temperatures:
        tot = []
        for s in range(seeds):
            g = torch.Generator().manual_seed(s)
            for h in val["hidden"]:
                h = h.float()[None]; m = torch.ones(1, 1, h.shape[-1])
                tot.append(float(torch.clamp_min(sdp.sample(h, m, temperature=T, generator=g).exp().round(), 1).sum()))
        out[T] = det / np.mean(tot)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sdp", required=True); ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--temps", type=float, nargs="*", default=[0.333, 0.667, 1.0]); ap.add_argument("--draws", type=int, default=2); ap.add_argument("--n-var", type=int, default=12)
    ap.add_argument("--out", default=f"samples/sdp/{VOICE}")
    a = ap.parse_args()
    out = REPO / a.out; out.mkdir(parents=True, exist_ok=True)
    rp = out / "results.json"; res = json.loads(rp.read_text()) if rp.exists() else {}
    torch.set_num_threads(8)
    sdp = load_sdp(REPO / a.sdp)
    sdp.length_factor = 1.0  # tempo match is calibrated below for every temperature instead of the stored factor
    m = C.MatchaTTS.load_from_checkpoint(REPO / f"runs_voices/{VOICE}/matcha/checkpoints/step_step=007499.ckpt", map_location="cpu").eval().attach_sdp(sdp)
    voc = C.load_vocoder("hifigan_univ_v1", str(REPO / f"runs_voices/{VOICE}/hifigan/g_02505000"), "cpu")[0]
    cal = calibrate(sdp, REPO / Path(a.sdp).parent, a.temps)
    res["calibration_length_factor"] = {str(k): round(v, 4) for k, v in cal.items()}; res["sdp"] = a.sdp
    print("calibration", res["calibration_length_factor"], flush=True)
    n_bad_align = [0, 0]

    def synth(text, mode, dec_seed, dur_seed=None, T=0.667):
        x = torch.tensor(C.intersperse(C.text_to_sequence(C.mark_english(text), ["polish_mixed_cleaners"])[0], 0))[None]
        ls = LS if mode == "deterministic" else LS * cal[T]
        torch.manual_seed(dec_seed)
        o = m.synthesise(x, torch.tensor([x.shape[1]]), n_timesteps=STEPS, temperature=TEMP, spks=torch.tensor([SPK]), length_scale=ls,
                         styles=torch.tensor([STYLE]), duration_mode=mode, dur_seed=dur_seed, dur_temperature=T)
        o["_ls"] = ls
        with torch.inference_mode():
            wav = voc(o["mel"]).clamp(-1, 1).squeeze().numpy()
        n_bad_align[0] += int(not check_alignment(o, wav)); n_bad_align[1] += 1
        return wav, o, x

    # ---- B: seed variation on the 12 eval sentences ----
    S = [l.strip() for l in open(REPO / "samples/sentences_fav2_eval.txt", encoding="utf-8") if l.strip()][: a.n_var]
    if "variation" not in res:
        var = {}
        for name, mode, T in [("det", "deterministic", None)] + [(f"sdp_T{T}", "stochastic", T) for T in a.temps]:
            cv, dlog, pause_sd = [], [], []
            for i, s in enumerate(S):
                lens, durs = [], []
                for k in range(5):
                    w, o, x = synth(s, mode, dec_seed=k if mode == "deterministic" else 0, dur_seed=k, T=T or 0.667)
                    lens.append(len(w)); durs.append(o["durations"][0].numpy())
                    if T in (None, 0.667) and k < (1 if mode == "deterministic" else 5):
                        sf.write(out / f"e{i + 1:02d}_{name}_s{k}.wav", w, 22050)
                cv.append(np.std(lens) / np.mean(lens)); D = np.log(np.maximum(np.stack(durs), 1))
                dlog.append(np.mean([np.abs(D[p] - D[q]).mean() for p in range(5) for q in range(p + 1, 5)]))
                ids = x[0].numpy(); pj = [j for j, t in enumerate(ids) if t in PUNCT]
                punct = sorted({k for j in pj for k in (j - 1, j, j + 1) if 0 <= k < len(ids)})  # punctuation + its blanks
                if punct:
                    pause_sd.append(float(np.std(np.stack(durs)[:, punct].sum(1)) * 256 / 22050 * (LS if mode == "deterministic" else LS * cal[T])))
            var[name] = {"utt_len_cv": round(float(np.mean(cv)), 4), "mean_abs_dlog_dur": round(float(np.mean(dlog)), 4),
                         "punct_pause_sd_s": round(float(np.mean(pause_sd)), 4) if pause_sd else None}
            print("variation", name, var[name], flush=True)
        res["variation"] = var; rp.write_text(json.dumps(res, indent=1, ensure_ascii=False))

    # ---- A: held-out text ----
    rows = [l.split("|") for l in (REPO / f"data_v3/matcha_{VOICE}/matcha_val.txt").read_text(encoding="utf-8").splitlines()][: a.n]
    from faster_whisper import WhisperModel
    asr = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8", cpu_threads=8)
    nd = [i for t, i in asr.hf_tokenizer.get_vocab().items() if not t.startswith("<|") and (any(c.isdigit() for c in t) or any(x in t for x in "%$€"))]
    utmos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).eval()
    teacher_len = [sf.info(r[0]).frames / sf.info(r[0]).samplerate for r in rows]
    res.setdefault("heldout", {})
    for name, mode, T, draws in [("det", "deterministic", None, 1)] + [(f"sdp_T{T}", "stochastic", T, a.draws) for T in a.temps]:
        if name in res["heldout"]:
            continue
        we = wn = 0; us, lens, bad = [], [], []
        for i, r in enumerate(rows):
            t = r[2]; L = []
            for d in range(draws):
                w, o, _ = synth(t, mode, dec_seed=i, dur_seed=1000 * d + i, T=T or 0.667)
                y = librosa.resample(w, orig_sr=22050, target_sr=16000); L.append(len(w) / 22050)
                segs, _ = asr.transcribe(y, language="pl", beam_size=1, condition_on_previous_text=False, without_timestamps=True, suppress_tokens=[-1] + nd)
                hyp = " ".join(s.text for s in segs).strip(); ref = re.sub(r"[{}]", "", t)
                e = edit(norm(ref), norm(hyp)); we += e; wn += len(norm(ref))
                if e / max(1, len(norm(ref))) > 0.2:
                    bad.append(f"{ref} => {hyp}")
                with torch.inference_mode():
                    us.append(float(utmos(torch.from_numpy(y)[None], 16000)))
            lens.append(np.mean(L))
        lens = np.array(lens); tl = np.array(teacher_len)
        res["heldout"][name] = {"n_sent": len(rows), "draws": draws, "wer": round(we / max(1, wn), 4), "utmos": round(float(np.mean(us)), 3),
                                "utmos_sd": round(float(np.std(us)), 3), "len_ratio_teacher": round(float(np.mean(lens / tl)), 3),
                                "len_r_teacher": round(float(np.corrcoef(lens, tl)[0, 1]), 4), "sent_wer_over_20pct": len(bad), "examples": bad[:4]}
        print("heldout", name, {k: v for k, v in res["heldout"][name].items() if k != "examples"}, flush=True)
        rp.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    res["alignment_failures"] = f"{n_bad_align[0]}/{n_bad_align[1]}"
    print("alignment failures", res["alignment_failures"], flush=True)
    rp.write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
