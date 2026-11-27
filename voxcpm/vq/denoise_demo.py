#!/usr/bin/env python3
"""
E80-denoise: how good is VoxCPM2's bundled denoiser (ZipEnhancer, ModelScope iic/speech_zipenhancer_ans_multiloss_16k_base)
on really noisy Polish speech? Source: MINDS-14 pl-PL (PolyAI, CC-BY-4.0), real phone calls to a bank, 8 kHz mu-law.
Each clip is resampled to 16 kHz and written twice: clone/raw/<id>.wav (input) and clone/zip/<id>.wav (denoised, loudness
normalised as VoxCPM does), with the transcript next to it, so score.py rates both (DNSMOS, UTMOS, Whisper CER).
--page: summary table + <dir>/index.html (raw / denoised buttons per call, sorted noisiest first).
--mix <dir2>: the wideband test the model was built for (16 kHz, DNS-Challenge-like): 6 clean Polish sentences (the published
VoxCPM2 voices) + white hiss, pink noise or 5-talker babble at 0 / 10 dB SNR -> <dir2>/clone/{clean,noisy,zip}/<id>.wav, and
SI-SDR of noisy / denoised against the clean signal (<dir2>/sisdr.json).

  MODELSCOPE_CACHE=.venv-vq/modelscope MODELSCOPE_CREDENTIALS_PATH=.venv-vq/modelscope/cred \
  voxcpm/.venv/bin/python voxcpm/vq/denoise_demo.py --src samples/e80_denoise/minds14_raw --dir samples/e80_denoise
"""
import argparse
import json
from pathlib import Path

import librosa
import soundfile as sf


def zip_path():
    """local ZipEnhancer snapshot (offline), else the ModelScope id"""
    p = Path(__file__).resolve().parents[2] / ".venv-vq/modelscope/models/iic--speech_zipenhancer_ans_multiloss_16k_base/snapshots/master"
    return str(p) if p.is_dir() else "iic/speech_zipenhancer_ans_multiloss_16k_base"


def load_zip():
    """ZipEnhancer moved to the Mac GPU: 12 s of audio in 4 s instead of 270 s on CPU (ModelScope only places it on cpu / cuda)"""
    import torch
    from voxcpm.zipenhancer import ZipEnhancer
    z = ZipEnhancer(zip_path())
    if torch.backends.mps.is_available():
        z._pipeline.model.to("mps"); z._pipeline.device = torch.device("mps")
    return z


def page(d, raw="raw"):
    import statistics as st
    sc = {r["id"]: r for r in map(json.loads, open(d / "scores.jsonl"))}
    ids = sorted({i.split("/")[1] for i in sc if i.startswith(f"{raw}/") and f"zip/{i.split('/')[1]}" in sc}, key=lambda i: sc[f"{raw}/{i}"]["dnsmos_bak"])
    keys = ("dnsmos_bak", "dnsmos_sig", "dnsmos_ovrl", "utmos22", "cer")
    print(f"{len(ids)} calls, mean raw -> denoised:")
    for k in keys:
        print(f"  {k:12s} {st.mean(sc[f'{raw}/{i}'][k] for i in ids):.3f} -> {st.mean(sc[f'zip/{i}'][k] for i in ids):.3f}")
    worse = [i for i in ids if sc[f"zip/{i}"]["cer"] > sc[f"{raw}/{i}"]["cer"] + 0.05]
    wide = raw == "noisy"   # --mix test: the clean original is there too
    print(f"  CER worse by > 5 points: {len(worse)} {worse}")
    rows = "".join(
        f"<tr><td>{i}</td><td>" + (f"<button data-s='clone/clean/{i.split('_')[0]}.wav'>clean</button> " if wide else "")
        + f"<button data-s='clone/{raw}/{i}.wav'>noisy</button> <button data-s='clone/zip/{i}.wav'>denoised</button></td>"
        + "".join(f"<td>{sc[f'{raw}/{i}'][k]:.2f} → {sc[f'zip/{i}'][k]:.2f}</td>" for k in keys)
        + f"<td class=t>{(d / 'clone' / raw / f'{i}.txt').read_text(encoding='utf-8')}</td></tr>" for i in (sorted(ids) if wide else ids))
    sty = ("body{font:13px system-ui;margin:16px;background:#fbfaf8;color:#1d1d1b}td,th{padding:4px 6px;border-bottom:1px solid #e4e2dc;"
           "text-align:left;white-space:nowrap}td.t{white-space:normal;min-width:260px}button{font:inherit}@media(prefers-color-scheme:dark)"
           "{body{background:#161615;color:#ecebe7}td,th{border-color:#2c2b28}}")
    (d / "index.html").write_text(
        f"<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>Denoiser Demo</title><style>{sty}</style>"
        + ("<h2>VoxCPM2 denoiser (ZipEnhancer): wideband speech + added noise</h2><p>Clean 16 kHz Polish sentences with white hiss, pink noise or "
           "5-talker babble at 0 / 10 dB SNR (id suffix). Columns: noisy → denoised." if wide else
           "<h2>VoxCPM2 denoiser (ZipEnhancer) on MINDS-14 pl-PL phone calls</h2><p>Real calls to a bank, 8 kHz phone audio upsampled to 16 kHz "
           "(outside the model's training: it wipes some calls to silence). Columns: raw → denoised.") + " BAK = background, SIG = speech, OVRL = overall (DNSMOS, 1–5); "
        "CER = Whisper large-v3 vs the transcript.</p><div style='overflow-x:auto'><table><tr><th>call</th><th></th><th>bak</th><th>sig</th>"
        f"<th>ovrl</th><th>utmos</th><th>cer</th><th>transcript</th></tr>{rows}</table></div><audio id=a></audio><script>document.addEventListener('click',"
        "e=>{const b=e.target.closest('button');if(b){const a=document.getElementById('a');a.src=b.dataset.s;a.play()}})</script>", encoding="utf-8")


def sisdr(ref, est):
    import numpy as np
    n = min(len(ref), len(est)); ref, est = ref[:n] - ref[:n].mean(), est[:n] - est[:n].mean()
    t = ref * (est @ ref) / (ref @ ref + 1e-12)
    return float(10 * np.log10((t @ t) / ((est - t) @ (est - t)) + 1e-12))


def mix(d, z):
    import numpy as np
    root = Path(__file__).resolve().parents[2] / "samples/e77_voice_design/clone"
    clean = [(f"{v[5]}{t[1:3]}", root / f"{v}@cc_x/{t}.wav") for v in ("base_female_voxcpm_2", "base_male_voxcpm_2") for t in ("x02_confirm", "x07_instr", "x12_long")]
    talkers = [librosa.load(f, sr=16000)[0] for f in sorted(root.glob("*@cc_x/x10_fact.wav"))[:5]]
    rng = np.random.default_rng(80)
    out = {}
    for arm in ("clean", "noisy", "zip"):
        (d / "clone" / arm).mkdir(parents=True, exist_ok=True)
    for cid, f in clean:
        y, _ = librosa.load(f, sr=16000)
        sf.write(d / "clone/clean" / f"{cid}.wav", y, 16000)
        (d / "clone/clean" / f"{cid}.txt").write_text(f.with_suffix(".txt").read_text(encoding="utf-8"), encoding="utf-8")
        white = rng.standard_normal(len(y))
        pink = np.fft.irfft(np.fft.rfft(rng.standard_normal(len(y))) / np.sqrt(np.arange(1, len(y) // 2 + 2)), len(y))
        babble = sum(np.resize(t, len(y)) for t in talkers)
        for kind, nz in (("white", white), ("pink", pink), ("babble", babble)):
            for snr in (0, 10):
                g = np.sqrt(np.mean(y ** 2) / np.mean(nz ** 2) / 10 ** (snr / 10))
                x = y + g * nz
                x = x / max(1.0, np.abs(x).max() / 0.99)
                nid = f"{cid}_{kind}{snr}"
                sf.write(d / "clone/noisy" / f"{nid}.wav", x, 16000, subtype="PCM_16")
                z.enhance(str(d / "clone/noisy" / f"{nid}.wav"), output_path=str(d / "clone/zip" / f"{nid}.wav"), normalize_loudness=False)
                for arm in ("noisy", "zip"):
                    (d / "clone" / arm / f"{nid}.txt").write_text(f.with_suffix(".txt").read_text(encoding="utf-8"), encoding="utf-8")
                out[nid] = {"noisy": round(sisdr(y, x), 2), "zip": round(sisdr(y, librosa.load(d / "clone/zip" / f"{nid}.wav", sr=16000)[0]), 2)}
                print(nid, out[nid], flush=True)
    (d / "sisdr.json").write_text(json.dumps(out, indent=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", help="dir with <id>.wav + meta.json [{id, text}]")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--max-dur", type=float, default=60.0, help="skip longer calls (on CPU, ZipEnhancer is ~20x slower than real time)")
    ap.add_argument("--page", action="store_true")
    ap.add_argument("--mix", action="store_true", help="wideband test with added noise into --dir")
    a = ap.parse_args()
    if a.page:
        return page(Path(a.dir), "noisy" if (Path(a.dir) / "clone/noisy").is_dir() else "raw")
    z = load_zip()
    if a.mix:
        return mix(Path(a.dir), z)
    src, d = Path(a.src), Path(a.dir)
    for arm in ("raw", "zip"):
        (d / "clone" / arm).mkdir(parents=True, exist_ok=True)
    for m in json.load(open(src / "meta.json")):
        raw, den = d / "clone/raw" / f"{m['id']}.wav", d / "clone/zip" / f"{m['id']}.wav"
        if den.exists():
            continue
        y, _ = librosa.load(src / f"{m['id']}.wav", sr=16000)
        if len(y) > a.max_dur * 16000:
            continue
        sf.write(raw, y, 16000, subtype="PCM_16")
        z.enhance(str(raw), output_path=str(den))
        for f in (raw, den):
            f.with_suffix(".txt").write_text(m["text"], encoding="utf-8")
        print(m["id"], flush=True)


if __name__ == "__main__":
    main()
