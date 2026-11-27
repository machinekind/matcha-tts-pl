#!/usr/bin/env python3
"""
v4 overnight evaluation (a 2-GPU machine): the production male_voxcpm_2 Matcha vs the v4 model (checkpoint at 7.5k steps
= the production run's length, and the last one), same product settings and the same vocoder (production's own HiFi-GAN
5k): speaker 20, neutral style 8, 4 ODE steps, temperature 0.8, length scale 1.0, polish_mixed_cleaners.
Texts: the 80 held-out conversational screen texts (moss/screen_texts.tsv, not in the training set) + the 12 standard eval
sentences (samples/sentences_fav2_eval.txt). Output: out/eval_v4/male_voxcpm_2/<model>/<id>.wav + manifest.csv, then
evalrepo/screen_eval.py scores it (gate metrics, UTMOS22, UTMOSv2, F0 sd).
  /root/tts-matcha/.venv/bin/python eval_v4.py [--models prod,v4_7.5k,v4_last] [--limit N]
"""
import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

import soundfile as sf

W = Path("/root/tts-matcha"); M = Path("/root/tts-moss")
ap = argparse.ArgumentParser()
ap.add_argument("--models", default="prod,v4_7.5k,v4_last")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--out", type=Path, default=M / "out/eval_v4")
a = ap.parse_args()
sys.path.insert(0, str(W / "tts-pl/voxcpm"))
from english_detect import mark_english  # noqa: E402

rows = [{"id": r["id"], "text": r["text"]} for r in csv.DictReader((W / "prod/screen_texts.tsv").open(encoding="utf-8"), delimiter="\t")]
rows += [{"id": f"ev{i + 1:02d}", "text": t.strip()} for i, t in enumerate(l for l in (W / "prod/sentences_fav2_eval.txt").read_text(encoding="utf-8").splitlines() if l.strip())]
if a.limit:
    rows = rows[:a.limit]
ck = W / "runs/matcha_v4_male_voxcpm_2/checkpoints"
periodic = sorted(ck.glob("step_step=*.ckpt")) if ck.exists() else []
pick = {"prod": W / "prod/matcha_male_voxcpm_2_prod.ckpt",
        "v4_7.5k": next((p for p in periodic if p.name == "step_step=007499.ckpt"), periodic[-1] if periodic else None),
        "v4_last": (ck / "final.ckpt") if (ck / "final.ckpt").exists() else (periodic[-1] if periodic else None)}
vd = a.out / "male_voxcpm_2"; vd.mkdir(parents=True, exist_ok=True)
man = vd / "manifest.csv"
done = {r[1] for r in csv.reader(man.open(encoding="utf-8"), delimiter="|")} if man.exists() else set()
sent = vd / "_sentences.txt"
sent.write_text("\n".join(mark_english(r["text"]) for r in rows) + "\n", encoding="utf-8")
env = dict(os.environ, MATCHA_ROOT=str(W / "Matcha-TTS"), PHONEMIZER_ESPEAK_LIBRARY="/usr/lib/x86_64-linux-gnu/libespeak-ng.so.1",
           ESPEAK_DATA_PATH="/usr/lib/x86_64-linux-gnu/espeak-ng-data")
for name in a.models.split(","):
    if name in done or pick.get(name) is None:
        print(name, "skipped (done or no checkpoint)", flush=True); continue
    tmp = vd / f"_{name}"; tmp.mkdir(exist_ok=True)
    p = subprocess.run([sys.executable, str(W / "tts-pl/scripts/synth_samples.py"), "--ckpt", str(pick[name]), "--out", str(tmp),
                        "--sentences", str(sent), "--speakers", "20", "--steps", "4", "--temperature", "0.8", "--length-scale", "1.0",
                        "--vocoder", str(W / "prod/g_02505000"), "--style", "8", "--cleaner", "polish_mixed_cleaners", "--tag", "c"],
                       capture_output=True, text=True, env=env, cwd=str(W / "Matcha-TTS"))
    wavs = sorted(tmp.glob("c_*.wav"))
    assert len(wavs) == len(rows), f"{name}: {len(wavs)} wavs for {len(rows)} texts\n{p.stderr[-1500:]}"
    (vd / name).mkdir(exist_ok=True)
    with man.open("a", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="|")
        for r, src in zip(rows, wavs):
            dst = vd / name / f"{r['id']}.wav"; src.rename(dst)
            w.writerow([f"{name}/{r['id']}.wav", name, r["text"], "0", f"{sf.info(dst).duration:.2f}"])
    for x in tmp.iterdir():
        x.unlink()
    tmp.rmdir()
    print(name, pick[name].name, "synthesised", len(rows), flush=True)
