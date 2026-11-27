#!/usr/bin/env python3
"""
E85-melody: three rule-free checkers of sentence melody (intonation) for VoxCPM2 takes, compared by ear.
Test set: SENTENCES (statements, yes/no and wh-questions, enumerations, complex sentences, numbers) x VOICES x 6 seeds.
  M1 ref   : distance of the take's pitch contour to 8 real Polish readers (Matcha-TTS-PL-Pretrain ONNX, one reader each,
             neutral style), aligned by MFCC DTW; z-scored log-F0; mean of whole-utterance and last-25 % distance (lower = better)
  M2 vote  : the same distance to the other seeds of the same voice and sentence (lower = more typical)
  M3 llm   : Qwen2.5-Omni-7B asked to rate the intonation 1-5; expected value over the logits of "1".."5" (higher = better)
Steps (each in its own venv):
  voxcpm/.venv/bin/python voxcpm/vq/melody.py gen   --out samples/e85_melody
  python    voxcpm/vq/melody.py ref   --out samples/e85_melody
  python    voxcpm/vq/melody.py score --out samples/e85_melody
  HF_HOME=.venv-vq/hf .venv-vq/bin/python voxcpm/vq/melody.py llm   --out samples/e85_melody
  .venv-vq/bin/python voxcpm/vq/melody.py page --out samples/e85_melody
"""
import argparse
import json
import os
import random
import re
import statistics as st
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MAIN = Path(__file__).resolve().parents[2]  # data and models live in the repo root
SEEDS = 6
SENTENCES = {
    "d1_stmt": "Jutro rano pojedziemy do babci na wieś.",
    "d2_stmt": "Pociąg do Krakowa odjeżdża z peronu trzeciego.",
    "d3_stmt_long": "Kiedy wróciłem do domu, wszyscy już spali, więc po cichu zrobiłem sobie herbatę.",
    "q1_yesno": "Czy masz jutro czas na kawę?",
    "q2_yesno": "Zamknąłeś drzwi na klucz?",
    "q3_yesno_long": "Czy mógłbyś mi pomóc przenieść te pudła do piwnicy po obiedzie?",
    "w1_wh": "Gdzie zostawiłaś klucze od samochodu?",
    "w2_wh": "Dlaczego nikt mi o tym wcześniej nie powiedział?",
    "w3_wh": "Ile kosztuje bilet do Gdańska?",
    "e1_list": "Kupiłam chleb, masło, ser i pomidory.",
    "e2_list": "W ogrodzie rosną róże, tulipany, bratki, a nawet kilka słoneczników.",
    "e3_list": "Na wycieczkę weź kurtkę, czapkę, rękawiczki i coś do picia.",
    "c1_cond": "Jeśli jutro będzie padać, zostaniemy w domu i obejrzymy film.",
    "c2_rel": "Książka, którą mi poleciłeś, okazała się naprawdę świetna.",
    "c3_contrast": "Chciałem zadzwonić, ale niestety rozładował mi się telefon.",
    "c4_alt": "Wolisz pojechać nad morze czy w góry?",
    "n1_num": "Spotkanie zaczyna się o piętnastej trzydzieści w sali numer dwanaście.",
    "n2_date": "Urodziłem się dwudziestego czwartego marca tysiąc dziewięćset dziewięćdziesiątego roku.",
    "x1_excl": "Nie wierzę, wygraliśmy ten mecz!",
    "x2_quote": "Powiedział tylko: „Wrócę jutro”, i wyszedł bez słowa.",
}
VOICES = {  # name -> (kind, path)
    "v2_male_voxcpm_2": ("cache", MAIN / "voxcpm/voices/male_voxcpm_2.pt"),
    "fav_f_scene_06_r4": ("prompt", HERE.parent / "picks/f_scene_06_r4_barista/prompt.pt"),
    "f01x06_a05": ("prompt", HERE.parent / "picks/f01x06_a05_barista_tourguide/prompt.pt"),
    # male Voice Lab picks 17.11 (female_voxcpm_2 recipe, frozen ref+continuation)
    **{f"vlm_{v}": ("cache", HERE.parent / f"picks/voicelab_male/{v}.pt") for v in ("d2_s09", "d3_s10", "d4_s05")},
}
def last_sentence_start(text):
    """char index where the last sentence of a multi-sentence text starts, or -1 for a single sentence"""
    ends = [m.end() for m in re.finditer(r"[.?!…]+[”\"»]?\s+(?=\S)", text.strip())]
    return ends[-1] if ends else -1


def use_set(out):
    """a run dir may carry its own sentence set (sentences.json) and seed count (seeds.txt), e.g. E86 random v2 dataset texts"""
    global SENTENCES, SEEDS
    if (out / "sentences.json").exists():
        SENTENCES = json.loads((out / "sentences.json").read_text(encoding="utf-8"))
    if (out / "seeds.txt").exists():
        SEEDS = int((out / "seeds.txt").read_text())


READERS = range(15)   # all named actors of Matcha-TTS-PL-Pretrain (15+ are anonymous corpus speakers)
TAG = ["Bie", "Fas", "Mas", "Gło", "Sta", "Pro", "Kop", "Krz", "Sew", "Gaw", "Sas", "Pan", "Zar", "Dom", "Maz"]  # first 3 letters of the surname


def gen(out):
    import librosa
    import soundfile as sf
    import torch
    from voxcpm import VoxCPM
    tm = VoxCPM.from_pretrained(str(MAIN / "voxcpm/models/VoxCPM2"), load_denoiser=False,
                                device="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu").tts_model
    only = os.environ.get("MELODY_VOICES")   # comma list: one voice per GPU process
    for v, (kind, p) in VOICES.items():
        if only and v not in only.split(","):
            continue
        d = torch.load(p, weights_only=False)
        cache = d["cache"] if kind == "cache" else {"prompt_text": d["prompt_text"], "audio_feat": d["audio_feat"].float(), "mode": d["mode"]}
        od = out / "takes" / v; od.mkdir(parents=True, exist_ok=True)
        shard = os.environ.get("MELODY_SHARD")   # "i/n": this process takes sentences si % n == i (one process per GPU)
        for si, (sid, text) in enumerate(SENTENCES.items()):
            if shard and si % int(shard.split("/")[1]) != int(shard.split("/")[0]):
                continue
            for j in range(SEEDS):
                f = od / f"{sid}_s{j}.wav"
                if f.exists():
                    continue
                s = 5000 + 100 * si + j
                torch.manual_seed(s); np.random.seed(s); random.seed(s)
                y, _, _ = tm.generate_with_prompt_cache(target_text=text, prompt_cache=cache, inference_timesteps=10, cfg_value=2.0, retry_badcase=True)
                y = y.squeeze(0).float().cpu().numpy()
                _, (a, b) = librosa.effects.trim(y, top_db=40, frame_length=2048, hop_length=256)
                pad = int(0.08 * tm.sample_rate)
                sf.write(f, y[max(0, a - pad):min(len(y), b + pad)], tm.sample_rate)
                print(v, sid, j, flush=True)


def ref(out):
    import onnxruntime as ort
    import soundfile as sf
    os.environ.setdefault("ESPEAK_DATA_PATH", "/opt/homebrew/share/espeak-ng-data")
    os.environ.setdefault("PHONEMIZER_ESPEAK_LIBRARY", "/opt/homebrew/lib/libespeak-ng.dylib")
    sys.path.insert(0, str(REPO / "Matcha-TTS")); sys.path.insert(0, str(REPO / "voxcpm"))
    from english_detect import mark_english
    from matcha.text import text_to_sequence
    from matcha.utils.utils import intersperse
    rd = MAIN / "release/Matcha-TTS-PL/onnx"
    vj = json.loads((rd / "voices.json").read_text())
    sess = ort.InferenceSession(str(rd / "matcha_pl_t4.onnx"))
    neutral = np.array(vj["styles"]["7"]["emb"], np.float32)
    for sid, text in SENTENCES.items():
        od = out / "ref" / sid; od.mkdir(parents=True, exist_ok=True)
        x = np.array(intersperse(text_to_sequence(re.sub(r"\s+\?", "?", mark_english(text)), ["polish_mixed_cleaners"])[0], 0), np.int64)[None]
        cut = last_sentence_start(text)
        xp = (np.array(intersperse(text_to_sequence(re.sub(r"\s+\?", "?", mark_english(text[:cut].strip())), ["polish_mixed_cleaners"])[0], 0), np.int64)[None]
              if cut > 0 else None)
        for i in READERS:
            emb = np.array(vj["speakers"][str(i)]["emb"], np.float32) + neutral
            # p<i>.wav: the same reader on everything before the last sentence; its length marks where the last sentence starts
            for name, xx in (("r", x), ("p", xp)):
                if xx is None or (od / f"{name}{i}.wav").exists():
                    continue
                wav, n = sess.run(None, {"x": xx, "x_lengths": np.array([xx.shape[1]]), "scales": np.array([0.0, 1.0], np.float32), "spk_emb": emb[None]})
                sf.write(od / f"{name}{i}.wav", wav.reshape(-1)[:int(np.array(n).reshape(-1)[0])] if np.ndim(n) else wav.reshape(-1), 22050)
        print("ref", sid, flush=True)


def controls(out):
    """known-bad melodies from reader 0 (Praat PSOLA): orig = resynthesised unchanged (PSOLA artefact control),
    flat = monotone at the median F0, mirror = contour mirrored around the median in semitones (rises become falls)"""
    import parselmouth
    from parselmouth.praat import call
    for sid in SENTENCES:
        od = out / "ctrl" / sid; od.mkdir(parents=True, exist_ok=True)
        snd = parselmouth.Sound(str(out / "ref" / sid / "r0.wav"))
        for kind in ("orig", "flat", "mirror"):
            man = call(snd, "To Manipulation", 0.01, 60, 600)
            tier = call(man, "Extract pitch tier")
            n = call(tier, "Get number of points")
            pts = [(call(tier, "Get time from index", i), call(tier, "Get value at index", i)) for i in range(1, n + 1)]
            med = float(np.median([v for _, v in pts]))
            call(tier, "Remove points between", 0, snd.duration)
            for t, v in pts:
                call(tier, "Add point", t, v if kind == "orig" else med if kind == "flat" else med * med / v)
            call([man, tier], "Replace pitch tier")
            call(man, "Get resynthesis (overlap-add)").save(str(od / f"{kind}.wav"), "WAV")
        print("ctrl", sid, flush=True)


def feats(f):
    """16 kHz MFCC (for alignment) + z-scored log-F0 (NaN when unvoiced), 10 ms hop"""
    import librosa
    import parselmouth
    y, sr = librosa.load(f, sr=16000)
    m = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20, hop_length=160, n_fft=512)[1:]
    m = (m - m.mean(1, keepdims=True)) / (m.std(1, keepdims=True) + 1e-6)
    p = parselmouth.Sound(y, sr).to_pitch_ac(time_step=0.01, pitch_floor=60, pitch_ceiling=600)
    f0 = p.selected_array["frequency"]
    t = p.xs()
    idx = np.clip(np.round(t * 100).astype(int), 0, m.shape[1] - 1)
    lf = np.full(m.shape[1], np.nan)
    v = f0 > 0
    lf[idx[v]] = 12 * np.log2(f0[v])
    ok = ~np.isnan(lf)
    if ok.sum() > 5:
        lf[ok] = (lf[ok] - lf[ok].mean()) / (lf[ok].std() + 1e-6)
    return m, lf


def dist_parts(a, b, cut=None):
    """contour distances of b to the timeline of a (mean |z-F0 diff| on frames voiced in both, after MFCC DTW):
    whole, tail = last 25 % of a; with cut (frame where a's last sentence starts): end / rest = last sentence / everything
    before it, endc = the last sentence with its mean offset removed (shape only), fin = |final slope difference| over the
    last 30 voiced aligned frames (direction of the final rise or fall)"""
    import librosa
    _, wp = librosa.sequence.dtw(X=a[0], Y=b[0], metric="cosine")
    wp = wp[::-1]
    fa, fb = a[1][wp[:, 0]], b[1][wp[:, 1]]
    ok = ~np.isnan(fa) & ~np.isnan(fb)
    nan = float("nan")
    if ok.sum() < 5:
        return dict(whole=nan, tail=nan, end=nan, rest=nan, endc=nan, fin=nan)
    d = fa - fb
    m = lambda sel: float(np.abs(d[sel]).mean()) if sel.sum() >= 3 else nan
    tail = ok & (wp[:, 0] >= 0.75 * a[0].shape[1])
    r = dict(whole=m(ok), tail=m(tail))
    if cut is not None:
        e = ok & (wp[:, 0] >= cut)
        r["end"], r["rest"] = m(e), m(ok & (wp[:, 0] < cut))
        r["endc"] = float(np.abs(d[e] - np.median(d[e])).mean()) if e.sum() >= 3 else nan
    else:
        r["end"], r["rest"], r["endc"] = r["tail"], nan, nan
    k = np.flatnonzero(ok)[-30:]
    r["fin"] = float(abs(np.polyfit(np.arange(len(k)), fa[k], 1)[0] - np.polyfit(np.arange(len(k)), fb[k], 1)[0])) if len(k) >= 10 else nan
    return r


def dist(a, b):
    """E85 melody distance: (whole + last 25 %) / 2"""
    r = dist_parts(a, b)
    return (r["whole"] + (r["tail"] if r["tail"] == r["tail"] else r["whole"])) / 2


def score(out):
    rows = []
    refs = {sid: [feats(out / "ref" / sid / f"r{i}.wav") for i in READERS] for sid in SENTENCES}
    def cut_frame(sid, i):
        f = out / "ref" / sid / f"p{i}.wav"
        if not f.exists():
            return None
        import soundfile as sf
        return int(round(sf.info(str(f)).duration * 100))   # 10 ms frames, the same hop as feats()
    cuts = {sid: [cut_frame(sid, i) for i in READERS] for sid in SENTENCES}
    ref_spread = {sid: float(np.nanmean([dist(r[i], r[j]) for i in range(len(r)) for j in range(len(r)) if i != j])) for sid, r in refs.items()}
    for v in VOICES:
        for sid in SENTENCES:
            if not all((out / "takes" / v / f"{sid}_s{j}.wav").exists() for j in range(SEEDS)):
                continue   # row still generating
            takes = [feats(out / "takes" / v / f"{sid}_s{j}.wav") for j in range(SEEDS)]
            for j, t in enumerate(takes):
                parts = [dist_parts(r, t, cuts[sid][i]) for i, r in enumerate(refs[sid])]
                dr = [(q["whole"] + (q["tail"] if q["tail"] == q["tail"] else q["whole"])) / 2 for q in parts]
                m2 = float(np.nanmean([dist(o, t) for k, o in enumerate(takes) if k != j]))
                rows.append({"id": f"{v}/{sid}_s{j}", "voice": v, "sid": sid, "seed": j, "m1_ref": round(float(np.nanmin(dr)), 4),
                             "nearest": int(np.nanargmin(dr)), "d_ref": [round(x, 3) for x in dr], "m1_mean": round(float(np.nanmean(dr)), 4),
                             "m2_vote": round(m2, 4),
                             "parts": {k: [round(q[k], 3) if q[k] == q[k] else None for q in parts] for k in parts[0]}})
            print("score", v, sid, flush=True)
    for sid in SENTENCES:
        for kind in ("orig", "flat", "mirror"):
            c = feats(out / "ctrl" / sid / f"{kind}.wav")
            dr = [float("nan")] + [dist(r, c) for r in refs[sid][1:]]   # source reader 0 excluded
            rows.append({"id": f"ctrl/{sid}/{kind}", "voice": "ctrl", "sid": sid, "seed": kind, "m1_ref": round(float(np.nanmin(dr)), 4),
                         "nearest": int(np.nanargmin(dr)), "d_ref": [round(x, 3) for x in dr], "m1_mean": round(float(np.nanmean(dr)), 4)})
    with open(out / "melody.jsonl", "w") as fo:
        for r in rows:
            fo.write(json.dumps(r) + "\n")
    (out / "ref_spread.json").write_text(json.dumps(ref_spread, indent=1))


PROMPT = ("You are an expert in Polish phonetics. The audio is a Polish speaker reading this sentence: \"{text}\"\n"
          "Rate ONLY the intonation (sentence melody): does the pitch fall and rise where a native Polish speaker would, e.g. a final "
          "fall in statements, a final rise in yes/no questions, continuation rises before commas and in lists, natural phrasing? "
          "Ignore voice quality and noise. Answer with one digit from 1 (clearly wrong, unnatural melody) to 5 (fully natural).")


PROMPT_AB = ("Both recordings are Polish speakers reading the same sentence: \"{text}\"\n"
             "Which recording has the more natural Polish intonation (sentence melody: final fall or rise, continuation rises before "
             "commas and in lists, natural phrasing)? Ignore voice, timbre and noise. Answer with one letter: A or B.")


def llm(out):
    import librosa
    import torch
    from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration
    name = "Qwen/Qwen2.5-Omni-7B"
    proc = Qwen2_5OmniProcessor.from_pretrained(name)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(name, torch_dtype=torch.bfloat16).to(dev).eval()
    digits = [proc.tokenizer.convert_tokens_to_ids(str(k)) for k in range(1, 6)]
    done = {json.loads(l)["id"] for l in open(out / "llm.jsonl")} if (out / "llm.jsonl").exists() else set()
    files = [(f"{v}/{f.stem}", f, SENTENCES[f.stem.rsplit("_s", 1)[0]]) for v in VOICES for f in sorted((out / "takes" / v).glob("*.wav"))]
    files += [(f"ref/{sid}/r{i}", out / "ref" / sid / f"r{i}.wav", t) for sid, t in SENTENCES.items() for i in READERS]
    files += [(f"ctrl/{sid}/{k}", out / "ctrl" / sid / f"{k}.wav", t) for sid, t in SENTENCES.items() for k in ("orig", "flat", "mirror")]
    with open(out / "llm.jsonl", "a") as fo:
        for i, f, text in files:
            if i in done:
                continue
            conv = [{"role": "system", "content": [{"type": "text", "text": "You are a careful audio annotator."}]},
                    {"role": "user", "content": [{"type": "audio", "audio": str(f)}, {"type": "text", "text": PROMPT.format(text=text)}]}]
            chat = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
            audio = librosa.load(f, sr=16000)[0]
            inp = proc(text=chat, audio=[audio], return_tensors="pt", padding=True).to(dev)
            inp = {k: (x.to(torch.bfloat16) if x.dtype == torch.float32 else x) for k, x in inp.items()}
            with torch.no_grad():
                lg = model(**inp).logits[0, -1].float()
            p = torch.softmax(lg[digits], 0).cpu().numpy()
            fo.write(json.dumps({"id": i, "m3_llm": round(float((p * np.arange(1, 6)).sum()), 4), "p": [round(float(x), 3) for x in p]}) + "\n"); fo.flush()
            print(i, round(float((p * np.arange(1, 6)).sum()), 3), flush=True)
    # pairwise: both orders of every pair of takes in a row (and each control vs its orig) -> win rate = mean P(chosen)
    ab = [proc.tokenizer.convert_tokens_to_ids(x) for x in ("A", "B")]
    done = {json.loads(l)["pair"] for l in open(out / "llm_ab.jsonl")} if (out / "llm_ab.jsonl").exists() else set()
    pairs = []
    for sid in SENTENCES:
        for v in VOICES:
            ids = [f"{v}/{sid}_s{j}" for j in range(SEEDS)]
            pairs += [(a, b, sid) for a in ids for b in ids if a != b]
        c = [f"ctrl/{sid}/{k}" for k in ("orig", "flat", "mirror")]
        pairs += [(a, b, sid) for a in c for b in c if a != b]
    with open(out / "llm_ab.jsonl", "a") as fo:
        for a, b, sid in pairs:
            key = f"{a}|{b}"
            if key in done:
                continue
            fa, fb = out / ("takes" if not a.startswith("ctrl/") else "") / (a + ".wav"), out / ("takes" if not b.startswith("ctrl/") else "") / (b + ".wav")
            conv = [{"role": "system", "content": [{"type": "text", "text": "You are a careful audio annotator."}]},
                    {"role": "user", "content": [{"type": "text", "text": "Recording A:"}, {"type": "audio", "audio": str(fa)},
                                                 {"type": "text", "text": "Recording B:"}, {"type": "audio", "audio": str(fb)},
                                                 {"type": "text", "text": PROMPT_AB.format(text=SENTENCES[sid])}]}]
            chat = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
            inp = proc(text=chat, audio=[librosa.load(fa, sr=16000)[0], librosa.load(fb, sr=16000)[0]], return_tensors="pt", padding=True).to(dev)
            inp = {k: (x.to(torch.bfloat16) if x.dtype == torch.float32 else x) for k, x in inp.items()}
            with torch.no_grad():
                lg = model(**inp).logits[0, -1].float()
            pa = float(torch.softmax(lg[ab], 0)[0])
            fo.write(json.dumps({"pair": key, "a": a, "b": b, "p_a": round(pa, 4)}) + "\n"); fo.flush()


def page(out):
    rows = {r["id"]: r for r in map(json.loads, open(out / "melody.jsonl"))}
    if (out / "llm.jsonl").exists():
        for r in map(json.loads, open(out / "llm.jsonl")):
            rows.setdefault(r["id"], {"id": r["id"]})["m3_abs"] = r["m3_llm"]
    if (out / "llm_ab.jsonl").exists():   # A/B win rate per take: mean P(this one) over both orders against every other take of its row
        win = {}
        for r in map(json.loads, open(out / "llm_ab.jsonl")):
            win.setdefault(r["a"], []).append(r["p_a"]); win.setdefault(r["b"], []).append(1 - r["p_a"])
        for i, w in win.items():
            rows.setdefault(i, {"id": i})["m3_llm"] = float(np.mean(w))
    spread = json.loads((out / "ref_spread.json").read_text())
    NAMES = [x["name"] for _, x in sorted(json.loads((MAIN / "release/Matcha-TTS-PL/onnx/voices.json").read_text())["speakers"].items(), key=lambda kv: int(kv[0]))]
    fmt = lambda x: "—" if x is None or x != x else f"{x:.2f}"
    c = {k: [rows[f"ctrl/{sid}/{k}"]["m1_ref"] for sid in SENTENCES] for k in ("orig", "flat", "mirror")}
    SANITY = (f"rates the mirrored melody worse in {sum(m > o for m, o in zip(c['mirror'], c['orig']))}/20 sentences and the flattened one in "
              f"{sum(f > o for f, o in zip(c['flat'], c['orig']))}/20")
    body = []
    for sid, text in SENTENCES.items():
        refl = " ".join(f"<button data-s='ref/{sid}/r{i}.wav' title='{NAMES[i]}'>{TAG[i]}</button>" for i in READERS)
        near = lambda r: f" <b>{TAG[r['nearest']]}</b>" if "nearest" in r else ""
        body.append(f"<tr class=s><td colspan=3><b>{sid}</b> {text}<div class=n>real readers (Matcha-Pretrain, hover for the name): {refl} · reader-to-reader distance {spread[sid]:.2f} · controls from r0: "
                    + " ".join(f"<button data-s='ctrl/{sid}/{k}.wav'>{k} {fmt(rows.get('ctrl/' + sid + '/' + k, {}).get('m1_ref'))}{near(rows.get('ctrl/' + sid + '/' + k, {}))}</button>" for k in ("orig", "flat", "mirror"))
                    + "</div></td></tr>")
        for v in VOICES:
            ts = [rows.get(f"{v}/{sid}_s{j}", {}) for j in range(SEEDS)]
            best = {}
            for k, sign in (("m1_ref", 1), ("m2_vote", 1), ("m3_llm", -1)):
                vals = [(sign * t[k], j) for j, t in enumerate(ts) if t.get(k) is not None]
                if vals:
                    best[k] = (min(vals)[1], max(vals)[1])
            cells = []
            for j, t in enumerate(ts):
                tags = "".join(f"<i class='{k[:2]} {'b' if best.get(k, (None,))[0] == j else 'w' if best.get(k, (None, None))[1] == j else ''}'></i>" for k in ("m1_ref", "m2_vote", "m3_llm"))
                cells.append(f"<div class=c><button data-s='takes/{v}/{sid}_s{j}.wav'>s{j}</button>{tags}<div class=n>{fmt(t.get('m1_ref'))}{near(t)} · {fmt(t.get('m2_vote'))} · {fmt(t.get('m3_llm'))}</div>"
                             f"<span class=r data-id='{v}/{sid}_s{j}'><a data-v=1>👍</a><a data-v=-1>👎</a></span></div>")
            body.append(f"<tr><td class=v>{v}</td><td>{''.join(cells)}</td></tr>")
    sty = (":root{--bg:#fbfaf8;--fg:#1d1d1b;--mu:#6b6a66;--li:#e4e2dc;--ac:#2f6fdf;--g:#2e8b57;--r:#c0392b}"
           "@media(prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe7;--mu:#9a988f;--li:#2c2b28;--ac:#7aa7ff;--g:#5cc98a;--r:#ef7a6d}}"
           "body{font:13px system-ui;margin:16px;background:var(--bg);color:var(--fg);max-width:1100px}td{padding:5px 6px;border-bottom:1px solid var(--li);vertical-align:top}"
           "tr.s td{padding-top:18px;font-size:14px}.n{color:var(--mu);font-size:11px}.v{color:var(--mu);word-break:break-all;width:110px}table{width:100%;border-collapse:collapse}"
           ".c{display:inline-block;margin:0 8px 6px 0;padding:4px 6px;border:1px solid var(--li);border-radius:6px;min-width:110px}"
           "i{display:inline-block;width:9px;height:9px;border-radius:50%;margin-left:3px;border:1px solid var(--mu)}i.b{background:var(--g);border-color:var(--g)}"
           "i.w{background:var(--r);border-color:var(--r)}.r a{cursor:pointer;opacity:.3;margin-right:4px}.r a.on{opacity:1}"
           "button{font:inherit;margin:1px}button.on{outline:2px solid var(--ac)}")
    js = ("const K='e85_ratings';let R={};try{R=JSON.parse(localStorage.getItem(K)||'{}')}catch(e){}"
          "fetch('/answers/'+K).then(r=>r.json()).then(S=>{const n=Object.keys(R).length;R=Object.assign({},S,R);show();if(Object.keys(R).length>Object.keys(S).length)fetch('/answers/'+K,{method:'POST',body:JSON.stringify(R)})}).catch(()=>{});"
          "function show(){document.querySelectorAll('.r').forEach(s=>s.querySelectorAll('a').forEach(a=>a.classList.toggle('on',R[s.dataset.id]==+a.dataset.v)))}show();"
          "document.addEventListener('click',e=>{const b=e.target.closest('button[data-s]');if(b){document.querySelectorAll('button.on').forEach(x=>x.classList.remove('on'));"
          "b.classList.add('on');const a=document.getElementById('a');a.src=b.dataset.s;a.play();return}"
          "const r=e.target.closest('.r a');if(r){const id=r.parentNode.dataset.id,v=+r.dataset.v;if(R[id]==v)delete R[id];else R[id]=v;"
          "try{localStorage.setItem(K,JSON.stringify(R))}catch(e){}fetch('/answers/'+K,{method:'POST',body:JSON.stringify(R)});show()}"
          "if(e.target.id=='cp'){navigator.clipboard.writeText(JSON.stringify(R));e.target.textContent='copied '+Object.keys(R).length}})")
    (out / "index.html").write_text(
        "<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>Melody Checkers</title>"
        f"<style>{sty}</style><h2>E85: three melody checkers on the same takes</h2><p>20 sentences × 2 voices × 6 seeds. Dots per take: "
        "<b>1</b> reference readers · <b>2</b> seed vote · <b>3</b> audio LLM — <span style='color:var(--g)'>●</span> that method's best take for the row, "
        "<span style='color:var(--r)'>●</span> its worst. Sanity check on known-bad controls (a real reader's clip with its melody flattened or mirrored): "
        f"<b>1</b> {SANITY}; <b>3</b> picks the original over the mirrored one "
        "in only 9/20 (chance), so the LLM judge is shown for completeness only. Numbers under each take: distance to the <b>nearest</b> of the 15 readers, named by the first 3 letters of the surname (lower = better; pitch is z-scored per clip, so only the melody's shape counts, not its range) · distance to the other seeds "
        "(lower = more typical) · LLM A/B win rate against the other seeds (higher = better). Mark takes 👍 / 👎 by ear, then <button id=cp>copy ratings</button> and paste them "
        "to Claude to see which checker agrees with you.</p><table>" + "".join(body) + f"</table><audio id=a></audio><script>{js}</script>", encoding="utf-8")
    print(f"-> {out / 'index.html'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["gen", "ref", "controls", "score", "llm", "page"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    use_set(out)
    globals()[a.step](out)


if __name__ == "__main__":
    main()
