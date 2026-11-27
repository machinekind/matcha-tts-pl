#!/usr/bin/env python3
"""
E90b-ending: how a sentence ends, measured robustly, and the Polish rules it should follow.

Pitch tracking (f0_clean): parselmouth autocorrelation at 10 ms inside a speaker-specific range (known voice range for
our takes; two-pass 0.55x..3x of the median for unknown human speakers), then
  - isolated jumps: runs of <= 3 frames more than 9 semitones off the 9-frame running median are dropped (octave errors)
  - breath / noise after the last word: a final voiced island shorter than 60 ms after a >= 30 ms gap is dropped,
    as is any final island whose median sits more than 15 st away from the utterance median (E90: lu_03 / lu_09 male
    takes read as "+36 st" because a breath after the last word was tracked at 540-590 Hz)
Ending measures (semitones, on the cleaned track):
  end_rel  median level of the last 200 ms of voicing relative to the utterance median
  rise     end level minus the lowest point of the preceding 400 ms (how much the voice goes up at the very end)
Polish rules (qtype from the text of the last sentence / clause):
  yn  yes/no question ("Czy ...?", or a question with no question word): must rise: rise >= 3 st and end_rel >= +1,
      but not overshoot: rise <= 14 st and end_rel <= +10 (E90 cv_00 male: the human rose ~7 st and sounded right, the take
      rose ~20 st and sounded wrong; human yes/no questions in E90 rise up to ~14 st)
  wh  question with a question word (co, kto, gdzie, ile, jak, czemu, ...): may fall or rise moderately, never overshoot:
      rise <= 14 st, end_rel <= +10 (E90b: the listener found a +8 st final rise on lu_02 "...bez biletów?" very natural,
      5 of 8 human wh clips rise; what sounded wrong on cv_00 male was the size of the rise, ~+21 st, not the rise itself)
  st  statement / exclamation: ends low: end_rel <= 0, rise <= 3 st
"""
import re

import numpy as np

WH = r"(co|czego|czemu|czym|kto|kogo|komu|kim|gdzie|kiedy|jak|jaki|jaka|jakie|jakiego|jakim|jakiej|jakich|ile|ilu|dlaczego|czemu|po co|skąd|dokąd|którędy|który|która|które|którego|której|o której|czyj|czyja|czyje)"
RANGES = {"v2_male_voxcpm_2": (55, 330), "fav_f_scene_06_r4": (110, 550), "f01x06_a05": (60, 450),
          **{f"vlm_{v}": (55, 400) for v in ("d2_s09", "d3_s10", "d4_s05")}}
RULES = {"yn": dict(rise=(3, 14), end_rel=(-99, 10)),  # 17.11: end above the sentence level dropped (listener: rises from a low point are fine)
          "wh": dict(rise=(-99, 14), end_rel=(-99, 10)), "st": dict(rise=(-99, 3), end_rel=(-99, 0))}


def qtype(text):
    """yn / wh / st for the last sentence; within it the last clause after a colon (e.g. 'mam pytanie: do ilu lat ...?')"""
    t = text.strip()
    if not t.endswith("?"):
        return "st"
    last = re.split(r"(?<=[.?!:])\s+", t)[-1].lower()
    while True:   # greetings / vocatives / fillers before the question proper ("Dzień dobry, proszę pana, w sobotę o której ...")
        new = re.sub(r"^(a|i|no|to|więc|halo|dzień dobry|dobry wieczór|przepraszam|proszę pana|proszę pani|panie|pani)\b[, ]*", "", last)
        if new == last:
            break
        last = new
    if re.match(r"czy\b", last):
        return "yn"
    first = " ".join(re.findall(r"\w+", last)[:4])
    return "wh" if re.search(r"(^|\s)" + WH + r"\b", first) else "yn"


def f0_clean(f, rng=None):
    import librosa
    import parselmouth
    y, sr = librosa.load(f, sr=16000)
    snd = parselmouth.Sound(y.astype(np.float64), sr)
    if rng is None:
        f0 = snd.to_pitch_ac(time_step=0.01, pitch_floor=60, pitch_ceiling=600).selected_array["frequency"]
        med = np.median(f0[f0 > 0]) if (f0 > 0).any() else 150
        rng = (max(50, 0.55 * med), min(700, 3 * med))
    f0 = snd.to_pitch_ac(time_step=0.01, pitch_floor=rng[0], pitch_ceiling=rng[1]).selected_array["frequency"]
    st = np.where(f0 > 0, 12 * np.log2(np.maximum(f0, 1) / 100), np.nan)
    v = ~np.isnan(st)
    if v.sum() < 10:
        return st
    # isolated octave jumps
    vi = np.where(v)[0]; vals = st[vi]
    rm = np.array([np.median(vals[max(0, k - 4):k + 5]) for k in range(len(vals))])
    off = np.abs(vals - rm) > 9
    k = 0
    while k < len(off):
        if off[k]:
            j = k
            while j < len(off) and off[j]:
                j += 1
            if j - k <= 3:
                st[vi[k:j]] = np.nan
            k = j
        else:
            k += 1
    # trailing islands: short blips or implausible levels after a pause
    med = np.nanmedian(st)
    for _ in range(3):
        vi = np.where(~np.isnan(st))[0]
        if len(vi) < 10:
            break
        gaps = np.where(np.diff(vi) > 3)[0]
        if not len(gaps):
            break
        start = vi[gaps[-1] + 1]; isl = vi[vi >= start]
        if len(isl) < 6 or abs(np.nanmedian(st[isl]) - med) > 15:
            st[isl] = np.nan
        else:
            break
    return st


def ending(st):
    vi = np.where(~np.isnan(st))[0]
    if len(vi) < 20:
        return {"end_rel": None, "rise": None}
    end = np.median(st[vi[-20:]])   # last 200 ms of voicing: a 40 ms flick on the last syllable is not an ending (E90b lu_02)
    win = vi[(vi >= vi[-1] - 60) & (vi < vi[-20])]
    lo = np.min(st[win]) if len(win) else end
    return {"end_rel": round(float(end - np.nanmedian(st)), 2), "rise": round(float(end - lo), 2)}


def verdict(qt, e):
    """(ok, badness): badness 0 inside the rule's band, else semitones outside it"""
    if e["rise"] is None:
        return False, 99.0
    bad = 0.0
    for k, (lo, hi) in RULES[qt].items():
        bad += max(0, lo - e[k]) + max(0, e[k] - hi)
    return bad == 0, round(bad, 2)
