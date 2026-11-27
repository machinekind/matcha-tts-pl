#!/usr/bin/env python3
"""
Cards of the v2 release (E79-v4): README.md, ATTRIBUTION.md, LICENSE of release/next_v2/Matcha-TTS-PL-v2 and
release/next_v2/Matcha-TTS-PL-Edge-v2 (+ <voice>/samples/texts.txt), after moss/build_model_v2.py, moss/build_edge_v4.py
--release, moss/build_dataset_v2.py (its ATTRIBUTION.md is the training-data part) and moss/metrics_v2.py
(release/next_v2/_metrics_v2.json). Reference numbers of v1: release/_lite_metrics.json (Matcha-TTS-PL as released),
release/_edge_metrics.json (Matcha-TTS-PL-Edge). Voices without a build are left out.
  .venv-mac/bin/python moss/write_v2_cards.py
"""
import json
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
NV = REPO / "release/next_v2"; MODEL = NV / "Matcha-TTS-PL-v2"; EDGE = NV / "Matcha-TTS-PL-Edge-v2"; DATA = NV / "polish-synthetic-speech-voxcpm2-v2"
OLD_MODEL = REPO / "release/Matcha-TTS-PL-v2"; OLD_EDGE = REPO / "release/Matcha-TTS-PL-Edge"
HF = "https://huggingface.co/"
FAMILY = (f"[Matcha-TTS-PL-v2]({HF}machinekind/Matcha-TTS-PL-v2) · [Matcha-TTS-PL-Edge-v2]({HF}machinekind/Matcha-TTS-PL-Edge-v2) · "
          f"[dataset v2]({HF}datasets/machinekind/polish-synthetic-speech-voxcpm2-v2) · [demo Space]({HF}spaces/machinekind/matcha-tts-pl-v2) · "
          f"base: [Matcha-TTS-PL-Pretrain]({HF}machinekind/Matcha-TTS-PL-Pretrain) · previous version: [Matcha-TTS-PL]({HF}machinekind/Matcha-TTS-PL)")
S = [l.strip() for l in open(REPO / "samples/sentences_fav2_eval.txt", encoding="utf-8") if l.strip()]
# E79-v4: 92 held-out conversational texts, product chain (speaker 20, style 8, 4 ODE steps, T 0.8, length scale 1.0, production's HiFi-GAN)
HELDOUT = {"male_voxcpm_2": [("Matcha-TTS-PL (v1)", "92 %", "0.5 %", "3.59", "2.87", "0.857", "18.1", "0.114"),
                             ("v2, deterministic durations", "91 %", "0.7 %", "3.63", "2.89", "0.855", "18.3", "0.104"),
                             ("**v2, stochastic durations**", "92 %", "1.0 %", "**3.66**", "**3.00**", "**0.860**", "**19.2**", "0.115")]}


def dur_check(keys):
    f = NV / "_utmos_durations.json"
    if not f.exists():
        return ""
    out = []
    for v, r in json.loads(f.read_text()).items():
        out.append(f"`{v}`: " + ", ".join(f"{lab} {r[k + '_stoch']['utmos']:.2f} stochastic vs {r[k + '_det']['utmos']:.2f} deterministic" for lab, k in keys if k + "_stoch" in r))
    n = next(iter(json.loads(f.read_text()).values()))
    n = next(iter(n.values()))["n"]
    return (f"Stochastic vs deterministic durations on more text (the 92 held-out conversational texts × 3 seeds = {n} clips, UTMOS22, "
            "standard error ≈ 0.02): " + "; ".join(out) + ". Equal in UTMOS; what changes is the rhythm.")


def m3(d):
    return f"{d['utmos']:.2f} / {d['wer'] * 100:.1f} % / {d['sim']:.3f}"


def model_card(voices, met, v1):
    idx = {x["id"]: x for x in json.loads((MODEL / "onnx/voices_index.json").read_text(encoding="utf-8"))["voices"]}
    vt = "\n".join(f"| `{v}` | {idx[v]['gender']} | {m3(met[v]['model_sdp_t4'])} | {m3(met[v]['model_det_t4'])} | {m3(v1[v]['released_t4'])} | {idx[v]['description']} |"
                   for v in voices if "model_sdp_t4" in met.get(v, {}))
    ho = "\n\n".join(f"`{v}`, 92 held-out conversational texts (E79), same chain for all three:\n\n"
                     "| model | quality gate pass | CER | UTMOS22 | UTMOSv2 | similarity | pitch range (st) | tempo variation (CV) |\n|---|---|---|---|---|---|---|---|\n"
                     + "\n".join("| " + " | ".join(r) + " |" for r in rows) for v, rows in HELDOUT.items() if v in voices)
    ft = "\n".join(f"| `onnx/{v}/matcha_pl_sdp_t4.onnx`, `matcha_pl_sdp_t2.onnx` (stochastic), `matcha_pl_t4.onnx`, `matcha_pl_t2.onnx` "
                   f"(deterministic), `voices.json` | `model/matcha_pl_v2_{v}.ckpt`, `model/sdp_v2_{v}.pt` | `vocoder/{v}/generator` |" for v in voices)
    old = (OLD_MODEL / "README.md").read_text(encoding="utf-8")
    front = old[old.index("Text front end:"):old.index("## Training")].strip()
    return f"""---
language: pl
license: cc-by-sa-4.0
library_name: matcha-tts
pipeline_tag: text-to-speech
base_model: machinekind/Matcha-TTS-PL-Pretrain
datasets: [machinekind/polish-synthetic-speech-voxcpm2-v2]
tags: [tts, polish, matcha-tts, flow-matching, hifigan, distillation, voxcpm2, code-switching, robot, onnx, conversational, stochastic-duration]
---

# Matcha-TTS-PL v2 — conversational Polish, stochastic durations

Small, fast, non-autoregressive Polish TTS (Matcha-TTS, 20.9 M parameters + HiFi-GAN; real-time on a small GPU or in a
browser) **distilled from VoxCPM2**, a 2B-parameter TTS, for a humanoid robot. One model per synthetic voice, each with its
own fine-tuned vocoder. English words inside Polish sentences are read in English.

**New in v2** (compared with [Matcha-TTS-PL]({HF}machinekind/Matcha-TTS-PL)):
- **Conversational training data** — [polish-synthetic-speech-voxcpm2-v2]({HF}datasets/machinekind/polish-synthetic-speech-voxcpm2-v2):
  what a robot says to a person (reactions, questions, short and long turns in 8 everyday themes) instead of mostly
  informative multi-sentence passages; VoxCPM2 at classifier-free guidance 2.5.
- **Stochastic durations** (default): a flow-matching duration predictor (10 Euler steps, in the ONNX graph) draws the
  rhythm of each utterance, instead of Matcha's deterministic predictor, which averages timing into a regular,
  metronome-like rhythm. Mean tempo is calibrated to equal the deterministic one; both are shipped.
- 20 000 training steps (v1: 7 500) and a vocoder fine-tuned on this model's mels; mel statistics of the training data in the
  checkpoint (v1 kept the warm start's, ~15 dB too quiet, compensated by its vocoder).

**Family:** {FAMILY}

| voice | gender | v2, stochastic durations: UTMOS ↑ / WER ↓ / similarity ↑ | v2, deterministic | v1 (Matcha-TTS-PL) | designed from the description |
|---|---|---|---|---|---|
{vt}

12 held-out sentences (`samples/<voice>/`), ONNX full chain, 4 ODE steps, temperature 0.8, tempo 0.8, neutral style, Mac
CPU; UTMOS22, Whisper large-v3-turbo letter error rate, Resemblyzer similarity to the voice's anchor. These move by about
±0.1 between runs (the model samples noise); on 12 sentences the versions are close.
{dur_check([("full chain, 4 steps", "model_t4")])}

{ho}

Gate = the dataset's quality gate (Whisper text match, UTMOS, similarity, tempo, pitch). Pitch range and tempo variation
across utterances are where stochastic durations differ most; in our listening they give a less regular, more spoken rhythm.

The voices are synthetic — designed from a text description with VoxCPM2 (OpenBMB, Apache-2.0) and frozen as prompt
caches; not recordings or clones of real people. Try them in the browser:
[spaces/machinekind/matcha-tts-pl-v2]({HF}spaces/machinekind/matcha-tts-pl-v2). For CPUs (Raspberry Pi / Jetson class),
int8 and streaming: [Matcha-TTS-PL-Edge-v2]({HF}machinekind/Matcha-TTS-PL-Edge-v2).

## Files

| browser / ONNX (acoustic model + vocoder in one graph, 4 / 2 ODE steps) | PyTorch: Matcha checkpoint (speaker 20), duration predictor | HiFi-GAN generator |
|---|---|---|
{ft}

`onnx/voices_index.json` lists the voices with their paths and defaults.

- Stochastic graphs (`matcha_pl_sdp_t*.onnx`): inputs `x` (phoneme ids, int64 [1, T]), `x_lengths`,
  `scales = [temperature, length_scale, dur_temperature]`, `spk_emb` (float32 [1, 64]: `speakers["0"].emb` + a style
  embedding from the voice's `voices.json`), `z_dur` (float32 [1, 1, T], standard normal: one draw per phoneme, the
  rhythm's randomness; fix it to repeat a rendering); outputs `wav` (22.05 kHz), `wav_lengths`. Defaults in `voices.json`:
  temperature 0.8, length_scale 0.8, dur_temperature 0.667.
- Deterministic graphs (`matcha_pl_t*.onnx`): the interface of Matcha-TTS-PL — `x`, `x_lengths`, `scales = [temperature, length_scale]`, `spk_emb`.

| path | what |
|---|---|
| `english/` | English detection and the mixed phonemizer (Python and browser), see below |
| `samples/<voice>/` | the 12 held-out sentences (stochastic, 4 steps, defaults) and the VoxCPM2 teacher reading them |
| `data/` | style token map, speaker map |
| `ATTRIBUTION.md` | every text source of the training data, the vocoder's origin and the base model's data |

## Quick start (ONNX, Python)

```python
import re, sys, json, numpy as np, onnxruntime as ort, soundfile as sf
sys.path.append("english")                          # english_detect.py + english_words.txt (optional fallback: pip install wordfreq)
from english_detect import mark_english
from matcha.text import text_to_sequence            # Matcha-TTS with the tts-pl cleaners: paste english/polish_cleaners.py and
from matcha.utils.utils import intersperse          # english/polish_mixed_cleaners.py into matcha/text/cleaners.py
text = mark_english("Po meetingu wyślę ci feedback na maila? A w weekend zrobię update.")
text = re.sub(r"\\s+\\?", "?", text)                # keep '?' glued to the word, as in the training text
ids = np.array(intersperse(text_to_sequence(text, ["polish_mixed_cleaners"])[0], 0), np.int64)
v = "male_voxcpm_2"
vj = json.load(open(f"onnx/{{v}}/voices.json"))
spk = np.array(vj["speakers"]["0"]["emb"], np.float32) + np.array(vj["styles"]["8"]["emb"], np.float32)   # 8 = neutral style
sess = ort.InferenceSession(f"onnx/{{v}}/matcha_pl_sdp_t4.onnx")
z_dur = np.random.default_rng().standard_normal((1, 1, ids.size)).astype(np.float32)   # a new rhythm on every call
wav, n = sess.run(None, {{"x": ids[None], "x_lengths": np.array([ids.size]), "spk_emb": spk[None], "z_dur": z_dur,
                         "scales": np.array([0.8, 0.8, 0.667], np.float32)}})   # temperature, tempo (length_scale), dur_temperature
sf.write("out.wav", wav[0, :n[0]], 22050)
```

PyTorch (Matcha-TTS code of the tts-pl project, with the duration predictor): load `model/matcha_pl_v2_<voice>.ckpt`,
`attach_sdp(load_sdp("model/sdp_v2_<voice>.pt"))`, then `synthesise(..., spks=torch.tensor([20]), styles=torch.tensor([8]),
duration_mode="stochastic")`; vocoder `vocoder/<voice>/generator` (HiFi-GAN v1 config `vocoder/<voice>/config.json`).

{front}

## Training

- Base: [Matcha-TTS-PL-Pretrain]({HF}machinekind/Matcha-TTS-PL-Pretrain), the voice's speaker row initialised from the
  closest real reader; 18 style tokens, the same phoneme table.
- Data: [polish-synthetic-speech-voxcpm2-v2]({HF}datasets/machinekind/polish-synthetic-speech-voxcpm2-v2) — about 9 800
  clips (≈ 11 h) per voice, generated by VoxCPM2 with each frozen voice (anchor + continuation, 10 diffusion steps,
  guidance 2.5), every clip gated by Whisper (text match), UTMOS ≥ 3.2, speaker similarity ≥ 0.80, tempo and pitch, up to
  3 takes per sentence.
- Matcha fine-tune per voice: 20 000 steps, effective batch 64, lr 5e-5, bf16, 2 × RTX 3090 (≈ 1.7 h).
- Stochastic duration predictor: an optimal-transport conditional flow-matching model on the frozen encoder's features,
  trained 20 000 steps on the voice's monotonic-alignment durations; sampled with 10 Euler steps, durations rounded;
  length factor calibrated so the mean utterance length equals the deterministic predictor's (in `voices.json`).
- Vocoder per voice: HiFi-GAN universal v1 fine-tuned on teacher-forced mels of the voice's final Matcha checkpoint for
  all its training clips, paired with the VoxCPM2 audio, 12 500 steps, lr 2e-5.

## Limitations

- One voice per model (no blending). Questions: the model follows the teacher's intonation, which rises on only part of
  the yes/no questions.
- English detection uses a curated list (≈ 1 900 words and brands, Polish lookalikes excluded); an unlisted English
  word is read the Polish way unless you put it in braces.
- Synthetic voices: label generated speech as synthetic; don't present the voices as real people.

## Licence

CC BY-SA 4.0 (training data includes CC BY-SA texts; the base model is CC BY-SA 4.0). VoxCPM2 is Apache-2.0; HiFi-GAN
universal v1 (MIT); espeak-ng (runtime phonemizer) is GPL-3.0. See `ATTRIBUTION.md`.
"""


def edge_card(voices, met, e1):
    old = (OLD_EDGE / "README.md").read_text(encoding="utf-8")
    stream = old[old.index("## Streaming"):old.index("## Quality")].strip()
    stream = stream.replace("Wall clock of `tts.py` on an NVIDIA DGX Spark", "Measured with the graphs of Matcha-TTS-PL-Edge (same architecture; the stochastic-duration encoder of v2 adds 1–6 ms per "
                            "sentence on a Mac CPU). Wall clock of `tts.py` on an NVIDIA DGX Spark")
    rows = [("int8_t2_stream", "int8 · 2 steps · streamed (default)"), ("int8_t2_whole", "int8 · 2 steps · whole sentence"), ("fp32_t2_stream", "fp32 · 2 steps · streamed"),
            ("fp32_t2_whole", "fp32 · 2 steps · whole sentence"), ("fp32_t4_whole", "fp32 · 4 steps · whole sentence"),
            ("int8_t2_stream_det", "int8 · 2 steps · streamed, *deterministic durations*")]
    have = [v for v in voices if all(k in met.get(v, {}) for k, _ in rows)]
    q = "\n".join(f"| {lab} | " + " | ".join(m3(met[v][k]) for v in have) + " |" for k, lab in rows)
    q += "\n| *Matcha-TTS-PL-Edge (v1), int8 · 2 steps · streamed* | " + " | ".join(m3(e1[v]["int8_t2_stream"]) for v in have) + " |"
    hv = " | ".join(f"`{v}`" for v in have)
    return f"""---
language: pl
license: cc-by-sa-4.0
library_name: onnx
pipeline_tag: text-to-speech
base_model: machinekind/Matcha-TTS-PL-v2
tags: [tts, text-to-speech, polish, matcha-tts, flow-matching, hifigan, onnx, onnxruntime, cpu, edge, raspberry-pi, jetson, int8, quantized, streaming, low-latency, voxcpm2, conversational, stochastic-duration]
datasets: [machinekind/polish-synthetic-speech-voxcpm2-v2]
---

# Matcha-TTS-PL-Edge-v2 — Polish TTS for CPUs: fp32 · int8 · streaming · stochastic durations

The voices of [Matcha-TTS-PL-v2]({HF}machinekind/Matcha-TTS-PL-v2) for Raspberry Pi / Jetson-class CPUs, in one repo:
**fp32 and pre-quantised int8** ONNX graphs, a **15× smaller vocoder**, **streaming** (first audio in ~80 ms on one Pi-class
core) and **stochastic durations** (a flow-matching duration predictor for a natural, less regular rhythm; default, the
deterministic encoder is included). One inference file (`tts.py`, onnxruntime + numpy) does whole sentences and streaming.

Voices: {", ".join(f"`{v}`" for v in voices)} (synthetic, designed with VoxCPM2 from a text description — not recordings or
clones of real people), trained on conversational Polish
([polish-synthetic-speech-voxcpm2-v2]({HF}datasets/machinekind/polish-synthetic-speech-voxcpm2-v2)), with English words
read in English ("Po meetingu wyślę ci feedback").

**Family:** {FAMILY.replace("previous version: [Matcha-TTS-PL]", "previous version: [Matcha-TTS-PL-Edge](" + HF + "machinekind/Matcha-TTS-PL-Edge) / [Matcha-TTS-PL]")}

## Pick your files

| you want | precision · steps · mode | files of a voice (`<voice>/`) |
|---|---|---|
| a robot / Raspberry Pi 5 / Jetson: lowest latency | **int8 · 2 · streamed** (the default) | `encoder_sdp_int8.onnx`, `decoder_t2_int8.onnx`, `vocoder_fp16.onnx`, `voices.json` |
| a desktop / server CPU: best quality | fp32 · 4 · whole or streamed | `encoder_sdp.onnx`, `decoder_t4.onnx`, `vocoder.onnx`, `voices.json` |
| deterministic durations (as Matcha-TTS-PL-Edge) | any | `encoder_int8.onnx` / `encoder.onnx` instead of `encoder_sdp*` |
| fine-tuning, PyTorch | — | `pytorch/` (Matcha checkpoint, duration predictor, HiFi-GAN V2 generator) |

Plus, at the root: `tts.py`, `frontend/`, `requirements.txt`. Download only what you need:

```bash
hf download machinekind/Matcha-TTS-PL-Edge-v2 --include "tts.py" "requirements.txt" "frontend/*" \\
    "male_voxcpm_2/voices.json" "male_voxcpm_2/*_int8.onnx" "male_voxcpm_2/vocoder_fp16.onnx" --local-dir Matcha-TTS-PL-Edge-v2
```

## Quick start

```bash
pip install -r requirements.txt        # onnxruntime, numpy, phonemizer, wordfreq (+ sounddevice for --play)
brew install espeak-ng                 # or: sudo apt install espeak-ng   (the phonemizer's backend)
python tts.py "Dzień dobry! W czym mogę dziś pomóc?" -o out.wav          # int8, 2 steps, streamed, stochastic durations
python tts.py "Dzień dobry! W czym mogę dziś pomóc?" --play              # hear it while it is generated
python tts.py "…" --precision fp32 --steps 4 --no-stream -o best.wav     # best quality
python tts.py "…" --durations deterministic                              # Matcha's own duration predictor (same rhythm every time)
```

```python
from tts import EdgeTTS
tts = EdgeTTS(voice="male_voxcpm_2", precision="int8", steps=2)    # durations="stochastic" (voices.json default) or "deterministic"
tts.warmup()                                   # once at start-up: loads the phonemizer and runs every graph
for audio in tts.stream("Dzień dobry! Mam dla ciebie kilka informacji na dziś."):
    play(audio)                                # float32 pieces, 22 050 Hz mono
wav = tts.synthesize("Dzień dobry!", stream=False, seed=1)   # a fixed seed repeats the rhythm and the decoder noise
```

## Stochastic durations

Matcha's duration predictor gives every phoneme its average length, so the rhythm is regular and the same on every call.
`encoder_sdp*.onnx` replaces it with a flow-matching duration model trained on the voice's real (monotonic-alignment)
durations: 10 Euler steps from a noise vector `z_dur` (one standard-normal value per phoneme, drawn by `tts.py`) give the
log durations, which are rounded to frames. The spread is `dur_temperature` (0.667; `--dur-temperature`), and a length
factor calibrated on the validation set (in `voices.json` under `"durations"`) keeps the mean tempo equal to the
deterministic encoder's. It costs 1–6 ms per sentence on top of the encoder (Mac CPU, int8) and changes nothing else in
the pipeline: the decoder, vocoder and streaming are the same.

{stream}

## Quality

UTMOS ↑ / Whisper WER ↓ / speaker similarity ↑ on 12 held-out sentences (temperature 0.8, tempo 0.8, neutral style, Mac CPU):

| setting | {hv} |
|---|{"---|" * len(have)}
{q}

UTMOS and similarity move by ±0.1 between runs (the model samples noise); streamed and whole-sentence synthesis are equal
within that. {dur_check([("int8 · 2 steps · streamed", "edge_int8"), ("fp32 · 2 steps · streamed", "edge_fp32")])}
On 92 held-out conversational texts (`male_voxcpm_2`) the v2 acoustic model with stochastic durations scored
best of v1, v2 deterministic and v2 stochastic (see the [Matcha-TTS-PL-v2 card]({HF}machinekind/Matcha-TTS-PL-v2)).

## What is different from Matcha-TTS-PL-v2

1. **Small vocoder.** HiFi-GAN V2 (0.93 M parameters instead of 13.9 M; ~1.7 instead of ~26.5 GMAC per second of audio), the
   generator config of the official [jik876/hifi-gan](https://github.com/jik876/hifi-gan) V2, started from its VCTK checkpoint,
   fine-tuned per voice for Matcha-TTS-PL-Edge and then again on the v2 model's mels and the voice's v2 recordings.
2. **Graphs split for streaming**: text encoder + durations, decoder (any length: the whole mel or a chunk), vocoder. Run on the
   whole mel they give the same output as one graph, at the same speed.
3. **int8**: static QDQ quantisation (per-channel weights, activations calibrated on 40 sentences of the voice) of the encoders
   and decoders; the vocoder is fp16 in the int8 setting (a fully int8 vocoder was ~0.3 UTMOS worse).
4. **Faster graphs**: Mish computed with exponentials instead of ONNX Runtime's slow `Softplus` kernel; in the int8 decoders every
   ODE step reads the same per-channel int8 weights.

## Files

- `<voice>/encoder_sdp.onnx`, `encoder_sdp_int8.onnx` — `x` [1,T] int64, `x_lengths`, `scales` [temperature, length scale,
  dur_temperature], `spk_emb`, `z_dur` [1,1,T] (standard normal) → `mu` [1,80,F] (normalised mel prior), `mel_lengths`
- `<voice>/encoder.onnx`, `encoder_int8.onnx` — the same with the deterministic duration predictor: `x`, `x_lengths`,
  `scales` [temperature, length scale], `spk_emb` → `mu`, `mel_lengths`
- `<voice>/decoder_t2.onnx`, `decoder_t4.onnx` (+ `_int8`) — `mu`, `mask` [1,1,L], `z` (noise) [1,80,L], `spk_emb`, `temperature` →
  `mel` [1,80,L]; L a multiple of 4, padded frames masked; 2 or 4 ODE steps
- `<voice>/vocoder.onnx`, `vocoder_fp16.onnx` — `mel` [1,80,F] → 22.05 kHz waveform
- `<voice>/voices.json` — speaker vector, style vectors (8 = neutral), defaults, graph names, durations, streaming defaults; `voices_index.json`
- `<voice>/pytorch/` — Matcha checkpoint (mel statistics of the training data), `sdp_v2.pt` (duration predictor), HiFi-GAN V2 generator + config
- `<voice>/samples/eNN.wav` — the 12 evaluation sentences, default setting (`texts.txt`)
- `tts.py` — inference (whole / streamed, fp32 / int8, stochastic / deterministic durations, CLI and `EdgeTTS` class);
  `frontend/` — text → phoneme ids: Polish espeak-ng phonemisation with English words (curated list + rules,
  `english_detect.py`) read by espeak-ng en-us; you can also mark English words yourself: `"Wrzuć to na {{Slack}}a."`

## Licence and attribution

CC BY-SA 4.0 (`LICENSE`), like Matcha-TTS-PL-v2 and its training data. The vocoder starts from the HiFi-GAN V2 VCTK checkpoint by
Jungil Kong et al. (code and weights MIT), trained on the VCTK corpus (CC BY 4.0, University of Edinburgh, CSTR).
`frontend/text.py` contains the text cleaners and symbol table of Matcha-TTS (MIT, Shivam Mehta et al.) with our Polish additions.
espeak-ng (the runtime phonemiser, installed separately) is GPL-3.0. Full credits, including every source text of the training
data: `ATTRIBUTION.md`.
"""


def attribution(kind):
    data = (DATA / "ATTRIBUTION.md").read_text(encoding="utf-8")
    data = data.replace("# Attribution and licences", "## Training data (machinekind/polish-synthetic-speech-voxcpm2-v2, all voices)", 1)
    base = (OLD_MODEL / "ATTRIBUTION.md").read_text(encoding="utf-8")
    base = base[base.index("## Base model (Matcha-TTS-PL-Pretrain)"):]
    old_ds = (f"The vocoder fine-tunes also used the first dataset, [machinekind/polish-synthetic-speech-voxcpm2]({HF}datasets/machinekind/polish-synthetic-speech-voxcpm2) "
              "(CC BY-SA 4.0, the same voices; its text credits are in that dataset's ATTRIBUTION.md)")
    if kind == "model":
        head = ("# Attribution — Matcha-TTS-PL-v2\n\nEvery voice was fine-tuned from Matcha-TTS-PL-Pretrain on its own recordings of the v2 texts "
                "(dataset below, one subset per voice). Both are credited.\n\n## Vocoder: HiFi-GAN v1 (fine-tuned per voice)\n\n"
                "- Initial weights: the universal HiFi-GAN v1 checkpoint `g_02500000` of J. Kong, J. Kim, J. Bae, \"HiFi-GAN: Generative Adversarial "
                "Networks for Efficient and High Fidelity Speech Synthesis\", NeurIPS 2020 — https://github.com/jik876/hifi-gan (MIT licence, code and "
                "released checkpoints), as distributed with Matcha-TTS (MIT).\n- Fine-tuning data: the voice's recordings in the v2 dataset (credits "
                "below) paired with mels predicted by its Matcha model.\n- Licence compatibility: MIT material may be adapted and shared under "
                "CC BY-SA 4.0 with attribution.\n\n## Code\n\n- Matcha-TTS, S. Mehta, R. Tu, J. Beskow, É. Székely, G. E. Henter, \"Matcha-TTS: A fast "
                "TTS architecture with conditional flow matching\", ICASSP 2024 — https://github.com/shivammehta25/Matcha-TTS (MIT licence), with this project's "
                "changes (Polish / English cleaners, style tokens, the stochastic duration predictor: optimal-transport conditional flow matching on log durations).\n\n")
    else:
        e = (OLD_EDGE / "ATTRIBUTION.md").read_text(encoding="utf-8")
        voc = e[e.index("## Vocoder: HiFi-GAN V2"):e.index("## Training data")].strip()
        voc = voc.replace("- Fine-tuning data: the voice's recordings in machinekind/polish-synthetic-speech-voxcpm2 (CC BY-SA 4.0, credits below)\n  paired with mels predicted by its Matcha-TTS-PL model;",
                          "- Fine-tuning data: first the voice's recordings in machinekind/polish-synthetic-speech-voxcpm2 paired with mels of its\n  Matcha-TTS-PL model (Matcha-TTS-PL-Edge), "
                          "then its recordings in the v2 dataset (credits below) paired with mels of its Matcha-TTS-PL-v2 model;")
        head = ("# Attribution — Matcha-TTS-PL-Edge-v2\n\nThe acoustic models are those of Matcha-TTS-PL-v2 (credits below), exported as separate encoder / "
                "decoder graphs (fp32 and int8), with the stochastic duration predictor in `encoder_sdp*`. The vocoders:\n\n" + voc + "\n\n")
    return head + old_ds + ".\n\n" + data.rstrip() + "\n\n---\n\n" + base


def main():
    met = json.loads((NV / "_metrics_v2.json").read_text())
    v1 = json.loads((REPO / "release/_lite_metrics.json").read_text()); e1 = json.loads((REPO / "release/_edge_metrics.json").read_text())
    mv = [v for v in ("male_voxcpm_2", "female_voxcpm_2") if (MODEL / f"onnx/{v}/voices.json").exists()]
    ev = [v for v in ("male_voxcpm_2", "female_voxcpm_2") if (EDGE / v / "voices.json").exists()]
    (MODEL / "README.md").write_text(model_card(mv, met, v1), encoding="utf-8")
    (EDGE / "README.md").write_text(edge_card(ev, met, e1), encoding="utf-8")
    for d, kind in ((MODEL, "model"), (EDGE, "edge")):
        (d / "ATTRIBUTION.md").write_text(attribution(kind), encoding="utf-8")
        shutil.copy(OLD_MODEL / "LICENSE", d / "LICENSE")
    for v in ev:
        (EDGE / v / "samples/texts.txt").write_text("\n".join(f"e{k:02d}\t{t}" for k, t in enumerate(S, 1)) + "\n", encoding="utf-8")
        (EDGE / v / "samples/README.md").write_text(f"# Matcha-TTS-PL-Edge-v2 · {v} · samples (int8, 2 steps, streamed, stochastic durations)\n\n"
                                                    + "".join(f"- `e{k:02d}.wav` — {t}\n" for k, t in enumerate(S, 1)), encoding="utf-8")
    print("cards written:", mv, ev)


if __name__ == "__main__":
    main()
