# Polish TTS from designed synthetic voices: method and recipes

The full method behind the machinekind Polish TTS models: how the base model, the two public datasets and every
published synthetic voice were made, in both model generations (v1 and v2), including the different path each voice
took (sections 4–5). Only approaches that ended up in a published model are described; experiments that were tried and
dropped are left out unless they explain a choice. Paths are relative to this repository.

## 1. What is published

| repository | what it holds | voices |
|---|---|---|
| [Matcha-TTS-PL-Pretrain](https://huggingface.co/machinekind/Matcha-TTS-PL-Pretrain) | the base model, trained on audiobook readers | 8 real readers (for fine-tuning only) |
| **v1** | | |
| [polish-synthetic-speech-voxcpm2](https://huggingface.co/datasets/machinekind/polish-synthetic-speech-voxcpm2) | synthetic training speech, informative text set, 60 h | male_voxcpm_1, female_voxcpm_1, male_voxcpm_2, female_voxcpm_2 |
| [Matcha-TTS-PL](https://huggingface.co/machinekind/Matcha-TTS-PL) | one small model per voice, for GPU / desktop / browser | the four above + male_voxcpm_3, male_voxcpm_4 |
| [Matcha-TTS-PL-Edge](https://huggingface.co/machinekind/Matcha-TTS-PL-Edge) | the same voices for small CPUs: int8, streaming | male_voxcpm_2, female_voxcpm_2, male_voxcpm_3, male_voxcpm_4 |
| [Space matcha-tts-pl](https://huggingface.co/spaces/machinekind/matcha-tts-pl) | browser demo of both v1 model repos | all v1 voices |
| **v2** | | |
| [polish-synthetic-speech-voxcpm2-v2](https://huggingface.co/datasets/machinekind/polish-synthetic-speech-voxcpm2-v2) | synthetic training speech, conversational text set, 23 h | male_voxcpm_2, female_voxcpm_2 |
| [Matcha-TTS-PL-v2](https://huggingface.co/machinekind/Matcha-TTS-PL-v2) | one model per voice, stochastic or deterministic durations | male_voxcpm_2, female_voxcpm_2 |
| [Matcha-TTS-PL-Edge-v2](https://huggingface.co/machinekind/Matcha-TTS-PL-Edge-v2) | the same for small CPUs | male_voxcpm_2, female_voxcpm_2 |
| [Space matcha-tts-pl-v2](https://huggingface.co/spaces/machinekind/matcha-tts-pl-v2) | browser demo of v2 | both v2 voices |

A voice name is a designed voice (the same timbre in v1 and v2); v1 and v2 differ in the text the teacher read and in
how the student was trained.

## 2. The idea in one paragraph

A large text-to-speech model (VoxCPM2, 2 B parameters) can design a voice from a written description and read any
Polish text in it, but it is far too slow for a robot. A small model (Matcha-TTS, 21 M parameters) is fast but needs many
hours of one consistent speaker to learn a voice. So the large model is used as a **teacher**: it reads thousands of
carefully chosen texts in a designed voice, the readings are checked automatically, and the small model (the
**student**) is trained on the readings that pass. We call this **synthetic-data distillation**. The student does not
start from zero: it starts from a base model that already speaks Polish, learned from audiobook readers.

```mermaid
flowchart LR
  A[Audiobooks<br/>real readers] --> B[Base model<br/>Matcha-TTS-PL-Pretrain]
  T[Texts<br/>Claude-written + reviewed corpora] --> G
  D[Voice description] --> V[Designed voice<br/>VoxCPM2, frozen]
  V --> G[Teacher reads every text<br/>1-8 takes]
  G --> Q[Quality gate<br/>+ take selection]
  Q --> S[Synthetic dataset<br/>11-15 h per voice]
  S --> F[Student fine-tune<br/>Matcha]
  B --> F
  F --> R[v2 only: stochastic<br/>duration model]
  F --> W[Vocoder fine-tune<br/>on the student's mels]
  W --> P1[Model repo<br/>one ONNX graph]
  W --> P2[Edge repo<br/>split, int8, streaming]
```

## 3. Basic concepts

**Speech synthesis in two stages.** Text is turned into phonemes (espeak-ng, Polish; English words with the English
voice). An **acoustic model** turns phonemes into a **mel spectrogram** (80 frequency bands, one frame every 11.6 ms).
A **vocoder** turns the mel into a waveform (22.05 kHz).

**Matcha-TTS** is the acoustic model. It predicts how long each phoneme lasts, then draws the mel with flow matching:
it starts from noise and follows a learned path in a few **ODE steps** (2 or 4 here). **Temperature** scales the
starting noise (0.8 by default), **tempo** (`length_scale`) scales the durations (0.8 by default). Each speaker is one
row of a **speaker embedding** table; a **style token** (18 of them: pitch range × speaking rate × question) is added on
top; token 8 is neutral. Mels are normalised with a mean and spread (**mel statistics**) stored in the checkpoint.

**Durations.** Matcha's own duration predictor is **deterministic**: the same text always gets the same timing, an
average that sounds regular. A **stochastic duration predictor** (flow matching on log-durations, Mehta et al.,
Interspeech 2024) draws a different, natural-looking timing each time (v2 only).

**HiFi-GAN** is the vocoder. **V1** is the large version (14 M parameters), **V2** the small one (0.9 M parameters, about
1/16 of the compute). A vocoder **fine-tuned on the student's own mels** sounds much cleaner than a stock one, because
predicted mels are smoother than real ones.

**VoxCPM2** is the teacher. **Voice design**: given "(description)" + a sentence, it invents a voice and reads the
sentence. That clip is the **anchor**. **Freezing** stores the anchor and its transcript as a **prompt cache**. In
**ref + continuation** mode the cache is both a reference for the timbre and the beginning of the speech to continue,
which keeps the voice steady across thousands of texts. Each reading is a **take**; its random **seed** decides the
details. **cfg** (classifier-free guidance: how strongly the text and prompt steer) is 2.0 in v1 and 2.5 in v2;
10 diffusion steps everywhere.

**Grades** (automatic measurements, each with the model that computes it):

| grade | what it measures | model / method | scale |
|---|---|---|---|
| naturalness | how natural a clip sounds | UTMOS22 strong (v2 also UTMOSv2) | about 1–5, higher is better; 3.2+ is good synthetic speech |
| intelligibility | whether every word was said | Whisper large-v3(-turbo) transcript vs text: CER (letters), WER (words) | lower is better |
| identity | whether it is the same voice | Resemblyzer speaker similarity to the anchor | 0–1, higher is better |
| background noise | hiss or room noise | DNSMOS BAK | about 1–5, higher is cleaner |
| pitch | voice height and melody | F0 (pyin), in Hz or semitones (st) | — |
| sentence ending | rise or fall at the end | final pitch slope: last third vs first third of F0 over the last 0.9 s, in st | + rising, − falling |
| melody distance | how close a melody is to a reference | DTW-aligned, z-scored log-F0 contours | lower is closer |

The intended endings in Polish: statements and question-word questions (*kto, gdzie, po co…*) fall; yes/no questions rise.

## 4. Building blocks

Each published voice is a combination of the blocks below. A block is defined once here; section 5 says which variant
each voice uses.

### 4.1 Base model: Matcha-TTS-PL-Pretrain

Polish Matcha trained on open audiobooks; full recipe in the
[Pretrain repository's RECIPE.md](https://huggingface.co/machinekind/Matcha-TTS-PL-Pretrain/blob/main/RECIPE.md)
(about 6 GPU-hours on an RTX 4090). In short:

1. **Data:** Wolne Lektury audiobooks (prose only) and AZON spontaneous speech, cut into 1–15 s clips at 22.05 kHz
   (`scripts/ingest_wolnelektury.py`, `scripts/ingest_azon.py`, `scripts/prepare_dataset.py`).
2. **Filter:** per clip UTMOS, DNSMOS, pitch and a Whisper check of the transcript (`scripts/clip_stats.py`,
   `scripts/whisper_check.py`).
3. **Readers by consistency, not by hours:** the 15 most consistent readers + 5 AZON speakers form the base set
   (≈ 27 h); the best 8 readers are the targets (≈ 14 h). Question labels are fixed from the measured final pitch.
4. **Training:** 40 k steps from Matcha's VCTK model (lr 1e-4, batch 64), then 12 k steps on the 8 readers (lr 5e-5)
   (`scripts/train_matcha.sh`, `scripts/train_matcha_warm.py`).
5. **Vocoder:** HiFi-GAN V1 universal fine-tuned 30 k steps on the model's own mels (see 4.8).

Every synthetic voice is fine-tuned from this model's target checkpoint, with one new speaker row (row 20).

### 4.2 Text sets

**A. Informative set (v1).** About 8,000 texts, the same for every v1 voice:

- **Assistant speech written with Claude** (≈ 5,000): 18 everyday domains (home, care, children, office, travel,
  emergencies, small talk, stories…), mixed lengths: short replies, single sentences and 2–5-sentence passages.
  Specs: `data_v3/assistant_texts/SPEC.md`, `data_v3/assistant_texts/r2/SPEC.md`.
- **Question round** (≈ 1,500): every question word at different distances from the "?", yes/no questions with and
  without *czy*, questions closing a passage (`data_v3/assistant_texts/r3q/SPEC.md`).
- **Real spoken Polish**: YouTube transcripts (YODAS) and modern corpora (NKJP, ParlaMint, Wikinews, Wikibooks,
  Wikivoyage, KPWr, OpenAssistant), passages from `voxcpm/corpus_passages.py`. Every line was **reviewed by Claude**:
  keep, minimally complete (cut sentences teach wrong endings), or drop (garbled, unsuitable for a household robot).
- **Templates and English words**: times, dates, numbers (always written as words), Polish sentences with English
  words ("Po meetingu wyślę ci feedback"), `voxcpm/build_texts.py`.
- **Both grammatical genders**: half of the texts with first-person forms were rewritten to feminine forms by Claude,
  so every voice reads both (`voxcpm/gender_mix.py`).

Literary prose was generated in an early version and dropped: it lowered quality. The final set is the `text` column
of the v1 dataset.

**B. Conversational set (v2).** About 10,000 texts of what a robot says *to* a person, with far more short lines:

- **New lines written with Claude** (≈ 5,500): 8 writers in parallel, one per theme (home, feelings, kids, work, public
  places, learning, plans, the robot itself), each writing 400 short reactions, 50 one-liners, 190 conversational turns
  and 65 long turns, about 30 % questions across all question words, 12 % exclamations, spoken-language markers,
  numbers as words, about 8 % English words. Near-duplicates (character 3–5-gram cosine ≥ 0.8) dropped. Spec:
  `moss/texts_v4/SPEC.md`; build `moss/texts_v4/build_v4.py`; diversity report `moss/texts_v4/diversity.md`.
- **Reused lines** (≈ 4,500): YODAS, the best short assistant lines and sentences of set A, OpenAssistant, a few formal
  corpus lines.
- **Feminine variants** of the gendered first-person lines for the female voice.
- Target mix by audio time: < 3 s 20 %, 3–6 s 30 %, 6–12 s 30 %, > 12 s 20 % (set A is dominated by long passages).

The final set is the `text` column of the v2 dataset.

### 4.3 Designed voice

**Voice Lab** (the recipe of all published synthetic voices except male_voxcpm_4):

1. Input: `"(" + description + ")" + anchor sentence`, cfg 2.0, 10 steps, many seeds per description.
   Anchor sentence: *"Dzień dobry. Jestem asystentem, który pomaga w codziennych sprawach: przypominam o spotkaniach,
   odpowiadam na pytania i opowiadam, jaka będzie pogoda. Wszystko jasne?"*
2. A person listens and picks the candidates that sound right (UTMOS and pitch are shown as hints).
3. The pick is frozen as a ref + continuation prompt cache (`voxcpm/server.py /freeze`, or
   `voxcpm/vq/voicelab_render.py` for a batch).

Tools: `scripts/voicelab.html` + `voxcpm/server.py` (one at a time), `voxcpm/vq/voicelab_batch.py` (a batch on a GPU).
The frozen voices of the dataset voices are in each dataset's `voices/` folder.

**Latent-statistics mix** (male_voxcpm_4 only): two designed voices are combined. Voice P gives the speech frames
(melody and identity), voice T gives the per-channel statistics of VoxCPM2's audio latents (mean and spread), moved
halfway (α 0.5). The anchors are denoised first with ZipEnhancer. The result keeps P's identity and sounds cleaner.
Recipe: `voxcpm/picks/f01x06_a05_barista_tourguide/recipe.json`; code `voxcpm/vq/swap.py`. This voice is used in
continuation mode (no separate reference).

### 4.4 Takes and the quality gate

The teacher reads every text with the frozen voice: a fixed seed per text and take, silence trimmed. Each take then
goes through the **quality gate** (`voxcpm/datacheck.py`; GPU versions `voxcpm/vq/gate_ds.py`, `moss/datacheck_gpu.py`):

| check | passes when |
|---|---|
| words | Whisper transcript vs text: letter CER ≤ 8 % (≤ 3 edits for short lines), length ratio 0.8–1.25 |
| naturalness | UTMOS ≥ 3.2 (per-voice threshold in 4.5) |
| identity | similarity to the anchor ≥ 0.80 (≥ 0.65 under 2.5 s) |
| tempo, length | 7–22 letters per second, ≤ 25 s |
| pitch | median F0 within 0.6–1.75 × the anchor's median F0 (the four dataset voices of v1, and v2) |

About 89 % of takes pass. The text is never changed after generation: it is exactly what the teacher read, with the "?"
it read.

### 4.5 Take selection

Two rules produced published data.

**A. First passing take** (all voices except male_voxcpm_4). Read a text, gate it; if it fails, read it again with a
new seed; keep the first take that passes, at most 3 takes. For male_voxcpm_3 two changes: no pitch check (it rejected
the most natural takes), and a **per-voice UTMOS threshold** = the median UTMOS of the voice's first takes minus 0.25,
rounded down to 0.1 and kept within 2.8–3.2. Some voices are rated lower by UTMOS as a whole; a fixed 3.2 would throw
away most of their data. For male_voxcpm_3 this gave 3.0.
Code: `voxcpm/datagen.py` + `voxcpm/datacheck.py` (one take at a time); `voxcpm/vq/gen_batch.py` + `voxcpm/vq/gate_ds.py`
+ `voxcpm/vq/select_v2.py` (batched, male_voxcpm_3); `moss/datagen_gpu.py` + `moss/datacheck_gpu.py` (batched, v2).

**B. Melody-closest take** (male_voxcpm_4). Read every text 8 times, then for each text:

1. keep the takes that pass the gate (without the pitch check, UTMOS ≥ 2.9);
2. prefer takes with the right **sentence ending** (`voxcpm/vq/ending.py`): yes/no questions rise 3–14 st;
   question-word questions do not rise more than 14 st; statements end low;
3. among those, keep the take whose melody is closest to a **reader reference**: the base model reading the same text
   as each of its 8 most expressive readers; the distance is to the nearest of the 8 (`voxcpm/vq/melody.py`,
   references from `voxcpm/vq/ref_render.py`).

The idea is that the teacher's melody varies a lot between seeds, and real readers are a better judge of a natural
melody than UTMOS. Code: `voxcpm/vq/gen_batch.py` → `gate_ds.py` → `select_ds.py --no-pitch-rules --utmos-min 2.9`.

### 4.6 Student fine-tune

Matcha is fine-tuned from the base model's target checkpoint with one new speaker row (row 20), initialised from the
closest real reader (Faszczewska for the female voices and for male_voxcpm_4, which was designed from female
descriptions; Masiak for the other male ones; Sasak for male_voxcpm_1). The start
checkpoint is the base target checkpoint with its speaker table grown from 20 to 21 rows.

- data export: `voxcpm/export_matcha.py`: 22.05 kHz, the best take per text, style token from the clip's pitch range ×
  tempo within the voice, English words in braces for the mixed phonemiser, 2 % validation split by text id;
- **v1**: **7,500 steps**, batch 32 × 2, lr 5e-5, bf16, 18 style tokens, mixed Polish/English cleaner; about 1 h on one
  data-centre GPU. Quality stops improving after about 5,000 steps. Code: `scripts/run_vast_voices.sh` (the four
  dataset voices), `scripts/night/train_voice.sh` (male_voxcpm_3, male_voxcpm_4).
- **v2**: the same start checkpoint and settings, but **20,000 steps** on text set B, effective batch 64 (16 × 2 GPUs ×
  accumulate 2), about 2 h on 2 GPUs. Code: `moss/run_train_v4.sh`.

The Matcha-TTS code changes (Polish cleaners, style tokens, stochastic durations, export fixes) are in
`third_party/matcha-tts-tts-pl.patch` (section 7).

### 4.7 Stochastic duration predictor (v2)

Trained on the **frozen** v2 student, no Matcha retraining: the student aligns every training clip to its phonemes
(monotonic alignment search), which gives each phoneme's true duration; a small flow-matching model (0.5 M parameters,
conditioned on the encoder's features) learns to draw log-durations. 20,000 steps on a CPU (under 30 min). Sampling:
10 Euler steps, temperature 0.667, rounded to frames. Its mean length is calibrated to the deterministic predictor's
(factor stored in the file), so `length_scale` means the same in both modes. Code: `scripts/sdp_extract.py`,
`scripts/train_sdp.py`, `moss/run_sdp_v4.sh`; evaluation `scripts/eval_sdp.py`.

### 4.8 Vocoder fine-tune on the student's mels

1. **Teacher-forced mels**: for every training clip, align the student to the real audio and let it draw the mel at
   exactly the clip's length (`scripts/gen_mels_tf.py`).
2. Fine-tune HiFi-GAN on (student mel → teacher audio) pairs, generator alone for the first 2,000 steps
   (`scripts/finetune_hifigan.sh`, `scripts/patch_hifigan_train.py`).

| variant | start | lr | steps | used by |
|---|---|---|---|---|
| large V1 | universal V1 | 2e-5 | 15 k (male_voxcpm_2 v1: 5 k; v2: 12.5 k) | Matcha-TTS-PL (four dataset voices), Matcha-TTS-PL-v2 |
| small V2 | official VCTK V2 + universal V1 discriminators | 1e-4 | 70 k (male_voxcpm_3, male_voxcpm_4: 50 k) | Matcha-TTS-PL-Edge; male_voxcpm_3 and male_voxcpm_4 in both v1 repos |
| small V2, v2 | the voice's v1 Edge V2 (70 k) | 5e-5 | + 20 k | Matcha-TTS-PL-Edge-v2 |

Code for v2: `moss/run_voc_v4.sh`, choice of checkpoint `moss/pick_voc_v2.py`.

**Mel level.** Checkpoints warm-started from VCTK kept VCTK's mel statistics, so they draw mels about 15 dB too quiet.
The large V1 vocoders of the four v1 dataset voices were trained on those mels and compensate. Every other vocoder is
trained on mels at the correct level (`gen_mels_tf.py --stats data`), and its checkpoint carries the data's statistics
(`mel_mean −4.8672`, `mel_std 2.5093`).

### 4.9 Packaging

- **Model repos** (Matcha-TTS-PL, -v2): acoustic model + vocoder in **one ONNX graph** with 2 or 4 ODE steps; the voice
  is an input vector (speaker row + style). `scripts/export_matcha_onnx_emb.py`; male_voxcpm_3 / male_voxcpm_4
  `scripts/release/stage_v3.py`; v2 (stochastic and deterministic graphs) `moss/build_model_v2.py`.
- **Edge repos**: graphs **split** into text encoder, decoder and vocoder, so the decoder and vocoder can run on chunks
  (**streaming**: 43-frame chunks, 16 frames of decoder context, 12 of vocoder context; first audio in about 80 ms on one
  Pi-class core); fp32 and **int8** (static quantisation of encoder and decoder, calibrated on 40 sentences of the
  voice; vocoder fp16); Mish rewritten for speed. `scripts/build_lite_release.py` → `scripts/build_edge_release.py`, one
  voice at a time `scripts/night/build_edge_voice.py`; v2 (adds `encoder_sdp`) `moss/build_edge_v4.py --release`;
  runtime `scripts/edge/tts.py`.
- **Datasets**: `moss/build_dataset_v2.py` (v2). **Spaces**: `moss/build_space_v2.py`.

### 4.10 Evaluation

The same for every voice: 12 held-out sentences (`samples/sentences_fav2_eval.txt`), temperature 0.8, tempo 0.8,
neutral style; UTMOS, Whisper WER and similarity to the anchor; the teacher reads the same sentences. A **question
test** compares the final pitch slope of 8 questions (4 question-word, 4 yes/no; median of 4 seeds) with the teacher's
(`voxcpm/eval_questions.py`). v2 is also scored on 92 held-out conversational texts × 3 seeds (`moss/eval_v4.py`,
`moss/metrics_v2.py`). UTMOS does not hear vocoder artefacts, so vocoder and voice choices were confirmed by listening.

## 5. Recipe of each published voice

| voice | gen. | voice design (4.3) | texts (4.2) | takes and selection (4.5) | kept | student (4.6) | durations | vocoder (4.8) |
|---|---|---|---|---|---|---|---|---|
| male_voxcpm_1 | v1 | Voice Lab: "Male, teenager, energetic, optimistic, ready to help…" | A, first version, ≈ 6,500 | A, 3 takes, fixed pitch gate | ≈ 13 h | 10 k steps, batch 64 | det. | V1, 15 k |
| female_voxcpm_1 | v1 | Voice Lab: "Female, teenager, energetic, optimistic, confident…" | A | A, 3 takes, relative pitch gate | ≈ 15 h | 7.5 k | det. | V1, 15 k; 90 Hz high-pass |
| male_voxcpm_2 | v1 | Voice Lab: "Voice of a dog, fast, energetic, crazy, mid/high pitch." | A | A, 3 takes | ≈ 15 h | 7.5 k | det. | V1, 5 k; Edge V2, 70 k |
| female_voxcpm_2 | v1 | Voice Lab: same description as female_voxcpm_1, another seed | A | A, 3 takes | ≈ 15 h | 7.5 k | det. | V1, 15 k; Edge V2, 70 k |
| male_voxcpm_3 | v1 | Voice Lab, 6 male descriptions × 12 seeds: "Male, in his twenties… mid/low-pitch timbre" | A, male_voxcpm_2's texts | A, 3 takes, no pitch check, UTMOS ≥ 3.0 | ≈ 14 h | 7.5 k | det. | V2, 50 k (both repos) |
| male_voxcpm_4 | v1 | latent-statistics mix: a barista voice (P) moved halfway to a tour-guide voice (T) | A, male_voxcpm_2's texts | B, 8 takes, UTMOS ≥ 2.9 | ≈ 13 h | 7.5 k | det. | V2, 50 k (both repos) |
| male_voxcpm_2 | v2 | the v1 voice, cfg 2.5 | B | A, 3 takes | 11.1 h | 20 k | stoch. + det. | V1, 12.5 k; Edge V2, + 20 k |
| female_voxcpm_2 | v2 | the v1 voice, cfg 2.5 | B, feminine variants | A, 3 takes | 11.6 h | 20 k | stoch. + det. | V1, 12.5 k; Edge V2, + 20 k |

Notes:

- **male_voxcpm_1** was the first voice, trained on the first version of text set A (before the question round and
  the gender mix). Its published dataset subset is the full later set.
- **female_voxcpm_1** copied strong *p* pops from its anchor clip; its output is high-passed at 90 Hz.
- **male_voxcpm_4** was designed from two female voice descriptions, but its voice is male (it was published as
  female_voxcpm_3 until 27 November 2026). The barista design is "A friendly barista greeting a regular customer, warm, playful, sincere,
  with a lively sing-song lilt." (cfg 2.5); the tour guide is "Cheerful young woman, warm smile in her voice, like a
  tour guide welcoming visitors on a sunny morning." Both used a calmer anchor sentence (*"Dzień dobry! Mam dla ciebie
  dobrą wiadomość… krok po kroku, bez pośpiechu."*).
- **male_voxcpm_3, male_voxcpm_4** read all male_voxcpm_2 texts of the v1 dataset (train + validation, 8,015). Their
  audio is not in a public dataset.

## 6. Results

12 held-out sentences, 4 ODE steps, each voice with its own vocoder (model repo), and the Edge default (int8, 2 steps,
streamed).

| voice | gen. | teacher UTMOS | UTMOS | WER | similarity | questions like the teacher | Edge default UTMOS |
|---|---|---|---|---|---|---|---|
| male_voxcpm_1 | v1 | 3.68 | 3.40 | 1.3 % | 0.85 | 8/8 | — |
| female_voxcpm_1 | v1 | 3.82 | 3.27 | 2.0 % | 0.84 | 6/8 | — |
| male_voxcpm_2 | v1 | 3.87 | 3.59 | 0.7 % | 0.85 | 7/8 | 3.46 |
| female_voxcpm_2 | v1 | 3.69 | 3.39 | 0.7 % | 0.91 | 6/8 | 3.45 |
| male_voxcpm_3 | v1 | 3.38 | 3.25 | 3.4 % | 0.89 | 5/8 | 3.21 |
| male_voxcpm_4 | v1 | 3.21 | 2.98 | 4.7 % | 0.90 | 6/8 | 3.04 |
| male_voxcpm_2 | v2, stochastic | — | 3.65 | 2.7 % | 0.86 | — | — |
| female_voxcpm_2 | v2, stochastic | — | 3.63 | 4.0 % | 0.91 | — | — |

(The v2 rows are from a later run with letter error rate; numbers move by about ±0.1 between runs.)

On 92 held-out conversational texts, male_voxcpm_2 v2 with stochastic durations matches v1 on every automatic score
(UTMOS22 3.66 vs 3.59, UTMOSv2 3.00 vs 2.87) and has a wider pitch range and more varied tempo; stochastic and
deterministic durations are equal in UTMOS, and what changes is the rhythm.

male_voxcpm_3 and male_voxcpm_4 have lower UTMOS mostly because their teacher voices do (3.2–3.4 vs 3.7–3.9): they were
chosen by ear for liveliness, and UTMOS prefers calmer speech. The student loses 0.1–0.3 UTMOS to its teacher in every
voice. For male_voxcpm_4 the "questions" column counts agreement with a teacher that often reads yes/no questions
falling; its student, trained on takes selected for correct endings, makes two of them rise.

## 7. Reproducing

**Hardware used.** One data-centre GPU for a v1 student (about 1 h) and a small vocoder (V2 50 k: about 2.5 h); 2 GPUs for
a v2 student (about 2 h); a CPU for the stochastic duration model. VoxCPM2 runs on an Apple-silicon Mac (one take at a
time) or, batched, on 2 × RTX 4090 (8 takes of 8,000 texts in about 9 h; first passing take about 3 h).

**Environment.**
```bash
git clone https://github.com/shivammehta25/Matcha-TTS.git
git -C Matcha-TTS checkout $(cat third_party/MATCHA_BASE_COMMIT)
git -C Matcha-TTS apply ../third_party/matcha-tts-tts-pl.patch
bash scripts/setup_matcha_env.sh      # Matcha-TTS venv + espeak-ng
bash voxcpm/setup.sh                  # VoxCPM2 venv in voxcpm/.venv
```
The shell drivers (`*.sh`) are the ones used for the published runs; they contain the working directories of the
training machines (`/root/...`), which you set to your own.

**1. Base model** (once): follow the Pretrain RECIPE.md, or download `model/matcha_pl_target.ckpt` from
Matcha-TTS-PL-Pretrain.

**2. Texts** (once): take the `text` column of the v1 or v2 dataset; to rebuild set A, `voxcpm/build_texts.py`,
`voxcpm/corpus_passages.py` + Claude review, the specs in `data_v3/assistant_texts/`, then `voxcpm/gender_mix.py`; set B,
`moss/texts_v4/SPEC.md` → `moss/texts_v4/build_v4.py`.

**3. Voice** (or use a frozen voice from a dataset's `voices/` folder):
```bash
# candidates: 6 descriptions x 12 seeds, then listen and pick
python voxcpm/vq/voicelab_batch.py --descs descs.json --seeds 12 --out runs/lab
# freeze the picks (ref + continuation) and render 12 test sentences with each
python voxcpm/vq/voicelab_render.py --lab runs/lab --picks d2_s09 --texts texts.txt --out runs/lab/render
```

**4. Data, selection A** (first passing take, per-voice threshold); per round `j` = 0, 1, 2 over the texts still
missing:
```bash
python voxcpm/vq/gen_batch.py --run $RUN --voice $VOICE --shard 0/1 --extra 6 --max-pass $((j+1)) --sr 24000 --batch 128
python voxcpm/vq/gate_ds.py --run $RUN --anchor $ANCHOR_WAV
python voxcpm/vq/select_v2.py --run $RUN --auto-thr > $RUN/utmos_min          # after round 0
python voxcpm/vq/select_v2.py --run $RUN --utmos-min $(cat $RUN/utmos_min) --pending $RUN/manifest.jsonl
```
then `select_v2.py --run $RUN --utmos-min …` without `--pending` writes the selection. The whole loop is
`scripts/night/v2r_chain.sh`. For v2 the same rule runs as `moss/gen_v4.sh` + `moss/gate_v4.sh`, driven by
`moss/run_v4_all.sh` (generation, retakes, export, training, evaluation).

**4′. Data, selection B** (melody-closest of 8):
```bash
python voxcpm/vq/gen_batch.py --run $RUN --voice $VOICE --extra 6 --max-pass 8 --sr 24000 --batch 128
python voxcpm/vq/gate_ds.py --run $RUN --anchor $ANCHOR_WAV
python voxcpm/vq/ref_render.py --ids ids.json --onnx matcha_pl_t4.onnx --voices voices.json --out $RUN \
    --readers Pro,Mas,Sew,Gło,Pan,Kop,Krz,Sta
python voxcpm/vq/select_ds.py --run $RUN --voice $VOICE --no-pitch-rules --utmos-min 2.9
```
(`scripts/night/f01x06_chain3.sh`).

**5. Student, durations and vocoder**:
```bash
# v1
RUN=$RUN ROW=1 STEPS=7500 INIT=matcha_v3_fav2init.ckpt scripts/night/train_voice.sh   # ROW 1 female, 2 male
RUN=$RUN GPU_V=1 STEPS_V=50000 scripts/night/voc_voice.sh                             # small V2 on level-correct mels
# v2
bash moss/run_train_v4.sh && bash moss/run_sdp_v4.sh && bash moss/run_voc_v4.sh
```

**6. Packaging**:
```bash
# v1
python scripts/night/build_edge_voice.py --voice $NAME --ckpt step_007499.ckpt --voc g_02550000 --anchor $ANCHOR_WAV
python scripts/release/stage_v3.py build && python scripts/release/stage_v3.py metrics && python scripts/release/cards_v3.py
# v2
python moss/build_model_v2.py && python moss/build_edge_v4.py --release && python moss/build_dataset_v2.py
```

## 8. Known gaps

- The large V1 vocoders of the four v1 dataset voices depend on the too-quiet mel level of their checkpoints (4.8); use
  each checkpoint with its own vocoder.
- The reader references for selection B were rendered with style token 7 (a question token) instead of the neutral 8.
- male_voxcpm_3 and male_voxcpm_4 exist only in v1; v2 versions need their data regenerated on text set B.
- UTMOS is a weak judge of melody and of vocoder artefacts; every voice was accepted by listening.
