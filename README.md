# matcha-tts-pl

Code and method behind the machinekind **Polish text-to-speech** models: small, fast
[Matcha-TTS](https://github.com/shivammehta25/Matcha-TTS) voices for a humanoid robot, **distilled from VoxCPM2**. A large
TTS designs a voice from a written description and reads thousands of texts in it; the readings that pass an automatic
quality gate train a 21 M-parameter Matcha model that runs in real time in a browser, on a desktop GPU or on a
Raspberry Pi-class CPU.

**How it was made:** [docs/RESEARCH_REPORT.md](docs/RESEARCH_REPORT.md) — concepts, building blocks, the recipe of every
published voice, results and the commands to reproduce them.

## Models, data and demos (Hugging Face)

| | v1 | v2 (conversational data, stochastic durations) |
|---|---|---|
| model (GPU / desktop / browser) | [Matcha-TTS-PL](https://huggingface.co/machinekind/Matcha-TTS-PL) | [Matcha-TTS-PL-v2](https://huggingface.co/machinekind/Matcha-TTS-PL-v2) |
| small CPUs (int8, streaming) | [Matcha-TTS-PL-Edge](https://huggingface.co/machinekind/Matcha-TTS-PL-Edge) | [Matcha-TTS-PL-Edge-v2](https://huggingface.co/machinekind/Matcha-TTS-PL-Edge-v2) |
| training data | [polish-synthetic-speech-voxcpm2](https://huggingface.co/datasets/machinekind/polish-synthetic-speech-voxcpm2) | [polish-synthetic-speech-voxcpm2-v2](https://huggingface.co/datasets/machinekind/polish-synthetic-speech-voxcpm2-v2) |
| browser demo | [Space matcha-tts-pl](https://huggingface.co/spaces/machinekind/matcha-tts-pl) | [Space matcha-tts-pl-v2](https://huggingface.co/spaces/machinekind/matcha-tts-pl-v2) |

Base model for fine-tuning: [Matcha-TTS-PL-Pretrain](https://huggingface.co/machinekind/Matcha-TTS-PL-Pretrain).
To *use* a voice you only need a model repo; each card has a quick start. This repository is for training new voices
and rebuilding the published ones.

## Layout

| path | what |
|---|---|
| `docs/RESEARCH_REPORT.md` | the method and every voice's recipe |
| `third_party/` | our patch to Matcha-TTS and the upstream commit it applies to |
| `voxcpm/` | the teacher: text set, voice design (`server.py`), data generation and quality gate, export to Matcha format |
| `voxcpm/vq/` | batched GPU versions: voice lab, generation, gate, take selection (first passing / melody-closest), latent-statistics voice mix |
| `scripts/` | base model (ingest, filtering, training), vocoder fine-tune, ONNX export, Edge build and runtime (`scripts/edge/`), stochastic duration model |
| `scripts/night/`, `scripts/release/` | drivers and release staging for female_voxcpm_3 and male_voxcpm_3 |
| `moss/` | the v2 line: conversational texts (`texts_v4/`), GPU generation and gate, training, stochastic durations, vocoders, v2 release builders |
| `data_v3/assistant_texts/` | specs given to Claude for the assistant texts of set A |
| `samples/sentences_fav2_eval.txt` | the 12 held-out evaluation sentences |

## Setup

```bash
git clone https://github.com/shivammehta25/Matcha-TTS.git
git -C Matcha-TTS checkout $(cat third_party/MATCHA_BASE_COMMIT)
git -C Matcha-TTS apply ../third_party/matcha-tts-tts-pl.patch
bash scripts/setup_matcha_env.sh      # Matcha-TTS environment + espeak-ng
bash voxcpm/setup.sh                  # VoxCPM2 environment in voxcpm/.venv
```

These are research scripts, kept as they were run for the published models: shell drivers contain the working
directories of the training machines (`/root/...`), and GPU counts and batch sizes match that hardware. Section 7 of the
report gives the order and the main commands.

## Licence

Code: MIT (`LICENSE`). Third-party code, models and tools: `THIRD_PARTY_NOTICES.md`. The models and datasets on Hugging
Face carry their own licence and attribution files.
