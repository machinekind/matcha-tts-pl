# Third-party software and data

This repository's own code is MIT (see `LICENSE`). It builds on, patches or calls the following:

| component | how it is used here | licence |
|---|---|---|
| [Matcha-TTS](https://github.com/shivammehta25/Matcha-TTS) (Shivam Mehta et al.) | acoustic model; `third_party/matcha-tts-tts-pl.patch` modifies it (Polish cleaners, style tokens, stochastic durations, export fixes) | MIT |
| [HiFi-GAN](https://github.com/jik876/hifi-gan) (Jungil Kong, Jaehyeon Kim, Jaekyoung Bae) | vocoder; `scripts/patch_hifigan_train.py` patches its training script; checkpoints fine-tuned from its universal V1 and VCTK V2 | MIT (VCTK corpus: CC BY 4.0, CSTR, University of Edinburgh) |
| [VoxCPM2](https://github.com/OpenBMB/VoxCPM) (OpenBMB) | teacher TTS, called from `voxcpm/` | Apache-2.0 |
| ZipEnhancer (`iic/speech_zipenhancer_ans_multiloss_16k_base`) | denoising of anchor clips | Apache-2.0 |
| [espeak-ng](https://github.com/espeak-ng/espeak-ng) | phonemiser, called as an external program / library | GPL-3.0 |
| Whisper (OpenAI), UTMOS22, UTMOSv2, DNSMOS (Microsoft), Resemblyzer | automatic grades in the quality gate and evaluation; downloaded at run time, not distributed here | each project's own licence |

No audio, model weights or corpus text is stored here. The texts, audio and models are published on Hugging Face
with their own licence and attribution files: every text source of the datasets is credited in each dataset's
`ATTRIBUTION.md`.
