#!/usr/bin/env python3
"""
Stage the two new voices for the public repos (only new or changed files; nothing is uploaded here):
  female_voxcpm_3 = f01x06_a05 (E93, closest-reader data), male_voxcpm_3 = d2_s09 (E94 Voice Lab + E95 published v2 recipe)
Sources: the Edge builds of 18.11 (export_new/night_20261118/edge/<src>/, built by build_edge_voice.py from step 7499 + the voice's
small HiFi-GAN V2). Both repos get the level-fixed Matcha checkpoint (mel statistics of the data): the small vocoder was trained on
mels at that level (gen_mels_tf.py --stats data), so checkpoint and vocoder belong together.

  Matcha-TTS-PL       onnx/<v>/matcha_pl_t{2,4}.onnx (Matcha + small V2 in one graph, same I/O as the other voices), onnx/<v>/voices.json,
                      model/matcha_pl_v2_<v>.ckpt, vocoder/<v>/{generator,config.json}, samples/<v>/ (12 held-out sentences, model + teacher)
  Matcha-TTS-PL-Edge  <v>/ (the Edge build renamed: graphs, voices.json, pytorch/, samples/eNN.wav = int8 · 2 steps · streamed)

  python scripts/release/stage_v3.py build      # graphs, files, samples
  python scripts/release/stage_v3.py metrics    # UTMOS / WER / similarity / question test -> metrics.json
Out: export_new/hf_v3/stage/{pl,edge}/
"""
import inspect
import json
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

REPO = Path(__file__).resolve().parents[2]; MAIN = Path(__file__).resolve().parents[2]  # data and models live in the repo root
os.environ.setdefault("ESPEAK_DATA_PATH", "/opt/homebrew/share/espeak-ng-data")
os.environ.setdefault("PHONEMIZER_ESPEAK_LIBRARY", "/opt/homebrew/lib/libespeak-ng.dylib")
sys.path.insert(0, str(MAIN / "Matcha-TTS")); sys.path.insert(0, str(MAIN / "voxcpm")); sys.path.insert(0, str(MAIN / "scripts"))
EDGE_SRC = REPO / "export_new/night_20261118/edge"
STAGE = REPO / "export_new/hf_v3/stage"; PL, ED = STAGE / "pl", STAGE / "edge"
LIVE = REPO / "export_new/hf_v3/live"
T3 = REPO / "samples/release_v3"
S = [l.strip() for l in open(MAIN / "samples/sentences_fav2_eval.txt", encoding="utf-8") if l.strip()]
BARISTA = "A friendly barista greeting a regular customer, warm, playful, sincere, with a lively sing-song lilt."
GUIDE = "Cheerful young woman, warm smile in her voice, like a tour guide welcoming visitors on a sunny morning."
NEW = {  # new name -> source build, gender, description, anchor (speaker-similarity reference)
    "female_voxcpm_3": ("f01x06_cr", "female", f"{BARISTA} Latent channel statistics moved halfway toward: {GUIDE}",
                        REPO / "voxcpm/picks/f01x06_a05_barista_tourguide/anchor.wav"),
    "male_voxcpm_3": ("d2_s09", "male", "Male, in his twenties, energetic, optimistic, confident, ready to help, speaks crisp Polish, mid/low-pitch timbre, mid/fast tempo.",
                      REPO / "voxcpm/picks/voicelab_male/d2_s09.wav"),
}
REV = "20261123"


def ids_of(t):
    from english_detect import mark_english
    from matcha.text import text_to_sequence
    from matcha.utils.utils import intersperse
    return intersperse(text_to_sequence(re.sub(r"\s+\?", "?", mark_english(t)), ["polish_mixed_cleaners"])[0], 0)


def load_pair(v):
    """level-fixed Matcha checkpoint + small V2 generator of the voice (PyTorch)"""
    from matcha.models.matcha_tts import MatchaTTS
    sys.path.insert(0, str(MAIN / "Matcha-TTS/matcha/hifigan"))
    from matcha.hifigan.env import AttrDict
    from matcha.hifigan.models import Generator
    src = NEW[v][0]; pt = EDGE_SRC / src / "pytorch"
    _l = torch.load; torch.load = lambda *a, **k: _l(*a, **{**k, "weights_only": False})
    m = MatchaTTS.load_from_checkpoint(pt / f"matcha_pl_edge_{src}.ckpt", map_location="cpu").eval()
    cfg = json.loads((pt / "hifigan_v2/config.json").read_text())
    g = Generator(AttrDict(cfg)); g.load_state_dict(torch.load(pt / "hifigan_v2/generator_v2", map_location="cpu")["generator"]); g.eval(); g.remove_weight_norm()
    torch.load = _l
    return m, g


class MatchaEmb(torch.nn.Module):   # as scripts/export_matcha_onnx_emb.py (the graphs of the other voices), with the voice's small V2
    def __init__(self, matcha, vocoder, n):
        super().__init__(); self.matcha, self.vocoder, self.n = matcha, vocoder, n

    def forward(self, x, x_lengths, scales, spk_emb):
        out = self.matcha.synthesise(x, x_lengths, self.n, scales[0], spk_emb, scales[1])
        return self.vocoder(out["mel"]).clamp(-1, 1).squeeze(1), out["mel_lengths"] * 256


def onnx_synth(path, vj, text, seedless=True):
    import onnxruntime as ort
    if path not in onnx_synth.s:
        onnx_synth.s[path] = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    i = np.array(ids_of(text), np.int64)
    spk = np.array(vj["speakers"]["0"]["emb"], np.float32) + np.array(vj["styles"]["8"]["emb"], np.float32)
    w, n = onnx_synth.s[path].run(None, {"x": i[None], "x_lengths": np.array([i.size]), "scales": np.array([0.8, 0.8], np.float32), "spk_emb": spk[None]})
    return w[0, :n[0]]


onnx_synth.s = {}


def build():
    _orig = torch.onnx.export
    if "dynamo" in inspect.signature(_orig).parameters:
        torch.onnx.export = lambda *a, **kw: _orig(*a, **{**kw, "dynamo": False})
    tmpl = json.loads((LIVE / "pl/onnx/male_voxcpm_2/voices.json").read_text(encoding="utf-8"))
    for v, (src, gender, desc, anchor) in NEW.items():
        # ---------------- Matcha-TTS-PL ----------------
        pt = EDGE_SRC / src / "pytorch"
        (PL / "model").mkdir(parents=True, exist_ok=True); (PL / f"vocoder/{v}").mkdir(parents=True, exist_ok=True)
        shutil.copy(pt / f"matcha_pl_edge_{src}.ckpt", PL / f"model/matcha_pl_v2_{v}.ckpt")
        shutil.copy(pt / "hifigan_v2/generator_v2", PL / f"vocoder/{v}/generator"); shutil.copy(pt / "hifigan_v2/config.json", PL / f"vocoder/{v}/config.json")
        m, g = load_pair(v)
        spk = m.spk_emb.weight.detach()[20:21].clone()
        vj = {"default": v, "targets": [], "presets": {v: {"label": f"{v} (synthetic voice)", "weights": {"0": 1.0}}},
              "speakers": {"0": {"name": v, "emb": [round(float(x), 6) for x in spk[0]]}},
              "styles": {k: {"label": s["label"], "emb": [round(float(x), 6) for x in m.style_emb.weight[int(k)].detach()]} for k, s in tmpl["styles"].items()},
              "formula": tmpl["formula"], "defaults": {"temperature": 0.8, "length_scale": 0.8, "style": 8}}
        od = PL / f"onnx/{v}"; od.mkdir(parents=True, exist_ok=True)
        (od / "voices.json").write_text(json.dumps(vj, ensure_ascii=False), encoding="utf-8")
        m.n_spks = 1
        x = torch.randint(1, 20, (1, 50), dtype=torch.long)
        with torch.no_grad():
            for n in (2, 4):
                for mod in m.modules():
                    if hasattr(mod, "cos_cached"):
                        mod.cos_cached = None; mod.sin_cached = None
                torch.onnx.export(MatchaEmb(m, g, n).eval(), (x, torch.LongTensor([50]), torch.tensor([0.8, 0.8]), spk), str(od / f"matcha_pl_t{n}.onnx"),
                                  input_names=["x", "x_lengths", "scales", "spk_emb"], output_names=["wav", "wav_lengths"],
                                  dynamic_axes={"x": {0: "batch_size", 1: "time"}, "x_lengths": {0: "batch_size"}, "spk_emb": {0: "batch_size"},
                                                "wav": {0: "batch_size", 1: "time"}, "wav_lengths": {0: "batch_size"}}, opset_version=15, do_constant_folding=True)
        sd = PL / f"samples/{v}"; sd.mkdir(parents=True, exist_ok=True)
        lines = [f"| # | text | {v} | VoxCPM2 teacher |", "|---|---|---|---|"]
        for k, t in enumerate(S, 1):
            e = f"e{k:02d}"
            sf.write(sd / f"{e}.wav", onnx_synth(od / "matcha_pl_t4.onnx", vj, t), 22050)
            shutil.copy(T3 / v / "teacher" / f"{e}.wav", sd / f"{e}_teacher.wav")
            lines.append(f"| {e} | {t} | [model]({e}.wav) | [teacher]({e}_teacher.wav) |")
        (sd / "README.md").write_text(f"Held-out test sentences (not in the training set), synthesized with `onnx/{v}/matcha_pl_t4.onnx` at the voice's defaults "
                                      f"(temperature 0.8, tempo 0.8, style 8); teacher = VoxCPM2 with the frozen {v} voice.\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
        # ---------------- Matcha-TTS-PL-Edge ----------------
        ev = ED / v
        if ev.exists():
            shutil.rmtree(ev)
        shutil.copytree(EDGE_SRC / src, ev, ignore=shutil.ignore_patterns("f??.wav", "texts.txt"))
        (ev / "pytorch" / f"matcha_pl_edge_{src}.ckpt").rename(ev / "pytorch" / f"matcha_pl_edge_{v}.ckpt")
        ej = json.loads((ev / "voices.json").read_text(encoding="utf-8"))
        ej["default"] = v; ej["presets"] = {v: {"label": f"{v} (synthetic voice)", "weights": {"0": 1.0}}}; ej["speakers"]["0"]["name"] = v
        (ev / "voices.json").write_text(json.dumps(ej, ensure_ascii=False, indent=1), encoding="utf-8")
        shutil.copy(LIVE / "edge/male_voxcpm_2/samples/texts.txt", ev / "samples/texts.txt")
        (ev / "samples/README.md").write_text((LIVE / "edge/male_voxcpm_2/samples/README.md").read_text(encoding="utf-8").replace("male_voxcpm_2", v), encoding="utf-8")
        print(v, "staged", flush=True)


def metrics():
    import librosa
    from faster_whisper import WhisperModel
    from resemblyzer import VoiceEncoder, preprocess_wav
    from eval_ckpt import edit, norm
    from build_mix_v3 import final_slope
    sys.path.insert(0, str(MAIN / "release/Matcha-TTS-PL-Edge")); import tts as T   # noqa: E401  (published tts.py = ours)
    utmos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).eval(); enc = VoiceEncoder(verbose=False)
    asr = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8", cpu_threads=8)
    out = json.loads((STAGE / "metrics.json").read_text()) if (STAGE / "metrics.json").exists() else {}

    def score(wavs, sr, ref):
        u, s, we, wn = [], [], 0, 0
        for w, t in zip(wavs, S):
            w16 = librosa.resample(np.asarray(w, np.float32), orig_sr=sr, target_sr=16000)
            with torch.inference_mode():
                u.append(float(utmos(torch.from_numpy(w16)[None], 16000)))
            s.append(float(np.dot(enc.embed_utterance(preprocess_wav(w16, 16000)), ref)))
            segs, _ = asr.transcribe(w16, language="pl", beam_size=1, condition_on_previous_text=False, without_timestamps=True)
            we += edit(norm(re.sub(r"[{}]", "", t)), norm(" ".join(x.text for x in segs))); wn += len(norm(t))
        return {"utmos": round(float(np.mean(u)), 3), "wer": round(we / max(1, wn), 4), "sim": round(float(np.mean(s)), 3)}

    Q = ["Zapytacie po co to wszystko?", "Zapytacie, po co to wszystko?", "Po co to wszystko?", "Gdzie położyłeś klucze?",
         "Czy mam włączyć światło w kuchni?", "Masz już plany na weekend?", "Zrobiłeś to?", "Czy to wszystko ma sens?"]
    for v, (src, gender, desc, anchor) in NEW.items():
        r = out.setdefault(v, {}); ref = enc.embed_utterance(preprocess_wav(anchor))
        if "teacher" not in r:
            ws = [sf.read(T3 / v / "teacher" / f"e{k:02d}.wav")[0] for k in range(1, 13)]
            r["teacher"] = score(ws, 48000 if sf.info(T3 / v / "teacher/e01.wav").samplerate == 48000 else sf.info(T3 / v / "teacher/e01.wav").samplerate, ref)
        if "pl_t4" not in r:
            r["pl_t4"] = score([sf.read(PL / f"samples/{v}/e{k:02d}.wav")[0] for k in range(1, 13)], 22050, ref)
        for prec, steps, stream in (("int8", 2, True), ("int8", 2, False), ("fp32", 2, True), ("fp32", 2, False), ("fp32", 4, False)):
            key = f"edge_{prec}_t{steps}_{'stream' if stream else 'whole'}"
            if key not in r:
                tts = T.EdgeTTS(v, prec, steps, threads=4, root=ED)
                r[key] = score([tts.synthesize(t, stream=stream, seed=k) for k, t in enumerate(S, 1)], 22050, ref)
            print(v, key, r[key], flush=True)
        if "questions" not in r:   # as voxcpm/eval_questions.py: final pitch slope, glued "?", median of 4 seeds; model at 4 steps, T 1.0, tempo 0.8
            m, g = load_pair(v); tq = {}
            for i, t in enumerate(Q):
                ts = [final_slope(str(T3 / v / "teacher_q" / f"q{i}_{s}.wav"))[1] for s in range(4)]
                ms = []
                for s in range(4):
                    torch.manual_seed(100 + s); x = torch.tensor(ids_of(t))[None]
                    with torch.inference_mode():
                        o = m.synthesise(x, torch.tensor([x.shape[1]]), n_timesteps=4, temperature=1.0, spks=torch.tensor([20]), length_scale=0.8, styles=torch.tensor([8]))
                        w = g(o["mel"]).clamp(-1, 1).squeeze().numpy()
                    f = STAGE / f"_q_{v}_{i}_{s}.wav"; sf.write(f, w, 22050); ms.append(final_slope(str(f))[1]); f.unlink()
                tq[str(i)] = {"teacher": round(float(np.nanmedian(ts)), 2), "model": round(float(np.nanmedian(ms)), 2)}
            agree = sum(np.sign(q["model"]) == np.sign(q["teacher"]) for q in tq.values())
            r["questions"] = {"per_question": tq, "agree": int(agree), "mean_diff": round(float(np.mean([abs(q["model"] - q["teacher"]) for q in tq.values()])), 1)}
        print(v, json.dumps({k: r[k] for k in ("teacher", "pl_t4")}), r["questions"]["agree"], r["questions"]["mean_diff"], flush=True)
        (STAGE / "metrics.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"build": build, "metrics": metrics}[sys.argv[1]]()
