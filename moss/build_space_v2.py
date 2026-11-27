#!/usr/bin/env python3
"""
v2 Space (HF spaces/machinekind/matcha-tts-pl-v2) into release/next_v2/space-matcha-tts-pl-v2: a copy of the matcha-tts-pl Space
(release/_stage_space_v2) that loads Matcha-TTS-PL-v2 (Studio) and Matcha-TTS-PL-Edge-v2 (Edge), with a durations switch
(stochastic = the flow-matching duration predictor, default; deterministic = Matcha's own): Studio picks
matcha_pl_sdp_t{4,2}.onnx or matcha_pl_t{4,2}.onnx, Edge encoder_sdp or encoder; the stochastic graphs take z_dur
(standard normal, one per phoneme, drawn in JS) and scales [temperature, length_scale, dur_temperature].
Local test: the v4 playground serves it at /space-next-v2/ with the models at /release-next-v2/ and /release-next-edge-v2/.
  python3 moss/build_space_v2.py
"""
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "release/_stage_space_v2"
DST = REPO / "release/next_v2/space-matcha-tts-pl-v2"
HF = "https://huggingface.co/machinekind/"


def sub(s, old, new, count=1):
    assert s.count(old) == count, (old[:80], s.count(old))
    return s.replace(old, new)


def main():
    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir(parents=True)
    for f in SRC.iterdir():
        if f.is_file() and f.name not in ("index.html", "README.md"):
            shutil.copy(f, DST / f.name)
    s = (SRC / "index.html").read_text(encoding="utf-8")
    # repos: Edge first (its name contains the Studio repo's name)
    s = sub(s, f'"{HF}Matcha-TTS-PL-Edge/resolve/main/"', f'"{HF}Matcha-TTS-PL-Edge-v2/resolve/main/"')
    s = sub(s, f'"{HF}Matcha-TTS-PL-Edge"', f'"{HF}Matcha-TTS-PL-Edge-v2"')
    s = sub(s, f'"{HF}Matcha-TTS-PL/resolve/main/"', f'"{HF}Matcha-TTS-PL-v2/resolve/main/"')
    s = sub(s, f'"{HF}Matcha-TTS-PL"', f'"{HF}Matcha-TTS-PL-v2"', 2)
    s = sub(s, f'{HF}Matcha-TTS-PL/blob/main/ATTRIBUTION.md', f'{HF}Matcha-TTS-PL-v2/blob/main/ATTRIBUTION.md', 2)
    s = sub(s, '"/release-v2/"', '"/release-next-v2/"'); s = sub(s, '"/release-edge/"', '"/release-next-edge-v2/"')
    s = sub(s, "<title>Matcha-TTS-PL &#xb7; browser playground</title>", "<title>Matcha-TTS-PL v2 &#xb7; browser playground</title>")
    s = sub(s, "<h1>MATCHA-TTS-PL</h1>", "<h1>MATCHA-TTS-PL v2</h1>")
    s = sub(s, 'title="Matcha-TTS-PL: 4 voices, each with its large vocoder; one sentence at a time">Studio &#xb7; 4 voices',
            'title="Matcha-TTS-PL-v2: 2 voices, each with its large vocoder; one sentence at a time">Studio &#xb7; 2 voices')
    s = sub(s, 'title="Matcha-TTS-PL-Edge: small vocoder', 'title="Matcha-TTS-PL-Edge-v2: small vocoder')
    s = sub(s, "Studio: the four voices of Matcha-TTS-PL, each with its large vocoder.", "Studio: the two voices of Matcha-TTS-PL-v2, each with its large vocoder.", 2)
    s = sub(s, "Edge: the small-vocoder models of Matcha-TTS-PL-Edge (2 voices)", "Edge: the small-vocoder models of Matcha-TTS-PL-Edge-v2 (2 voices)")
    s = sub(s, "let VOICES=[{id:'male_voxcpm_1',label:'male_voxcpm_1',path:'onnx/',defaults:{length_scale:0.8}}]",
            "let VOICES=[{id:'male_voxcpm_2',label:'male_voxcpm_2',path:'onnx/male_voxcpm_2/',defaults:{length_scale:0.8}}]")
    # about
    a0 = s.index("<b style=\"color:var(--ink)\">About the voices.</b>"); a1 = s.index("</div>", a0)
    s = s[:a0] + ("<b style=\"color:var(--ink)\">About the voices.</b> Matcha-TTS-PL v2 has two synthetic voices (male and female), one model each "
                  "with its own vocoder: designed from text descriptions with VoxCPM2 (OpenBMB, Apache-2.0), not recordings or clones of real people. "
                  "Each model was distilled from about 11 h of its voice reading conversational Polish (what a robot says to a person: reactions, "
                  "questions, short and long turns, plus assistant lines and YouTube transcripts), English words included, and speaks with "
                  "<b>stochastic durations</b> by default: a flow-matching duration predictor draws the rhythm anew every time (switch it off under "
                  "advanced). Switching voices downloads that voice's model (about 140 MB). Weights: <a href=\"https://creativecommons.org/licenses/by-sa/4.0/\" "
                  f"target=\"_blank\">CC BY-SA 4.0</a>; every text source is credited in the model's <a href=\"{HF}Matcha-TTS-PL-v2/blob/main/ATTRIBUTION.md\" "
                  "target=\"_blank\">ATTRIBUTION.md</a>. Training data: <a href=\"https://huggingface.co/datasets/machinekind/polish-synthetic-speech-voxcpm2-v2\" "
                  "target=\"_blank\">polish-synthetic-speech-voxcpm2-v2</a>. Playground code MIT; espeak-ng GPL-3.0.") + s[a1:]
    # durations switch (advanced), applies to both engines
    s = sub(s, "advanced: pitch range, temperature, tempo, English words, ODE steps, backend", "advanced: durations, pitch range, temperature, tempo, English words, ODE steps, backend")
    s = sub(s, '<label class="f" style="margin:0" title="how much the pitch moves within a sentence',
            '<label class="f" style="margin:0" title="stochastic: a flow-matching duration predictor draws the rhythm (natural variation, every run differs); '
            'deterministic: Matcha\'s own duration predictor (the same rhythm every time, flatter)">Durations<select id="dur"><option value="stochastic">stochastic '
            '(natural rhythm, default)</option><option value="deterministic">deterministic (same rhythm every time)</option></select></label>\n    '
            '<label class="f" style="margin:0" title="how much the pitch moves within a sentence')
    s = sub(s, "const BASE = () => ENGINE === \"edge\" ? EDGE_BASE : MODEL_BASE;",
            "const BASE = () => ENGINE === \"edge\" ? EDGE_BASE : MODEL_BASE;\n"
            "const STOCH = () => $('dur').value === 'stochastic' && !!(VJ && VJ.durations && VJ.durations.sdp);   // the v2 graphs with the flow-matching duration predictor\n"
            "function durFeeds(seq, temperature, tempo){ const st=STOCH(); return {...tensor(seq), scales:new ort.Tensor('float32',Float32Array.from(st?[temperature,tempo,VJ.durations.sdp.dur_temperature]:[temperature,tempo]),[st?3:2]),"
            " ...(st?{z_dur:new ort.Tensor('float32',gauss(seq.length),[1,1,seq.length])}:{})} }   // z_dur: one standard-normal draw per phoneme")
    # Studio: graph by durations, the key includes it
    s = sub(s, "const key=VOICE.id+'|'+$('model').value+'|'+$('backend').value; if(sess && sessKey===key) return Promise.resolve(sess);",
            "const key=VOICE.id+'|'+$('model').value+'|'+$('backend').value+'|'+$('dur').value; if(sess && sessKey===key) return Promise.resolve(sess);")
    s = sub(s, "const kind=$('model').value, be=$('backend').value, key=VOICE.id+'|'+kind+'|'+be;",
            "const kind=$('model').value, be=$('backend').value, key=VOICE.id+'|'+kind+'|'+be+'|'+$('dur').value;")
    s = sub(s, "VOICE.path+`matcha_pl_${kind}.onnx`", "VOICE.path+`matcha_pl_${STOCH()?'sdp_':''}${kind}.onnx`")
    s = sub(s, "await sess.run({...tensor([0,73,0]), scales:new ort.Tensor('float32',Float32Array.from([0.5,1]),[2]), spk_emb:",
            "await sess.run({...durFeeds([0,73,0],0.5,1), spk_emb:")
    s = sub(s, "out=await s.run({...tensor(seq), scales:new ort.Tensor('float32',Float32Array.from([+$('temperature').value,+$('length_scale').value]),[2]), spk_emb:",
            "out=await s.run({...durFeeds(seq,+$('temperature').value,+$('length_scale').value), spk_emb:")
    # Edge: encoder_sdp when stochastic
    s = sub(s, "key=[VOICE.id,prec,steps,be].join('|');", "key=[VOICE.id,prec,steps,be,$('dur').value].join('|');")
    s = sub(s, "files=[g.encoder, g.decoder[steps], VJ.graphs.vocoder.fp32];", "files=[STOCH()?g.encoder_sdp:g.encoder, g.decoder[steps], VJ.graphs.vocoder.fp32];")
    s = sub(s, "const eo=await S.enc.run({...tensor(seq), scales:new ort.Tensor('float32',Float32Array.from([temperature,tempo]),[2]), spk_emb:spk});",
            "const eo=await S.enc.run({...durFeeds(seq,temperature,tempo), spk_emb:spk});")
    s = sub(s, "$('e_prec').onchange=()=>{ if(ENGINE===\"edge\") prefetch() };", "$('e_prec').onchange=()=>{ if(ENGINE===\"edge\") prefetch() }; $('dur').onchange=()=>prefetch();")
    s = sub(s, "clipMeta(text, tts){ return {text, voice:voiceLabel(), T:$('temperature').value, ls:$('length_scale').value, model:$('model').value, tts} }",
            "clipMeta(text, tts){ return {text, voice:voiceLabel(), T:$('temperature').value, ls:$('length_scale').value, model:$('model').value+($('dur').value==='stochastic'?' \\u00b7 stoch. durations':''), tts} }")
    (DST / "index.html").write_text(s, encoding="utf-8")
    (DST / "README.md").write_text(f"""---
title: Matcha-TTS-PL v2
emoji: 🗣️
colorFrom: red
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Conversational Polish TTS in your browser
---

# Matcha-TTS-PL v2 · browser playground

Runs [`machinekind/Matcha-TTS-PL-v2`]({HF}Matcha-TTS-PL-v2) (Studio: the chosen voice's ONNX graph, acoustic model + its
own HiFi-GAN) and [`machinekind/Matcha-TTS-PL-Edge-v2`]({HF}Matcha-TTS-PL-Edge-v2) (Edge: encoder, decoder and a small
vocoder, streamed in 0.5 s chunks) entirely in the browser via ONNX Runtime Web (WebGPU, WebAssembly fallback);
phonemization via an espeak-ng WebAssembly build (Polish, and English for detected English words), the effects chain in
JavaScript. Nothing is sent to a server; each voice's model is downloaded when you pick it and cached by the browser.

Two synthetic voices (`male_voxcpm_2`, `female_voxcpm_2`, designed with VoxCPM2 — not real people), trained on the
conversational [polish-synthetic-speech-voxcpm2-v2](https://huggingface.co/datasets/machinekind/polish-synthetic-speech-voxcpm2-v2)
dataset. Durations are stochastic by default (a flow-matching duration predictor, one random draw per phoneme); the
deterministic duration predictor is one switch away under "advanced". Model weights CC BY-SA 4.0 (see the model cards and
`ATTRIBUTION.md` there); playground code MIT; espeak-ng GPL-3.0.
""", encoding="utf-8")
    print("built", DST, sorted(p.name for p in DST.iterdir()))


if __name__ == "__main__":
    main()
