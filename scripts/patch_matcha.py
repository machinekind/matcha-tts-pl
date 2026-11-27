#!/usr/bin/env python3
"""
Idempotentny patch repo Matcha-TTS (uruchamiać z katalogu Matcha-TTS):
  1. dokleja polish_cleaners do matcha/text/cleaners.py
  2. dodaje COMBINING TILDE (U+0303, polskie ɔ̃/ɛ̃) do matcha/text/symbols.py
  3. ta.load -> soundfile w text_mel_datamodule.py (torchaudio>=2.9 wymaga torchcodec)
  4. maximum_path z pinned-memory transferami (GB10: .cpu() na świeżym bloku = 0.4 s)
  5. grad_norm logowany co 50 kroków zamiast co krok
  6. kopiuje configs/data/polish_ms.yaml i configs/experiment/polish_ms.yaml
Użycie: python patch_matcha.py /abs/path/tts-pl
"""
import shutil
import sys
from pathlib import Path

here = Path(sys.argv[1]).resolve()
matcha = Path.cwd()
assert (matcha / "matcha" / "text" / "cleaners.py").exists(), "uruchom z katalogu Matcha-TTS"

cleaners = matcha / "matcha/text/cleaners.py"
if "def polish_cleaners" not in cleaners.read_text(encoding="utf-8"):
    src = (here / "matcha_patch/polish_cleaners.py").read_text(encoding="utf-8")
    with cleaners.open("a", encoding="utf-8") as f:
        f.write("\n\n# ---- Polish (appended by tts-pl/scripts/patch_matcha.py) ----\n")
        f.write(src)
    print("patched cleaners.py")
if "def polish_mixed_cleaners" not in cleaners.read_text(encoding="utf-8"):   # Polish + {English} spans (en-us espeak)
    with cleaners.open("a", encoding="utf-8") as f:
        f.write((here / "matcha_patch/polish_mixed_cleaners.py").read_text(encoding="utf-8"))
    print("patched cleaners.py: polish_mixed_cleaners")

symbols = matcha / "matcha/text/symbols.py"
s = symbols.read_text(encoding="utf-8")
marker = "# tts-pl: Polish nasal vowels"
if marker not in s:
    anchor = "# Export all symbols:"
    assert anchor in s, "symbols.py wygląda inaczej niż oczekiwano"
    s = s.replace(anchor, f'_letters_ipa += "\\u0303"  {marker} (COMBINING TILDE)\n\n{anchor}')
    symbols.write_text(s, encoding="utf-8")
    print("patched symbols.py (+U+0303)")

# torchaudio>=2.9 (cu130) nie ma wbudowanych dekoderów – ta.load wymaga torchcodec+ffmpeg (brak na DGX) -> soundfile
dm = matcha / "matcha/data/text_mel_datamodule.py"
d = dm.read_text(encoding="utf-8")
old = "        audio, sr = ta.load(filepath)\n"
if old in d:
    d = d.replace(old, "        _a, sr = _sf.read(filepath, dtype=\"float32\", always_2d=True)  # tts-pl: zamiast ta.load (torchcodec)\n"
                       "        audio = torch.from_numpy(_a.T.copy())\n")
    d = d.replace("import torchaudio as ta\n", "import torchaudio as ta\nimport soundfile as _sf\n", 1)
    dm.write_text(d, encoding="utf-8")
    print("patched text_mel_datamodule.py (soundfile)")

# DataLoader z workerami (fork po inicjalizacji CUDA + phonemizer) zawisał na DGX -> spawn + persistent_workers
d = dm.read_text(encoding="utf-8")
if "multiprocessing_context" not in d:
    d = d.replace("            num_workers=self.hparams.num_workers,\n",
                  "            num_workers=self.hparams.num_workers,\n"
                  "            multiprocessing_context=(\"spawn\" if self.hparams.num_workers > 0 else None),  # tts-pl\n"
                  "            persistent_workers=self.hparams.num_workers > 0,  # tts-pl\n")
    assert d.count("multiprocessing_context") == 2, "nie znaleziono 2x num_workers= w DataLoader()"
    dm.write_text(d, encoding="utf-8")
    print("patched text_mel_datamodule.py (spawn workers)")

# save_figure_to_numpy: np.fromstring(binary) usunięte w numpy 2, canvas.tostring_rgb usunięte w matplotlib 3.10
ut = matcha / "matcha/utils/utils.py"
u = ut.read_text(encoding="utf-8")
old = '    data = np.fromstring(fig.canvas.tostring_rgb(), dtype=np.uint8, sep="")\n    data = data.reshape(fig.canvas.get_width_height()[::-1] + (3,))\n'
if old in u:
    u = u.replace(old, "    data = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()  # tts-pl: numpy2/matplotlib3.10\n")
    ut.write_text(u, encoding="utf-8")
    print("patched utils.py (save_figure_to_numpy)")

# maximum_path: kopie GPU<->CPU przez pinned memory (patrz komentarz w matcha_patch/monotonic_align_init.py)
ma = matcha / "matcha/utils/monotonic_align/__init__.py"
if "tts-pl: pinned-memory transfers v2" not in ma.read_text(encoding="utf-8"):
    shutil.copy(here / "matcha_patch/monotonic_align_init.py", ma)
    print("patched monotonic_align/__init__.py (pinned transfers)")

# grad_norm dla ~300 tensorów logowany co krok = 0.19 s/krok (11%) -> co 50 kroków
bl = matcha / "matcha/models/baselightningmodule.py"
t = bl.read_text(encoding="utf-8")
old = "    def on_before_optimizer_step(self, optimizer):\n        self.log_dict("
if old in t:
    t = t.replace(old, "    def on_before_optimizer_step(self, optimizer):\n"
                       "        if self.global_step % 50:  # tts-pl: grad_norm co 50 kroków (0.19 s/krok na GB10)\n"
                       "            return\n"
                       "        self.log_dict(")
    bl.write_text(t, encoding="utf-8")
    print("patched baselightningmodule.py (grad_norm every 50 steps)")

for rel in ("configs/data/polish_ms.yaml", "configs/experiment/polish_ms.yaml"):
    shutil.copy(here / "matcha_patch" / rel, matcha / rel)
print("configs copied")

# ---------------------------------------------------------------- style token (plan v2, Stage 3)
# Opcjonalna 4. kolumna filelisty (path|spk|text|style) -> embedding stylu sumowany ze speaker embeddingiem.
# Aktywne tylko gdy model dostanie n_styles>0 (+model.n_styles=8); bez tego zachowanie identyczne z oryginałem.
dm = matcha / "matcha" / "data" / "text_mel_datamodule.py"
t = dm.read_text(encoding="utf-8")
if '"style": style' not in t:
    t = t.replace(
        '''            filepath, spk, text = (
                filepath_and_text[0],
                int(filepath_and_text[1]),
                filepath_and_text[2],
            )
        else:
            filepath, text = filepath_and_text[0], filepath_and_text[1]
            spk = None
''',
        '''            filepath, spk, text = (
                filepath_and_text[0],
                int(filepath_and_text[1]),
                filepath_and_text[2],
            )
            style = int(filepath_and_text[3]) if len(filepath_and_text) > 3 and filepath_and_text[3].strip().isdigit() else None
        else:
            filepath, text = filepath_and_text[0], filepath_and_text[1]
            spk = None
            style = None
''')
    t = t.replace('return {"x": text, "y": mel, "spk": spk, "filepath": filepath,',
                  'return {"x": text, "y": mel, "spk": spk, "style": style, "filepath": filepath,')
    t = t.replace('            spks.append(item["spk"])\n', '            spks.append(item["spk"])\n            styles.append(item.get("style"))\n')
    t = t.replace('        spks = []\n        filepaths, x_texts = [], []', '        spks, styles = [], []\n        filepaths, x_texts = [], []')
    t = t.replace('        spks = torch.tensor(spks, dtype=torch.long) if self.n_spks > 1 else None\n',
                  '        spks = torch.tensor(spks, dtype=torch.long) if self.n_spks > 1 else None\n'
                  '        styles = torch.tensor(styles, dtype=torch.long) if all(s is not None for s in styles) else None\n')
    t = t.replace('            "spks": spks,\n', '            "spks": spks,\n            "styles": styles,\n')
    dm.write_text(t, encoding="utf-8")
    print("patched: datamodule style column")

mt = matcha / "matcha" / "models" / "matcha_tts.py"
t = mt.read_text(encoding="utf-8")
if "n_styles" not in t:
    t = t.replace("        prior_loss=True,\n        use_precomputed_durations=False,\n    ):",
                  "        prior_loss=True,\n        use_precomputed_durations=False,\n        n_styles=0,\n    ):")
    t = t.replace("        if n_spks > 1:\n            self.spk_emb = torch.nn.Embedding(n_spks, spk_emb_dim)\n",
                  "        if n_spks > 1:\n            self.spk_emb = torch.nn.Embedding(n_spks, spk_emb_dim)\n"
                  "        self.n_styles = n_styles\n        if n_styles > 0:\n            self.style_emb = torch.nn.Embedding(n_styles, spk_emb_dim)\n"
                  "            torch.nn.init.zeros_(self.style_emb.weight)  # start = brak wpływu stylu\n")
    t = t.replace("def synthesise(self, x, x_lengths, n_timesteps, temperature=1.0, spks=None, length_scale=1.0):",
                  "def synthesise(self, x, x_lengths, n_timesteps, temperature=1.0, spks=None, length_scale=1.0, styles=None):")
    t = t.replace("        if self.n_spks > 1:\n            # Get speaker embedding\n            spks = self.spk_emb(spks.long())\n",
                  "        if self.n_spks > 1:\n            # Get speaker embedding\n            spks = self.spk_emb(spks.long())\n"
                  "            if self.n_styles > 0 and styles is not None:\n                spks = spks + self.style_emb(styles.long())\n")
    t = t.replace("def forward(self, x, x_lengths, y, y_lengths, spks=None, out_size=None, cond=None, durations=None):",
                  "def forward(self, x, x_lengths, y, y_lengths, spks=None, out_size=None, cond=None, durations=None, styles=None):")
    t = t.replace("        if self.n_spks > 1:\n            # Get speaker embedding\n            spks = self.spk_emb(spks)\n",
                  "        if self.n_spks > 1:\n            # Get speaker embedding\n            spks = self.spk_emb(spks)\n"
                  "            if self.n_styles > 0 and styles is not None:\n                spks = spks + self.style_emb(styles)\n")
    assert t.count("self.style_emb(") == 2, "style patch: nie trafiono w oba miejsca"
    mt.write_text(t, encoding="utf-8")
    print("patched: MatchaTTS n_styles")

bl = matcha / "matcha" / "models" / "baselightningmodule.py"
t = bl.read_text(encoding="utf-8")
if 'styles=batch.get("styles")' not in t:
    t = t.replace("            out_size=self.out_size,\n            durations=batch[\"durations\"],\n        )",
                  "            out_size=self.out_size,\n            durations=batch[\"durations\"],\n            styles=batch.get(\"styles\"),\n        )")
    t = t.replace("                output = self.synthesise(x[:, :x_lengths], x_lengths, n_timesteps=10, spks=spks)",
                  "                styles = one_batch[\"styles\"][i].unsqueeze(0).to(self.device) if one_batch.get(\"styles\") is not None else None\n"
                  "                output = self.synthesise(x[:, :x_lengths], x_lengths, n_timesteps=10, spks=spks, styles=styles)")
    assert 'styles=batch.get("styles")' in t and "styles=styles)" in t
    bl.write_text(t, encoding="utf-8")
    print("patched: baselightningmodule styles")
