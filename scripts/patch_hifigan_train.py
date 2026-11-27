#!/usr/bin/env python3
"""
Łatka na jik876/hifi-gan train.py pod fine-tune ze wznowieniem z do_02500000 (idempotentna):
  1. po wczytaniu stanów optymalizatorów ustawia lr z konfiguracji (stan `do_` nadpisuje lr swoją zapisaną wartością!),
     dyskryminatory dostają lr * FT_DISC_LR_SCALE (env, domyślnie 0.5);
  2. warm-up: przez pierwsze FT_WARMUP kroków (env, domyślnie 0) dyskryminatory nie są aktualizowane, a generator uczy się
     tylko ze straty mel (bez strat adwersarialnych/feature-matching) – łagodne wejście w GAN po zmianie rozkładu meli;
  3. torch>=2: torch.load(weights_only=False), librosa>=0.10: mel() z argumentami nazwanymi, stft return_complex.
Użycie: python scripts/patch_hifigan_train.py <katalog hifi-gan>
"""
import re
import sys
from pathlib import Path

d = Path(sys.argv[1])
t = d / "train.py"
s = t.read_text()
if "FT_PATCH" not in s:
    # 1. lr po wczytaniu stanów
    a = "        optim_g.load_state_dict(state_dict_do['optim_g'])\n        optim_d.load_state_dict(state_dict_do['optim_d'])\n"
    assert a in s
    s = s.replace(a, a + """        # FT_PATCH: stan optymalizatora nadpisuje lr -> przywróć lr z konfiguracji (dyskryminatory: skalowane)
        import os as _os
        _dscale = float(_os.environ.get('FT_DISC_LR_SCALE', '0.5'))
        for _g in optim_g.param_groups:
            _g['lr'] = h.learning_rate
        for _g in optim_d.param_groups:
            _g['lr'] = h.learning_rate * _dscale
        print(f"FT_PATCH: lr_g={h.learning_rate} lr_d={h.learning_rate * _dscale}")
""")
    # 2. warm-up: dyskryminator i straty adwersarialne dopiero po FT_WARMUP krokach (liczonych od startu tej sesji)
    a = "    for epoch in range(max(0, last_epoch), a.training_epochs):\n"
    assert a in s
    s = s.replace(a, "    import os as _os2\n    _warm_until = steps + int(_os2.environ.get('FT_WARMUP', '0'))\n    print(f'FT_PATCH: warm-up (tylko strata mel) do kroku {_warm_until}')\n" + a)
    a = "            loss_disc_all.backward()\n            optim_d.step()\n"
    assert a in s
    s = s.replace(a, "            if steps >= _warm_until:  # FT_PATCH\n                loss_disc_all.backward()\n                optim_d.step()\n")
    a = "            loss_gen_all = loss_gen_s + loss_gen_f + loss_fm_s + loss_fm_f + loss_mel\n"
    assert a in s
    s = s.replace(a, "            loss_gen_all = (loss_gen_s + loss_gen_f + loss_fm_s + loss_fm_f + loss_mel) if steps >= _warm_until else loss_mel  # FT_PATCH\n")
    # 3. torch.load
    s = s.replace("torch.load(filepath, map_location=device)", "torch.load(filepath, map_location=device, weights_only=False)")
    t.write_text(s)
e = d / "env.py"
e.write_text(e.read_text().replace("torch.load(filepath, map_location=device)", "torch.load(filepath, map_location=device, weights_only=False)"))
m = d / "meldataset.py"
ms = m.read_text()
ms = ms.replace("librosa_mel_fn(sampling_rate, n_fft, num_mels, fmin, fmax)", "librosa_mel_fn(sr=sampling_rate, n_fft=n_fft, n_mels=num_mels, fmin=fmin, fmax=fmax)")
ms = ms.replace("normalized=False, onesided=True)", "normalized=False, onesided=True, return_complex=True)")
ms = ms.replace("spec = torch.sqrt(spec.pow(2).sum(-1)+(1e-9))", "spec = torch.sqrt(spec.abs().pow(2)+(1e-9))")
m.write_text(ms)
print("hifi-gan patched:", "FT_PATCH" in t.read_text(), "return_complex" in ms)
