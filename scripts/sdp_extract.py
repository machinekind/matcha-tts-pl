#!/usr/bin/env python3
"""
Stochastic duration predictor, step 1: extract training targets from a frozen Matcha checkpoint.

For every clip of a filelist: text ids (same cleaners / blanks as training), mel (same normalisation as training),
speaker + style embedding, encoder forward in eval mode, MAS between encoder means and the mel -> integer frames per
token (the alignment the acoustic model itself learned, exactly what Matcha's deterministic DP is trained on).
Saved per split: ids, durations, detached encoder hidden states (fp16, the duration models' input), and the
deterministic DP's log-duration prediction (baseline).

  .venv-mac/bin/python scripts/sdp_extract.py --ckpt runs_voices/male_voxcpm_2/matcha/checkpoints/step_step=007499.ckpt \
      --data data_v3/matcha_male_voxcpm_2 --suffix _style_spk20 --out runs_sdp/male_voxcpm_2
"""
import argparse
import math
import os
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
os.environ.setdefault("ESPEAK_DATA_PATH", "/opt/homebrew/share/espeak-ng-data")
os.environ.setdefault("PHONEMIZER_ESPEAK_LIBRARY", "/opt/homebrew/lib/libespeak-ng.dylib")
sys.path.insert(0, str(REPO / "Matcha-TTS"))
_l = torch.load
torch.load = lambda *a, **k: _l(*a, **{**k, "weights_only": False})
from matcha.data.text_mel_datamodule import TextMelBatchCollate, TextMelDataset  # noqa: E402
from matcha.models.matcha_tts import MatchaTTS  # noqa: E402
from matcha.utils import monotonic_align  # noqa: E402
from matcha.utils.model import sequence_mask  # noqa: E402


@torch.inference_mode()
def extract(model, filelist, n_spks, cleaners, bs, device):
    ds = TextMelDataset(filelist, n_spks, cleaners, add_blank=True, data_parameters=dict(model.hparams.data_statistics), seed=1234)
    order = sorted(range(len(ds)), key=lambda i: len(ds.filepaths_and_text[i][2]))  # length-sorted batches = little padding
    collate = TextMelBatchCollate(n_spks)
    out = {k: [] for k in ("filepath", "text", "ids", "spk", "style", "dur", "logw_det", "hidden")}
    t0 = time.time()
    for bi in range(0, len(order), bs):
        batch = collate([ds[i] for i in order[bi : bi + bs]])
        x, xl, y, yl = (batch[k].to(device) for k in ("x", "x_lengths", "y", "y_lengths"))
        spks = model.spk_emb(batch["spks"].to(device))
        if batch["styles"] is not None:
            spks = spks + model.style_emb(batch["styles"].to(device))
        mu_x, logw, x_mask, h = model.encoder(x, xl, spks, return_hidden=True)
        y_mask = sequence_mask(yl, y.shape[-1]).unsqueeze(1).to(x_mask)
        attn_mask = x_mask.unsqueeze(-1) * y_mask.unsqueeze(2)
        # identical to MatchaTTS.forward
        const = -0.5 * math.log(2 * math.pi) * model.n_feats
        factor = -0.5 * torch.ones(mu_x.shape, dtype=mu_x.dtype, device=mu_x.device)
        y_square = torch.matmul(factor.transpose(1, 2), y**2)
        y_mu_double = torch.matmul(2.0 * (factor * mu_x).transpose(1, 2), y)
        mu_square = torch.sum(factor * (mu_x**2), 1).unsqueeze(-1)
        attn = monotonic_align.maximum_path(y_square - y_mu_double + mu_square + const, attn_mask.squeeze(1))
        dur = attn.sum(-1).long()  # (b, t_text)
        for j in range(x.shape[0]):
            n = int(xl[j])
            assert int(dur[j, :n].sum()) == int(yl[j]), "MAS must cover every mel frame"
            assert int(dur[j, :n].min()) >= 1, "MAS gives every token >= 1 frame"
            out["filepath"].append(batch["filepaths"][j]); out["text"].append(batch["x_texts"][j])
            out["ids"].append(x[j, :n].short().cpu()); out["dur"].append(dur[j, :n].short().cpu())
            out["spk"].append(int(batch["spks"][j])); out["style"].append(int(batch["styles"][j]) if batch["styles"] is not None else -1)
            out["logw_det"].append(logw[j, 0, :n].float().cpu()); out["hidden"].append(h[j, :, :n].half().cpu())
        if (bi // bs) % 20 == 0:
            print(f"  {bi + x.shape[0]}/{len(ds)}  {time.time() - t0:.0f}s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--data", required=True); ap.add_argument("--suffix", default="_style_spk20")
    ap.add_argument("--out", required=True); ap.add_argument("--bs", type=int, default=16); ap.add_argument("--cleaners", default="polish_mixed_cleaners")
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 8)
    out = REPO / a.out; out.mkdir(parents=True, exist_ok=True)
    model = MatchaTTS.load_from_checkpoint(REPO / a.ckpt, map_location="cpu").eval()
    for split in ("val", "train"):
        fl = REPO / a.data / f"matcha_{split}{a.suffix}.txt"
        print(split, fl, flush=True)
        d = extract(model, str(fl), model.n_spks, [a.cleaners], a.bs, "cpu")
        d["meta"] = {"ckpt": a.ckpt, "filelist": str(fl.relative_to(REPO)), "hidden_channels": int(d["hidden"][0].shape[0])}
        torch.save(d, out / f"{split}.pt")
        dur = torch.cat(d["dur"]).float()
        print(f"{split}: {len(d['ids'])} utt, {dur.numel()} tokens, frames/token mean {dur.mean():.2f} median {dur.median():.0f} max {dur.max():.0f}, "
              f"share of 1-frame tokens {(dur == 1).float().mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
