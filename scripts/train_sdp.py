#!/usr/bin/env python3
"""
Stochastic duration predictor, step 2: train the OT-CFM duration model on the cached encoder features + MAS durations
from sdp_extract.py, with the Matcha checkpoint frozen (encoder, decoder, vocoder untouched). Equivalent to the joint
setup of the stoc_dur branch, where the duration model's input is detached from the encoder anyway; the only
difference is that the features come from the converged encoder (eval mode) instead of a moving one.

Target = log(MAS frames) per token, no dequantisation (paper). Adam lr 1e-4 (Matcha default), batch 32.
Validation every --val-every steps on the held-out clips: CFM loss with fixed noise, and samples (10 Euler steps,
T 0.667, round) vs MAS: log-duration RMSE, std of log durations, utterance-length ratio, quantisation residual,
share of 1-frame tokens. The deterministic DP on the same features is the reference row.

  .venv-mac/bin/python scripts/train_sdp.py --cache runs_sdp/male_voxcpm_2 --steps 30000
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "Matcha-TTS"))
from matcha.models.components.duration_predictors import FlowMatchingDurationPredictor, save_sdp  # noqa: E402


def batchify(d, idx, device="cpu"):
    n = max(len(d["dur"][i]) for i in idx)
    C = d["hidden"][idx[0]].shape[0]
    h = torch.zeros(len(idx), C, n); w = torch.zeros(len(idx), 1, n); m = torch.zeros(len(idx), 1, n)
    for j, i in enumerate(idx):
        L = len(d["dur"][i])
        h[j, :, :L] = d["hidden"][i].float(); w[j, 0, :L] = d["dur"][i].float().log(); m[j, 0, :L] = 1
    return h.to(device), w.to(device), m.to(device)


def buckets(d, bs, shuffle=True):
    order = sorted(range(len(d["dur"])), key=lambda i: len(d["dur"][i]) + (random.random() * 8 if shuffle else 0))
    bl = [order[i : i + bs] for i in range(0, len(order), bs)]
    if shuffle:
        random.shuffle(bl)
    return bl


def dur_stats(logw_true, frames_pred, mask):
    """logw_true: MAS log durations; frames_pred: integer frames; both (b,1,t)."""
    m = mask.bool()
    lt = logw_true[m]; fp = frames_pred[m]; lp = torch.log(fp.clamp_min(1))
    ft = lt.exp()
    tot_t = (logw_true.exp() * mask).sum((1, 2)); tot_p = (frames_pred * mask).sum((1, 2))
    return {
        "log_rmse": float(((lp - lt) ** 2).mean().sqrt()),
        "log_std_ratio": float(lp.std() / lt.std()),
        "len_ratio": float((tot_p / tot_t).mean()),
        "len_ratio_sd": float((tot_p / tot_t).std()),
        "one_frame_share": float((fp == 1).float().mean()),
        "one_frame_share_true": float((ft.round() == 1).float().mean()),
    }


@torch.no_grad()
def evaluate(sdp, val, bs=64, n_steps=10, temperature=0.667, seed=0):
    sdp.eval()
    g = torch.Generator().manual_seed(seed)
    tot_loss, tot_n, rows = 0.0, 0, []
    resid = []
    for idx in buckets(val, bs, shuffle=False):
        h, w, m = batchify(val, idx)
        torch.manual_seed(seed + idx[0])
        tot_loss += float(sdp.compute_loss(w, h, m)) * float(m.sum()); tot_n += float(m.sum())
        lw = sdp.sample(h, m, n_timesteps=n_steps, temperature=temperature, generator=g)
        f = lw.exp()
        resid.append(((f - f.round()).abs() * m).sum() / m.sum())
        rows.append((w, torch.clamp_min(f.round(), 1) * m, m))
    w = torch.cat([r[0].flatten() for r in rows]); fp = torch.cat([r[1].flatten() for r in rows]); mm = torch.cat([r[2].flatten() for r in rows])
    st = dur_stats(w[None, None], fp[None, None], mm[None, None])
    # per-utterance length ratio
    lr = torch.cat([((r[1] * r[2]).sum((1, 2)) / (r[0].exp() * r[2]).sum((1, 2))) for r in rows])
    st["len_ratio"], st["len_ratio_sd"] = float(lr.mean()), float(lr.std())
    st["cfm_loss"] = tot_loss / tot_n
    st["quant_residual"] = float(torch.stack(resid).mean())
    sdp.train()
    return st


def det_reference(val):
    rows = []
    for i in range(len(val["dur"])):
        lt = val["dur"][i].float().log()[None, None]; ld = val["logw_det"][i][None, None]; m = torch.ones_like(lt)
        rows.append((lt, ld, m))
    out = {}
    for name, fn in (("det_ceil", torch.ceil), ("det_round", lambda f: torch.clamp_min(torch.round(f), 1))):
        lt = torch.cat([r[0].flatten() for r in rows]); fp = torch.cat([fn(r[1].exp()).flatten() for r in rows])
        st = dur_stats(lt[None, None], fp[None, None], torch.ones_like(lt)[None, None])
        lr = torch.stack([fn(r[1].exp()).sum() / r[0].exp().sum() for r in rows])
        st["len_ratio"], st["len_ratio_sd"] = float(lr.mean()), float(lr.std())
        f = torch.cat([r[1].exp().flatten() for r in rows]); st["quant_residual"] = float((f - f.round()).abs().mean())
        out[name] = st
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True); ap.add_argument("--steps", type=int, default=30000); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--val-every", type=int, default=2500); ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--p-dropout", type=float, default=0.1); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed); torch.set_num_threads(os.cpu_count() or 8)
    cache = REPO / a.cache; out = REPO / (a.out or a.cache); out.mkdir(parents=True, exist_ok=True)
    tr = torch.load(cache / "train.pt", weights_only=False); val = torch.load(cache / "val.pt", weights_only=False)
    C = tr["meta"]["hidden_channels"]
    sdp = FlowMatchingDurationPredictor(C, filter_channels=256, kernel_size=3, p_dropout=a.p_dropout, sigma_min=1e-4, n_steps=10, temperature=0.667)
    print(f"SDP params {sum(p.numel() for p in sdp.parameters())}, train {len(tr['dur'])} utt, val {len(val['dur'])}", flush=True)
    opt = torch.optim.Adam(sdp.parameters(), lr=a.lr)
    log_path = out / "train_log.jsonl"
    ref = det_reference(val); print("reference", json.dumps(ref), flush=True)
    (out / "det_reference.json").write_text(json.dumps(ref, indent=1))
    step, t0, run = 0, time.time(), []
    best = (float("inf"), None)
    # fixed length-sorted buckets, padded once (batchify per step was ~1/3 of the CPU step time); order reshuffled per epoch
    cached = [batchify(tr, idx) for idx in buckets(tr, a.bs)]
    del tr
    while step < a.steps:
        random.shuffle(cached)
        for h, w, m in cached:
            loss = sdp.compute_loss(w, h, m)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(sdp.parameters(), 1.0); opt.step()
            run.append(float(loss)); step += 1
            if step % 250 == 0:
                print(f"step {step} loss {sum(run) / len(run):.4f} {(time.time() - t0) / step:.3f}s/step", flush=True); run = []
            if step % a.val_every == 0 or step == a.steps:
                st = evaluate(sdp, val); st["step"] = step
                print("val", json.dumps(st), flush=True)
                with open(log_path, "a") as f:
                    f.write(json.dumps(st) + "\n")
                save_sdp(sdp, out / f"sdp_{step:06d}.pt", step=step, cache=a.cache, val=st)
                if st["cfm_loss"] < best[0]:
                    best = (st["cfm_loss"], step); save_sdp(sdp, out / "sdp_best.pt", step=step, cache=a.cache, val=st)
            if step >= a.steps:
                break
    save_sdp(sdp, out / "sdp_last.pt", step=step, cache=a.cache)
    print("best val cfm_loss", best, flush=True)


if __name__ == "__main__":
    main()
