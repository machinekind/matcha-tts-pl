#!/usr/bin/env python3
"""
Batched VoxCPM2 generation for a dataset run: same inputs, outputs and resume logic as gen_ds.py, many takes per forward.

VoxCPM2 decodes one sentence at a time with small kernels, so a 4090 is "100 % busy" while most of it idles. Here every pending
take (sentence x attempt) is grouped by the token length of (prompt text + sentence): takes of the same length share one
batch with no padding (prefill and per-step positions are identical). The 8 takes of one sentence always share a length.
Per-sample stop: each row keeps its own stop step; the batch runs until all rows stopped or hit max_len. Rows that hit max_len
(VoxCPM's "badcase", audio/text ratio >= 6) go back to the queue, up to 3 tries, as in retry_badcase.
Noise differs per row (one RNG stream per batch; seed = crc32 of the batch's first take id), so takes are not bit-identical
to gen_ds.py's but follow the same sampling (CFG 2.0, 10 steps).

  CUDA_VISIBLE_DEVICES=0 python voxcpm/vq/gen_batch.py --run <run> --voice male_voxcpm_2 --shard 0/2 --extra 6 --max-pass 8 --sr 24000 --batch 48
"""
import argparse
import json
import random
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gen_ds import WANT, load_voice  # noqa: E402


def build_inputs(tm, cache, text):
    """token / mask / feat tensors of _generate_with_prompt_cache, unbatched: continuation mode, or ref_continuation (the mode of
    the published voices: a [ref_start ref_audio ref_end] prefix in front of the continuation inputs; until 17.11 this function
    dropped it and generated those voices in plain continuation)"""
    import torch
    tok = torch.LongTensor(tm.text_tokenizer(cache.get("prompt_text", "") + text))
    tok = torch.cat([tok, torch.tensor([tm.audio_start_token], dtype=torch.int32)])
    pa = cache["audio_feat"].float().cpu(); L, A = tok.shape[0], pa.size(0)
    tok = torch.cat([tok, torch.zeros(A, dtype=torch.int32)])
    feat = torch.cat([torch.zeros((L, tm.patch_size, tm.audio_vae.latent_dim)), pa], 0)
    tmask = torch.cat([torch.ones(L, dtype=torch.int32), torch.zeros(A, dtype=torch.int32)])
    amask = torch.cat([torch.zeros(L, dtype=torch.int32), torch.ones(A, dtype=torch.int32)])
    if cache.get("mode") == "ref_continuation":
        rt, rf, rtm, ram = tm._make_ref_prefix(cache["ref_audio_feat"].float().cpu(), "cpu")
        tok, feat = torch.cat([rt, tok]), torch.cat([rf, feat], 0)
        tmask, amask = torch.cat([rtm.cpu(), tmask]), torch.cat([ram.cpu(), amask])
    return tok, tmask, feat, amask, len(tm.text_tokenizer(text))


def infer_batch(tm, tok, tmask, feat, amask, max_lens, bad_lens, steps=10, cfg=2.0, min_len=2, prefix_len=4):
    """VoxCPM2Model._inference (non-streaming) for B rows of identical length; returns per-row (latents | None if no stop)"""
    import torch
    from einops import rearrange
    from voxcpm.modules.minicpm4.cache import StaticKVCache  # noqa: F401
    B, T = tok.shape
    dev, dt = tok.device, feat.dtype
    max_len = int(max(max_lens))
    for lm in (tm.base_lm, tm.residual_lm):          # batch-sized cache, only as long as needed
        lm.setup_cache(B, T + max_len + 8, dev, dt)
    enc = getattr(tm, "_feat_encoder_raw", tm.feat_encoder)
    fe = tm.enc_to_lm_proj(enc(feat))
    se = tm.config.lm_config.scale_emb if tm.config.lm_config.use_mup else 1.0
    te = tm.base_lm.embed_tokens(tok) * se
    comb = tmask.unsqueeze(-1) * te + amask.unsqueeze(-1) * fe
    cond = feat[:, -1]
    ai = amask[0].nonzero(as_tuple=True)[0]; ctx = min(prefix_len - 1, len(ai))
    seq = list(feat[:, ai[-ctx:]].split(1, dim=1))
    out, kv = tm.base_lm(inputs_embeds=comb, is_causal=True); tm.base_lm.kv_cache.fill_caches(kv)
    out = tm.fsq_layer(out) * amask.unsqueeze(-1) + out * tmask.unsqueeze(-1)
    lm_h = out[:, -1]
    rin = tm.fusion_concat_proj(torch.cat((out, amask.unsqueeze(-1) * fe), -1))
    rout, rkv = tm.residual_lm(inputs_embeds=rin, is_causal=True); tm.residual_lm.kv_cache.fill_caches(rkv)
    res_h = rout[:, -1]
    stop_at = torch.full((B,), -1, dtype=torch.long)
    mx = torch.tensor(max_lens)
    for i in range(max_len):
        dit = torch.cat((tm.lm_to_dit_proj(lm_h), tm.res_to_dit_proj(res_h)), -1)
        pf = tm.feat_decoder(mu=dit, patch_size=tm.patch_size, cond=cond.transpose(1, 2).contiguous(), n_timesteps=steps, cfg_value=cfg).transpose(1, 2)
        ce = tm.enc_to_lm_proj(tm.feat_encoder(pf.unsqueeze(1)))
        seq.append(pf.unsqueeze(1)); cond = pf
        stop = tm.stop_head(tm.stop_actn(tm.stop_proj(lm_h))).argmax(-1).cpu()
        if i > min_len:
            stop_at[(stop == 1) & (stop_at < 0)] = i
        if bool(((stop_at >= 0) | (mx <= i + 1)).all()):
            break
        lm_h = tm.fsq_layer(tm.base_lm.forward_step(ce[:, 0], torch.tensor([tm.base_lm.kv_cache.step()], device=dev)).clone())
        rcur = tm.fusion_concat_proj(torch.cat((lm_h, ce[:, 0]), -1))
        res_h = tm.residual_lm.forward_step(rcur, torch.tensor([tm.residual_lm.kv_cache.step()], device=dev)).clone()
    full = torch.cat(seq, 1)                                   # B, ctx + n, P, D
    res = []
    for b in range(B):
        s = int(stop_at[b])
        if s < 0 or s + 1 >= bad_lens[b]:                      # no stop, or audio/text ratio >= 6 = VoxCPM badcase
            res.append(None); continue
        res.append(rearrange(full[b:b + 1, :ctx + s + 1], "b t p d -> b d (t p)", p=tm.patch_size))
    return res, ctx


def decode(tm, lat, ctx):
    import torch
    a = tm.audio_vae.decode(lat.to(torch.float32))
    n = tm.patch_size * tm._decode_chunk_size
    return (a[..., n * ctx:] if ctx > 0 else a).squeeze(1).squeeze(0).float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--voice", required=True); ap.add_argument("--shard", default="0/1")
    ap.add_argument("--extra", type=int, default=0); ap.add_argument("--max-pass", type=int, default=99)
    ap.add_argument("--sr", type=int, default=0); ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--limit", type=int, default=0, help="stop after this many takes (benchmarks)")
    a = ap.parse_args()
    import librosa
    import soundfile as sf
    import torch
    from voxcpm import VoxCPM
    import melody as M
    run = Path(a.run); od = run / "takes"; od.mkdir(parents=True, exist_ok=True)
    si, sn = map(int, a.shard.split("/"))
    tm = VoxCPM.from_pretrained(str(M.MAIN / "voxcpm/models/VoxCPM2"), load_denoiser=False, device="cuda", optimize=False).tts_model
    cache = load_voice(a.voice)
    dt = next(tm.parameters()).dtype
    man = [json.loads(l) for l in open(run / "manifest.jsonl", encoding="utf-8")]
    man = [m for m in man if zlib.crc32(m["sid"].encode()) % sn == si]
    todo = [(m, j) for m in man for j in range(min(a.max_pass, WANT.get(m["qt"], 2) + a.extra)) if not (od / f"{m['sid']}_s{j}.wav").exists()]
    if a.limit:
        todo = todo[:a.limit]
    groups = defaultdict(list)
    inp = {}
    for m, j in todo:
        if m["sid"] not in inp:
            inp[m["sid"]] = build_inputs(tm, cache, m["text"])
        groups[inp[m["sid"]][0].shape[0]].append((m, j, 0))
    print(f"{len(todo)} takes in {len(groups)} length groups", flush=True)
    t0, n_done, n_bad = time.time(), 0, 0
    fo = open(run / f"genb_{si}.jsonl", "a")
    queue = [g for k in sorted(groups) for g in [groups[k]]]
    while queue:
        items = queue.pop(0)
        for c in range(0, len(items), a.batch):
            chunk = items[c:c + a.batch]
            s = zlib.crc32(f"{chunk[0][0]['sid']}|{chunk[0][1]}|{chunk[0][2]}".encode()) & 0x7FFFFFFF
            torch.manual_seed(s); np.random.seed(s % 2**32); random.seed(s)
            X = [inp[m["sid"]] for m, _, _ in chunk]
            st = lambda k, d=None: torch.stack([x[k] for x in X]).to("cuda") if d is None else torch.stack([x[k] for x in X]).to("cuda", d)
            ml = [min(int(x[4] * 6.0 + 10), 4096) for x in X]
            try:
                with torch.inference_mode():
                    lats, ctx = infer_batch(tm, st(0), st(1), st(2, dt), st(3), ml, [x[4] * 6.0 for x in X])
            except torch.cuda.OutOfMemoryError:                 # long sentences: split the batch and requeue the halves
                torch.cuda.empty_cache(); h = max(1, len(chunk) // 2)
                print(f"OOM at B={len(chunk)} T={X[0][0].shape[0]}: split", flush=True)
                queue[:0] = [chunk[:h], chunk[h:]] if len(chunk) > 1 else []
                continue
            with torch.inference_mode():
                retry = []
                for (m, j, r), lat in zip(chunk, lats):
                    if lat is None:
                        n_bad += 1
                        if r + 1 < 3:
                            retry.append((m, j, r + 1))
                        continue
                    y = decode(tm, lat, ctx)
                    _, (b0, b1) = librosa.effects.trim(y, top_db=40, frame_length=2048, hop_length=256)
                    pad = int(0.08 * tm.sample_rate)
                    y, sr = y[max(0, b0 - pad):min(len(y), b1 + pad)], tm.sample_rate
                    if a.sr and a.sr != sr:
                        y, sr = librosa.resample(y, orig_sr=sr, target_sr=a.sr), a.sr
                    f = od / f"{m['sid']}_s{j}.wav"
                    sf.write(f, y, sr)
                    fo.write(json.dumps({"id": f.stem, "sid": m["sid"], "j": j, "seed": s, "batch": len(chunk), "retry": r}) + "\n"); fo.flush()
                    n_done += 1
            if retry:
                queue.append(retry)
            el = time.time() - t0
            print(f"done {n_done} bad {n_bad} | B={len(chunk)} T={X[0][0].shape[0]} | {60 * n_done / el:.1f} takes/min", flush=True)
    print("all done", n_done, flush=True)


if __name__ == "__main__":
    main()
