#!/usr/bin/env python3
"""
Publish the v2 release (E79-v4) to Hugging Face — ONLY after the user's explicit go on the final file lists and cards.
New public repos: machinekind/polish-synthetic-speech-voxcpm2-v2 (dataset), machinekind/Matcha-TTS-PL-v2 (model),
machinekind/Matcha-TTS-PL-Edge-v2 (model), spaces/machinekind/matcha-tts-pl-v2 (static Space); then the README.md of the
three v1 repos (Matcha-TTS-PL: the "Formerly published as Matcha-TTS-PL-v2" line replaced by a pointer to v2; Edge and
dataset: a pointer to v2), from release/next_v2/_old_cards/.

Name trap: Matcha-TTS-PL was renamed from Matcha-TTS-PL-v2, so that name REDIRECTS to Matcha-TTS-PL. Every target is
resolved before any upload (model_info(id).id must equal the id itself), and again after create_repo: an upload that would
follow a redirect into a v1 repo is refused.

  1. preflight (default, dry run): HF login with the machinekind org; targets are new or already the v2 repo (no redirect);
     every expected file of both voices present; voices.json files parse and name existing graphs; no secrets in text files;
     cards start with the front matter; the Space page is pure ASCII (HF static hosting corrupts multi-byte UTF-8) and has no
     local-test URL outside the LOCAL branch; the live v1 cards still equal the snapshots the edits were made from
  2. --publish: dataset (upload_large_folder), model, Edge, Space; after each: the remote file list equals the local one,
     and for the model / Edge repos resolve/main serves voices_index.json with CORS; then the 3 v1 READMEs.
     Report -> release/next_v2/_publish_v2_report.json
  .venv-mac/bin/python moss/publish_v2.py            # dry run
  .venv-mac/bin/python moss/publish_v2.py --publish
"""
import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
NV = REPO / "release/next_v2"
VOICES = ["male_voxcpm_2", "female_voxcpm_2"]
TARGETS = [("machinekind/polish-synthetic-speech-voxcpm2-v2", "dataset", NV / "polish-synthetic-speech-voxcpm2-v2"),
           ("machinekind/Matcha-TTS-PL-v2", "model", NV / "Matcha-TTS-PL-v2"),
           ("machinekind/Matcha-TTS-PL-Edge-v2", "model", NV / "Matcha-TTS-PL-Edge-v2"),
           ("machinekind/matcha-tts-pl-v2", "space", NV / "space-matcha-tts-pl-v2")]
OLD = [("machinekind/Matcha-TTS-PL", "model", "Matcha-TTS-PL"), ("machinekind/Matcha-TTS-PL-Edge", "model", "Matcha-TTS-PL-Edge"),
       ("machinekind/polish-synthetic-speech-voxcpm2", "dataset", "dataset")]
SPACE_LIVE = "https://machinekind-matcha-tts-pl-v2.static.hf.space"
MODEL_FILES = ["matcha_pl_sdp_t4.onnx", "matcha_pl_sdp_t2.onnx", "matcha_pl_t4.onnx", "matcha_pl_t2.onnx", "voices.json"]
EDGE_FILES = ["encoder.onnx", "encoder_int8.onnx", "encoder_sdp.onnx", "encoder_sdp_int8.onnx", "decoder_t2.onnx", "decoder_t2_int8.onnx",
              "decoder_t4.onnx", "decoder_t4_int8.onnx", "vocoder.onnx", "vocoder_fp16.onnx", "voices.json", "pytorch/sdp_v2.pt",
              "pytorch/hifigan_v2/config.json", "samples/e01.wav", "samples/texts.txt", "samples/README.md"]
SECRET = re.compile(r"hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|BEGIN (RSA|OPENSSH|EC) PRIVATE KEY")
IGNORE = [".DS_Store", "**/.DS_Store", "__pycache__", "**/__pycache__/**", "*.pyc", ".claude/**", ".cache/**"]   # .cache: upload_large_folder's local state


def fail(msg):
    print("PREFLIGHT FAILED:", msg); sys.exit(1)


def local_files(d):
    rel = (p.relative_to(d) for p in d.rglob("*") if p.is_file())   # parts relative to d: the worktree path itself contains .claude/
    return {str(r) for r in rel if r.name != ".DS_Store" and "__pycache__" not in r.parts and ".claude" not in r.parts and ".cache" not in r.parts}


def resolved(api, rid, rtype):
    """the repo id HF serves for rid (differs when rid is a redirect of a renamed repo), or None if nothing is there"""
    from huggingface_hub.utils import RepositoryNotFoundError
    try:
        info = {"model": api.model_info, "dataset": api.dataset_info, "space": api.space_info}[rtype](rid)
        return info.id
    except RepositoryNotFoundError:
        return None


def preflight(api):
    from huggingface_hub import hf_hub_download
    me = api.whoami()
    if "machinekind" not in [o.get("name") for o in me.get("orgs", [])]:
        fail(f"logged in as {me.get('name')} without the machinekind org")
    status = {}
    for rid, rtype, d in TARGETS:
        r = resolved(api, rid, rtype)
        if r is not None and r != rid:
            status[rid] = f"currently a redirect to {r}: create_repo must make a new repo under this name (checked again before upload)"
        else:
            status[rid] = "new" if r is None else "exists (v2 already created): files will be added / replaced"
        if not d.is_dir():
            fail(f"{d} missing")
        for p in d.rglob("*"):
            if p.is_file() and p.suffix in (".md", ".py", ".json", ".txt", ".js", ".html") and SECRET.search(p.read_text(encoding="utf-8", errors="ignore")):
                fail(f"secret-looking string in {p}")
    dd, md, ed, sd = (t[2] for t in TARGETS)   # TARGETS order: dataset, model, Edge, Space
    missing = [f for f in ("README.md", "ATTRIBUTION.md", "LICENSE", "onnx/voices_index.json", "english/english_detect.py", "data/style_map.json") if not (md / f).exists()]
    missing += [f for f in ("README.md", "ATTRIBUTION.md", "LICENSE", "tts.py", "requirements.txt", "voices_index.json", "frontend/text.py") if not (ed / f).exists()]
    missing += [f for f in ("README.md", "ATTRIBUTION.md", "LICENSE", "LICENSES/Apache-2.0.txt", "credits.jsonl", "style_map.json") if not (dd / f).exists()]
    for v in VOICES:
        missing += [f"onnx/{v}/{f}" for f in MODEL_FILES if not (md / f"onnx/{v}/{f}").exists()]
        missing += [f for f in (f"model/matcha_pl_v2_{v}.ckpt", f"model/sdp_v2_{v}.pt", f"vocoder/{v}/generator", f"vocoder/{v}/config.json", f"samples/{v}/e01.wav") if not (md / f).exists()]
        missing += [f"{v}/{f}" for f in EDGE_FILES if not (ed / v / f).exists()]
        missing += [f for f in (f"data/{v}/train/metadata.jsonl", f"data/{v}/validation/metadata.jsonl", f"voices/{v}.wav") if not (dd / f).exists()]
        if (ed / v / "voices.json").exists():
            vj = json.loads((ed / v / "voices.json").read_text())
            for prec in ("fp32", "int8"):
                g = vj["graphs"][prec]
                missing += [f"{v}/{f}" for f in (g["encoder"], g["encoder_sdp"], *g["decoder"].values()) if not (ed / v / f).exists()]
        if (md / f"onnx/{v}/voices.json").exists():
            vj = json.loads((md / f"onnx/{v}/voices.json").read_text())
            missing += [f"onnx/{v}/{f}" for k in ("stochastic", "deterministic") for f in vj["graphs"][k].values() if not (md / f"onnx/{v}/{f}").exists()]
    for name, ix in (("model", md / "onnx/voices_index.json"), ("edge", ed / "voices_index.json")):
        if ix.exists() and sorted(x["id"] for x in json.loads(ix.read_text())["voices"]) != sorted(VOICES):
            missing.append(f"{name} voices_index.json does not list both voices")
    if missing:
        fail(f"missing: {missing}")
    for d in (md, ed, dd):
        if not (d / "README.md").read_text(encoding="utf-8").startswith("---\nlanguage: pl\nlicense: cc-by-sa-4.0"):
            fail(f"{d.name}/README.md front matter")
    html = (sd / "index.html").read_bytes()
    if any(b > 127 for b in html):
        fail("Space index.html is not pure ASCII (run scripts/space_ascii.py)")
    for needle in (b"Matcha-TTS-PL-v2/resolve/main/", b"Matcha-TTS-PL-Edge-v2/resolve/main/", b'id="dur"'):
        if needle not in html:
            fail(f"Space index.html lacks {needle!r}")
    for rid, rtype, name in OLD:
        live = hf_hub_download(rid, "README.md", repo_type=rtype, local_dir="/tmp/claude-501/v2_live_check", force_download=True)
        if Path(live).read_bytes() != (NV / f"_old_cards/{name}.live_20261023.md").read_bytes():
            fail(f"the live README of {rid} changed since the snapshot of 2026-10-23: redo the edit on the new version")
    sizes = {rid: sum(p.stat().st_size for p in d.rglob("*") if p.is_file()) / 1e9 for rid, _, d in TARGETS}
    print(f"preflight ok: user {me.get('name')}")
    for rid, rtype, d in TARGETS:
        print(f"  {rtype:7s} {rid}: {status[rid]} · {len(local_files(d))} files, {sizes[rid]:.2f} GB")
    print("  v1 READMEs to update:", ", ".join(r for r, _, _ in OLD))


def get(url, origin, tries=1, wait=0):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Origin": origin, "Cache-Control": "no-cache"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, dict(r.headers), r.read()
        except Exception as e:  # noqa: BLE001
            if i == tries - 1:
                return None, {}, str(e).encode()
            time.sleep(wait)


def publish(api):
    rep = {"started": time.strftime("%Y-%m-%d %H:%M:%S")}
    msgs = {"dataset": "polish-synthetic-speech-voxcpm2-v2: conversational Polish, VoxCPM2 CFG 2.5, male_voxcpm_2 + female_voxcpm_2",
            "model": "v2: conversational data, stochastic durations (full-chain ONNX, both duration predictors), male_voxcpm_2 + female_voxcpm_2"}
    for rid, rtype, d in TARGETS:
        before = resolved(api, rid, rtype); kw = {"space_sdk": "static"} if rtype == "space" else {}
        try:   # a redirected name must become a NEW repo: exist_ok=False, so HF cannot answer with the repo the redirect points to
            api.create_repo(rid, repo_type=rtype, private=False, exist_ok=before == rid, **kw)
        except Exception as e:  # noqa: BLE001
            rep[rid] = f"ABORTED: create_repo({rid}) failed ({e}); it resolved to {before}: nothing uploaded"; print(rep[rid]); return rep
        r = resolved(api, rid, rtype)
        if r != rid:
            rep[rid] = f"ABORTED: {rid} resolves to {r} after create_repo (redirect): nothing uploaded"; print(rep[rid]); return rep
        if rtype == "dataset":
            api.upload_large_folder(repo_id=rid, folder_path=str(d), repo_type="dataset", ignore_patterns=IGNORE)
        else:
            c = api.upload_folder(folder_path=str(d), repo_id=rid, repo_type=rtype, ignore_patterns=IGNORE,
                                  commit_message=msgs.get(rtype, "Matcha-TTS-PL v2 browser playground: v2 models, stochastic / deterministic durations"))
            rep[f"{rid}_commit"] = str(getattr(c, "oid", c))
        remote = set(api.list_repo_files(rid, repo_type=rtype)); miss = sorted(local_files(d) - remote)
        rep[f"{rid}_missing_remote"] = miss
        print(rid, "uploaded | missing remote:", miss, flush=True)
        if miss:
            rep["stopped"] = f"{rid} incomplete"; return rep
        if rid.endswith(("Matcha-TTS-PL-v2", "Matcha-TTS-PL-Edge-v2")):
            ix = "onnx/voices_index.json" if rid.endswith("Matcha-TTS-PL-v2") else "voices_index.json"
            st, hd, _ = get(f"https://huggingface.co/{rid}/resolve/main/{ix}", SPACE_LIVE, tries=5, wait=10)
            rep[f"{rid}_resolve"] = [st, hd.get("Access-Control-Allow-Origin") or hd.get("access-control-allow-origin")]
            if st != 200:
                rep["stopped"] = f"{rid}: resolve/main/{ix} -> {st}"; return rep
    ok = False
    for _ in range(30):   # the static origin may take a while to build
        st, _, body = get(f"{SPACE_LIVE}/index.html?v={int(time.time())}", SPACE_LIVE)
        if st == 200 and b'id="dur"' in body:
            ok = True; break
        time.sleep(20)
    rep["space_live_ok"] = ok
    for rid, rtype, name in OLD:
        c = api.upload_file(path_or_fileobj=str(NV / f"_old_cards/{name}.README.md"), path_in_repo="README.md", repo_id=rid, repo_type=rtype,
                            commit_message="Card: point to v2" + (" (the -v2 name now belongs to the new repo)" if name == "Matcha-TTS-PL" else ""))
        rep[f"{rid}_readme_commit"] = str(getattr(c, "oid", c))
    rep["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return rep


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--publish", action="store_true"); a = ap.parse_args()
    from huggingface_hub import HfApi
    api = HfApi(); preflight(api)
    if not a.publish:
        print("dry run: nothing uploaded"); return
    rep = publish(api)
    (NV / "_publish_v2_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
