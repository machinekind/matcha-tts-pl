#!/usr/bin/env python3
"""Progress of a distillation dataset run: python3 voxcpm/datagen_status.py data_v3/syn_fav2"""
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

d = Path(sys.argv[1] if len(sys.argv) > 1 else "data_v3/syn_fav2")


def jsonl(p):
    out = []
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


n_texts = sum(1 for _ in (d / "texts.tsv").open(encoding="utf-8")) - 1
gen, chk = jsonl(d / "gen.jsonl"), jsonl(d / "checks.jsonl")
max_att = json.loads((d / "config.json").read_text()).get("max_attempts", 3) if (d / "config.json").exists() else 3
acc = {c["id"]: c for c in chk if c["ok"]}
last = {}
for c in chk:
    last[c["id"]] = c
failed = [i for i, c in last.items() if not c["ok"] and c["attempt"] + 1 >= max_att and i not in acc]
why = Counter(w for c in chk if not c["ok"] for w in c["why"])
hours = sum(c["dur"] for c in acc.values()) / 3600
alive = {n: (d / f"{n}.pid").exists() and os.system(f"kill -0 $(cat {d}/{n}.pid) 2>/dev/null") == 0 for n in ("gen", "check")}
print(f"sentences {n_texts} · takes generated {len(gen)} · checked {len(chk)} · accepted {len(acc)} ({hours:.2f} h) · gave up {len(failed)}")
if chk:
    print(f"pass rate {sum(c['ok'] for c in chk) / len(chk):.0%} · reject reasons {dict(why)}")
    import statistics as st
    print(f"accepted: UTMOS {st.mean(c['utmos'] for c in acc.values()):.2f}, similarity {st.mean(c['sim'] for c in acc.values()):.3f}, CER {st.mean(c['cer'] for c in acc.values()):.3f}" if acc else "")
if len(gen) > 20:
    ts = [(d / "wav48" / f"{g['id']}_a{g['attempt']}.wav").stat().st_mtime for g in gen[-20:] if (d / "wav48" / f"{g['id']}_a{g['attempt']}.wav").exists()]
    rate = (ts[-1] - ts[0]) / max(1, len(ts) - 1)
    left = n_texts - len({g["id"] for g in gen})
    print(f"~{rate:.1f} s per take · first pass: {left} sentences left ≈ {left * rate / 3600:.1f} h (+ retakes)")
print(f"generator {'running' if alive['gen'] else 'stopped'} · checker {'running' if alive['check'] else 'stopped'} · {'FINISHED' if (d / 'gen.done').exists() else ''}")
