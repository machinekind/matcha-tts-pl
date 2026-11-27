#!/usr/bin/env python3
"""
Graph-level speedups for the int8 Matcha acoustic graph (E68), numerically equivalent:
  1. Identity nodes removed (the unrolled ODE steps reach the shared decoder weights through Identity, so the weight's
     DequantizeLinear has two consumers and ORT cannot fuse it into QLinearMatMul: the decoder attention ran fp32 on weights
     dequantised at every call)
  2. every shared Q/DQ node duplicated per consumer (dedup_qdq.py)
  3. Mish = x·tanh(softplus(x)) rewritten with vectorised ops: tanh(softplus(x)) = t / (t + 2), t = eˣ (eˣ + 2), x clamped at
     20 (ORT's CPU Softplus is a scalar kernel: 30 % of the graph's time on an A725 core)
  4. weight DequantizeLinear nodes that feed a MatMul whose other input is not quantized (no int8 kernel possible: the
     decoder attention q/k/v/out) folded into fp32 initializers, instead of dequantising them at every call
  5. constant DequantizeLinear -> QuantizeLinear chains (tied decoder FFN weights re-quantised at every call: 15 % of the graph's
     time on one core) folded into int8 initializers
  6. (default instead of 5) the tied weights rewired to the first step's per-channel int8 weight: no copies, finer scales
  python optimize_matcha_onnx.py in.onnx out.onnx [--no-mish] [--no-fold] [--fold = 5 instead of 6]
"""
import collections
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

from dedup_qdq import dedup


def drop_identity(g):
    outs = {o.name for o in g.output}; ren = {}
    keep = []
    for n in g.node:
        if n.op_type == "Identity" and n.output[0] not in outs:
            ren[n.output[0]] = n.input[0]
        else:
            keep.append(n)

    def r(x):
        while x in ren:
            x = ren[x]
        return x
    for n in keep:
        n.input[:] = [r(x) for x in n.input]
    k = len(g.node) - len(keep); del g.node[:]; g.node.extend(keep)
    return k


def mish(g):
    cons = collections.defaultdict(list)
    for n in g.node:
        for i in n.input:
            cons[i].append(n)
    new, drop, k = [], set(), 0
    for n in g.node:
        if n.op_type == "Softplus" and len(cons[n.output[0]]) == 1 and cons[n.output[0]][0].op_type == "Tanh":
            th = cons[n.output[0]][0]; drop.add(id(th)); x, y, p = n.input[0], th.output[0], f"{n.name}_mish"
            new += [helper.make_node("Min", [x, "mish_c20"], [p + "_xc"], name=p + "_min"),
                    helper.make_node("Exp", [p + "_xc"], [p + "_e"], name=p + "_exp"),
                    helper.make_node("Add", [p + "_e", "mish_c2"], [p + "_e2"], name=p + "_add1"),
                    helper.make_node("Mul", [p + "_e", p + "_e2"], [p + "_t"], name=p + "_mul"),
                    helper.make_node("Add", [p + "_t", "mish_c2"], [p + "_t2"], name=p + "_add2"),
                    helper.make_node("Div", [p + "_t", p + "_t2"], [y], name=p + "_div")]; k += 1
        elif id(n) not in drop:
            new.append(n)
    new = [n for n in new if id(n) not in drop]
    del g.node[:]; g.node.extend(new)
    if k and not any(i.name == "mish_c20" for i in g.initializer):   # constants only where a Mish was rewritten
        g.initializer.extend([numpy_helper.from_array(np.array(20, np.float32), "mish_c20"), numpy_helper.from_array(np.array(2, np.float32), "mish_c2")])
    return k


def fold(g):
    init = {i.name: i for i in g.initializer}; prod = {o: n for n in g.node for o in n.output}
    cons = collections.defaultdict(list)
    for n in g.node:
        for i in n.input:
            cons[i].append(n)
    drop, k = set(), 0
    for n in g.node:
        if n.op_type != "DequantizeLinear" or not all(i in init for i in n.input if i):
            continue
        users = cons[n.output[0]]
        if not users or not all(u.op_type == "MatMul" and any(x != n.output[0] and (x not in prod or prod[x].op_type != "DequantizeLinear") for x in u.input) for u in users):
            continue
        q = numpy_helper.to_array(init[n.input[0]]).astype(np.float32); sc = numpy_helper.to_array(init[n.input[1]]).astype(np.float32)
        zp = numpy_helper.to_array(init[n.input[2]]).astype(np.float32) if len(n.input) > 2 and n.input[2] else np.zeros_like(sc)
        ax = next((a.i for a in n.attribute if a.name == "axis"), 1)
        if sc.ndim:   # per-channel
            shp = [1] * q.ndim; shp[ax] = -1; sc, zp = sc.reshape(shp), zp.reshape(shp)
        g.initializer.append(numpy_helper.from_array(((q - zp) * sc).astype(np.float32), n.output[0])); drop.add(id(n)); k += 1
    keep = [n for n in g.node if id(n) not in drop]; del g.node[:]; g.node.extend(keep)
    return k


def _dq(n, init):
    q = numpy_helper.to_array(init[n.input[0]]).astype(np.float32); sc = numpy_helper.to_array(init[n.input[1]]).astype(np.float32)
    zp = numpy_helper.to_array(init[n.input[2]]).astype(np.float32) if len(n.input) > 2 and n.input[2] else np.zeros_like(sc)
    ax = next((a.i for a in n.attribute if a.name == "axis"), 1)
    if sc.ndim:
        shp = [1] * q.ndim; shp[ax] = -1; sc, zp = sc.reshape(shp), zp.reshape(shp)
    return (q - zp) * sc


def rewire_tied(g):
    """DQ(w_int8, per-channel) -> Q(per-tensor) -> DQ -> op: give the second DQ the original weight, scale and axis (no copy, finer
    per-channel scales; the tied ODE-step weights become exactly the first step's)"""
    init = {i.name for i in g.initializer}; prod = {o: n for n in g.node for o in n.output}
    cons = collections.defaultdict(list)
    for n in g.node:
        for i in n.input:
            cons[i].append(n)
    drop, k = set(), 0
    for q in g.node:
        d = prod.get(q.input[0]) if q.op_type == "QuantizeLinear" else None
        if d is None or d.op_type != "DequantizeLinear" or not all(i in init for i in d.input if i) or not all(c.op_type == "DequantizeLinear" for c in cons[q.output[0]]):
            continue
        for c in cons[q.output[0]]:
            c.input[:] = list(d.input)
            del c.attribute[:]; c.attribute.extend(d.attribute)
        drop.add(id(q)); k += 1
    keep = [n for n in g.node if id(n) not in drop]; del g.node[:]; g.node.extend(keep)
    used = {i for n in g.node for i in n.input}; dead = [i for i in g.initializer if i.name not in used]
    for i in dead:
        g.initializer.remove(i)
    return k


def fold_dq_q(g):
    init = {i.name: i for i in g.initializer}; prod = {o: n for n in g.node for o in n.output}; drop, k = set(), 0; reused = [0]
    for n in g.node:
        d = prod.get(n.input[0]) if n.op_type == "QuantizeLinear" else None
        if n.op_type != "QuantizeLinear" or d is None or d.op_type != "DequantizeLinear" or not all(i in init for i in d.input if i) or not all(i in init for i in n.input[1:] if i):
            continue
        x = _dq(d, init); sc = numpy_helper.to_array(init[n.input[1]]).astype(np.float32)
        zt = init[n.input[2]] if len(n.input) > 2 and n.input[2] else None; zp = numpy_helper.to_array(zt).astype(np.float32) if zt is not None else np.zeros_like(sc)
        ax = next((a.i for a in n.attribute if a.name == "axis"), 1)
        if sc.ndim:
            shp = [1] * x.ndim; shp[ax] = -1; sc, zp = sc.reshape(shp), zp.reshape(shp)
        dt = onnx.helper.tensor_dtype_to_np_dtype(zt.data_type) if zt is not None else np.uint8
        lo, hi = np.iinfo(dt).min, np.iinfo(dt).max
        qv = np.clip(np.rint(x / sc) + zp, lo, hi).astype(dt); src = numpy_helper.to_array(init[d.input[0]])
        same = src.dtype == qv.dtype and np.array_equal(src, qv) and n.input[1] == d.input[1] or (np.array_equal(src, qv) and np.array_equal(numpy_helper.to_array(init[n.input[1]]), numpy_helper.to_array(init[d.input[1]])))
        if same:   # the requantised tied weight is the original int8 tensor: reuse it instead of storing a copy
            for m in g.node:
                m.input[:] = [d.input[0] if i == n.output[0] else i for i in m.input]
            reused[0] += 1
        else:
            g.initializer.append(numpy_helper.from_array(qv, n.output[0]))
        drop.add(id(n)); k += 1
    used = {i for m in g.node if id(m) not in drop for i in m.input}
    for n in g.node:   # the DQ is dead now unless something else reads it
        if n.op_type == "DequantizeLinear" and n.output[0] not in used and n.output[0] not in {o.name for o in g.output}:
            drop.add(id(n))
    keep = [n for n in g.node if id(n) not in drop]; del g.node[:]; g.node.extend(keep)
    used = {i for n in g.node for i in n.input}; dead = [i for i in g.initializer if i.name not in used]
    for i in dead:
        g.initializer.remove(i)
    print(f"  DQ->Q: {reused[0]} reuse the original int8 weight, {k - reused[0]} new; {len(dead)} unused initializers removed")
    return k


def optimize(src, dst, quantized=True, log=print):
    """the default pipeline (1, 2, 3, 6; 5 for any chain 6 did not cover) on src -> dst"""
    m = onnx.load(src); g = m.graph
    r = {"identity": drop_identity(g), "dq_dup": dedup(m) if quantized else 0, "mish": mish(g), "tied_rewired": rewire_tied(g) if quantized else 0,
         "dq_q_folded": fold_dq_q(g) if quantized else 0}
    onnx.save(m, dst); log(f"optimised {Path(dst).name}: {r}")
    return r


if __name__ == "__main__":
    m = onnx.load(sys.argv[1])
    print("identity removed", drop_identity(m.graph), "| dq duplicated", dedup(m), "| mish rewritten", 0 if "--no-mish" in sys.argv else mish(m.graph),
          "| weight DQ folded", 0 if "--no-fold" in sys.argv else fold(m.graph),
          "| tied weights rewired", rewire_tied(m.graph) if "--fold" not in sys.argv else 0, "| DQ->Q folded", fold_dq_q(m.graph))
    onnx.save(m, sys.argv[2])
