#!/usr/bin/env python3
"""
Give every consumer of a shared DequantizeLinear its own copy (initializers stay shared). ORT fuses DQ -> Conv/MatMul -> Q into
int8 kernels only when the DQ has a single consumer; in the unrolled 2/4-step Matcha graph every decoder weight is used once per
ODE step, so without this the whole decoder runs fp32 convs on weights dequantised at every call (E68).
  python dedup_qdq.py in.onnx out.onnx
"""
import collections
import sys

import onnx
from onnx import helper


def dedup(m):
    g = m.graph; cons = collections.defaultdict(list)
    for n in g.node:
        for i in n.input:
            cons[i].append(n)
    new, k = [], 0
    for n in list(g.node):
        new.append(n)
        if n.op_type in ("DequantizeLinear", "QuantizeLinear") and len(cons[n.output[0]]) > 1:
            for j, c in enumerate(cons[n.output[0]][1:], 1):
                out = f"{n.output[0]}_dup{j}"
                new.append(helper.make_node(n.op_type, list(n.input), [out], name=f"{n.name}_dup{j}", domain=n.domain, **{a.name: helper.get_attribute_value(a) for a in n.attribute}))
                c.input[:] = [out if x == n.output[0] else x for x in c.input]; k += 1
    del g.node[:]; g.node.extend(new)
    return k


if __name__ == "__main__":
    m = onnx.load(sys.argv[1]); print("duplicated", dedup(m)); onnx.save(m, sys.argv[2])
