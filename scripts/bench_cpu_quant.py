#!/usr/bin/env python3
"""
int8 dynamic quantisation (ONNX Runtime) of the CPU-profile graphs. The decoder's time-step MLP is a Gemm on a 1-D input,
which the quantiser's own Gemm->MatMul rewrite breaks ("Incompatible dimensions"), so every Gemm is first rewritten here
as MatMul(A, W^T) + Add(C) with the transposed weight as a new initializer; then MatMul and Conv weights are quantised.
  .venv-mac/bin/python scripts/bench_cpu_quant.py full_t2 mel_t2 voc_v1
"""
import os
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic

B = "export/bench_cpu"


def degemm(graph, inits):
    for n in list(graph.node):
        for at in n.attribute:
            if at.type == onnx.AttributeProto.GRAPH:
                degemm(at.g, inits)
        if n.op_type != "Gemm":
            continue
        att = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        assert att.get("alpha", 1.0) == 1.0 and att.get("beta", 1.0) == 1.0 and not att.get("transA", 0), n.name
        a_in, w_in = n.input[0], n.input[1]
        W = numpy_helper.to_array(inits[w_in])
        if att.get("transB", 0):
            W = W.T
        wt = numpy_helper.from_array(np.ascontiguousarray(W), w_in + "_T"); graph.initializer.append(wt); inits[wt.name] = wt
        mm_out = n.output[0] + "_mm" if len(n.input) > 2 else n.output[0]
        new = [helper.make_node("MatMul", [a_in, wt.name], [mm_out], name=n.name + "_mm")]
        if len(n.input) > 2:
            new.append(helper.make_node("Add", [mm_out, n.input[2]], [n.output[0]], name=n.name + "_add"))
        i = list(graph.node).index(n); graph.node.remove(n)
        for k, nn in enumerate(new):
            graph.node.insert(i + k, nn)


if __name__ == "__main__":
    for g in sys.argv[1:]:
        src = f"{B}/{g}.onnx"; tmp = f"{B}/{g}_nogemm.onnx"; dst = f"{B}/{g}_int8.onnx"
        m = onnx.load(src); inits = {t.name: t for t in m.graph.initializer}
        degemm(m.graph, inits); onnx.save(m, tmp)
        quantize_dynamic(tmp, dst, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Conv"])
        os.remove(tmp); print(g, "int8", round(os.path.getsize(dst) / 1e6, 1), "MB (fp32", round(os.path.getsize(src) / 1e6, 1), "MB)")
