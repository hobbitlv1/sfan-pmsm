"""Element-wise comparison of the board's outputs with the reference of ST's validation run.

For outputs that come from a DequantizeLinear node the differences are given in quantization steps
of that output (scale read from the model file). The outputs of the tool are matched to the model's
outputs by their values: each reference output must be a multiple of exactly one output's step.
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

V, model = Path(sys.argv[1]), sys.argv[2]
m = onnx.load(model)
init = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
outs = [o.name for o in m.graph.output]
dims = {o.name: [d.dim_value for d in o.type.tensor_type.shape.dim] for o in m.graph.output}
quant = {}
for n in m.graph.node:
    if n.op_type == "DequantizeLinear" and n.output[0] in outs:
        quant[n.output[0]] = (float(np.atleast_1d(init[n.input[1]])[0]), int(np.atleast_1d(init[n.input[2]])[0]) if len(n.input) > 2 else 0)
result = {"model_outputs": {k: {"step": v[0], "zero_point": v[1]} for k, v in quant.items()}, "outputs": []}
i = 1
while (V / f"out/network_val_c_outputs_{i}.npy").exists():
    c = np.load(V / f"out/network_val_c_outputs_{i}.npy").astype(np.float64)
    r = np.load(V / f"out/network_val_m_outputs_{i}.npy").astype(np.float64)
    n = c.shape[0]
    c, r = c.reshape(n, -1), r.reshape(n, -1)
    assert c.shape == r.shape, (c.shape, r.shape)
    d = c - r
    entry = {"index": i, "samples": n, "items": int(c.shape[1]), "different": int((d != 0).sum()), "max_abs_difference": float(np.abs(d).max()),
             "relative_l2": float(np.sqrt((d ** 2).sum() / max((r ** 2).sum(), 1e-300)))}
    # which model output is this: the one whose step makes the reference values integers
    match = [name for name, (s, z) in quant.items() if dims.get(name, [0])[-1] == c.shape[1] and np.allclose(r / s, np.round(r / s), atol=1e-3)]
    if len(match) == 1:
        s = quant[match[0]][0]
        steps = d / s
        entry.update({"name": match[0], "step": s, "max_abs_difference_in_steps": float(np.abs(steps).max()),
                      "differences_in_steps": sorted({round(float(x), 3) for x in steps[d != 0]})[:12],
                      "within_one_step": bool(np.abs(steps).max() <= 1.0 + 1e-4)})   # the outputs are float32: a step is reproduced to about 1e-6
    else:
        entry["name"] = match
    result["outputs"].append(entry)
    i += 1
(V / "output_comparison.json").write_text(json.dumps(result, indent=1) + "\n")
for e in result["outputs"]:
    print(e)
