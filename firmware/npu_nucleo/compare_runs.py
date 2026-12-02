"""Are two validation runs of one image identical: same inputs, same board outputs, bit for bit?"""
import sys
from pathlib import Path
import numpy as np
a, b = Path(sys.argv[1]), Path(sys.argv[2])
za, zb = np.load(a / "out/network_val_io.npz"), np.load(b / "out/network_val_io.npz")
same_in = all(np.array_equal(za[k], zb[k]) for k in za.files if k.startswith("c_inputs"))
diffs = {k: int((za[k] != zb[k]).sum()) for k in za.files if k.startswith("c_outputs")}
ref = {k: int((za[k] != zb[k]).sum()) for k in za.files if k.startswith("m_outputs")}
print(f"inputs identical: {same_in} | board outputs, elements that differ between the two runs: {diffs} | reference outputs: {ref}")
