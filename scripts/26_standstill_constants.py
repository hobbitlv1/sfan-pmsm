#!/usr/bin/env python
"""Step 26 (first revision, reviewer 1 comment 2): the scheduled time constants of the headline checkpoints at
standstill, and the closed-form bound for a machine that cools more slowly than the standstill schedule assumes.

    python -I -B scripts/26_standstill_constants.py > reports/step26_standstill_constants.json

For the three fold-C checkpoints of the headline form (non-negative copper residues) the exported float32 cell is
evaluated on an idle input (currents, voltages and speed zero, ambient 25 C) at four coolant temperatures, and the
schedule output g gives tau_k = exp(log_tau0_k + beta_k g_k) as in the state update (M55Reference.poles). The state
tokens are zero: the schedule reads the features only. No dataset is opened, nothing is fitted.

Bound: one lag with the time constant tau, the true time constant c tau. A state advanced over the off-time t has
decayed to exp(-t/tau) of its excess where the machine is at exp(-t/(c tau)). The difference is largest at
t = tau c ln(c) / (c - 1) and equals c**(-1/(c-1)) - c**(-c/(c-1)).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from thermal.export import sfan_export as se  # noqa: E402

RUN = "sfan__v3d-rpos__C__oracle__dg-slew1__s{seed}"
ONNX = REPO_ROOT / "reports" / "export" / "rpos" / "sfan_v3d_rpos_s{seed}_fp32.onnx"
COOLANT_C = (20.0, 40.0, 60.0, 80.0)
AMBIENT_C = 25.0


def bound(c: float) -> dict[str, float]:
    return {"c": c, "largest_share_of_the_excess": c ** (-1.0 / (c - 1.0)) - c ** (-c / (c - 1.0)),
            "at_t_over_tau": c * math.log(c) / (c - 1.0)}


def main() -> int:
    names = list(se.RAW_SENSOR_NAMES)
    out = {"tool": "scripts/26_standstill_constants.py", "ambient_c": AMBIENT_C, "seeds": {},
           "bound": [bound(2.0), bound(3.0)]}
    slowest = []
    for seed in (0, 1, 2):
        model = se.load_sfan(REPO_ROOT / "reports" / "runs" / RUN.format(seed=seed))
        consts = se.m55_constants(model)
        ref = se.M55Reference(consts)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        sess = ort.InferenceSession(str(ONNX).format(seed=seed), opts, providers=["CPUExecutionProvider"])
        tau0 = np.exp(np.asarray(ref.log_tau0, dtype=np.float64))
        rows = []
        for tc in COOLANT_C:
            raw = np.zeros((1, len(names)))
            raw[0, names.index("coolant")] = tc
            raw[0, names.index("ambient")] = AMBIENT_C
            fe = se.front_end(raw, consts)
            res = sess.run(None, {"phi": fe["phi32"], "state_tokens": np.zeros((1, ref.layout.n_tokens), np.float32)})
            g = dict(zip([o.name for o in sess.get_outputs()], res))["g"].ravel().astype(np.float64)
            tau = np.exp(np.asarray(ref.log_tau0, dtype=np.float64) + np.asarray(ref.beta, dtype=np.float64) * g)
            rows.append({"coolant_c": tc, "tau_min": [round(float(x) / 60.0, 3) for x in tau],
                         "ratio_to_nominal": [round(float(x), 3) for x in tau / tau0]})
            slowest.append(float(tau.max()) / 60.0)
        out["seeds"][str(seed)] = {"run": RUN.format(seed=seed), "tau0_min": [round(float(x) / 60.0, 3) for x in tau0],
                                   "standstill": rows}
    out["slowest_standstill_tau_min"] = {"min": round(min(slowest), 1), "max": round(max(slowest), 1)}
    out["hours_for_five_slowest_time_constants"] = {"min": round(5 * min(slowest) / 60.0, 2),
                                                    "max": round(5 * max(slowest) / 60.0, 2),
                                                    "remaining_share": math.exp(-5.0)}
    json.dump(out, sys.stdout, indent=1)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
