#!/usr/bin/env python
"""Step 26 (first revision, reviewer 1 comment 2): where the stored state ends after a long standstill.

    python -I -B scripts/26_standstill_idle_limit.py

For the three fold-C checkpoints of the headline form a cold state (loss states and corrections zero, boundary states
at the boundary temperature) is held with idle inputs and constant coolant and ambient temperatures, by the same
chained closed-form hold as the stored-state restart (``saved_state.hold_idle``, boundary held), for 12, 24 and 48
hours. The output after 48 hours is the estimator's own steady state at standstill. It is compared with the output of
the cold state, which is the boundary temperature for all four targets.

No dataset is opened and nothing is fitted. The checkpoints are those of the scenario study: their ``model.pt`` must
have the SHA-256 that ``reports/step26_standstill_scenarios.json`` records, or the script stops.

Writes ``reports/step26_idle_limit.json`` and ``reports/step26_idle_limit.md``.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from thermal.data.features import physical_scaling_stats  # noqa: E402
from thermal.eval import saved_state as ss  # noqa: E402

RECORD = REPO / "reports/step26_standstill_scenarios.json"
OUT_JSON = REPO / "reports/step26_idle_limit.json"
OUT_MD = REPO / "reports/step26_idle_limit.md"
BOUNDARY_C = ((20.0, 25.0), (40.0, 25.0), (60.0, 25.0), (80.0, 25.0), (25.0, 25.0))   # (coolant, ambient)
HOLD_STEPS = (86400, 172800, 345600)                                                   # 12, 24 and 48 h at 0.5 s
TARGETS = ("rotor", "winding", "tooth", "yoke")


def load_s26():
    spec = importlib.util.spec_from_file_location("s26_scenarios", REPO / "scripts/26_standstill_scenarios.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["s26_scenarios"] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    s26 = load_s26()
    rec = json.loads(RECORD.read_text())
    want = {int(e["seed"]): e for e in rec["files"]["estimators"]}
    torch.set_num_threads(2)
    stats = physical_scaling_stats()
    cases = []
    with torch.no_grad():
        for seed in (0, 1, 2):
            run = want[seed]["run"]
            pt = REPO / "reports" / run / "model.pt" if not run.startswith("reports") else REPO / run / "model.pt"
            if not pt.exists():
                pt = next((REPO / "reports" / "runs").glob(f"sfan__v3d-rpos__C__oracle__dg-slew1__s{seed}/model.pt"))
            sha = hashlib.sha256(pt.read_bytes()).hexdigest()
            if sha != want[seed]["model_pt_sha256"]:
                print(f"refused: model.pt of seed {seed} is not the checkpoint of the scenario study", file=sys.stderr)
                return 2
            model = s26.load_estimator(seed)
            model = model[0] if isinstance(model, tuple) else model
            for tc, ta in BOUNDARY_C:
                phi = torch.as_tensor(ss.idle_phi_rows([tc], [ta], stats), dtype=torch.float32)
                st0 = model.init_state(phi, torch.tensor([tc]), torch.tensor([ta]), "cold")
                y0 = model.output_of_state(st0)[0].double().numpy()
                outs = s26.estimator_outputs(model, st0, stats, HOLD_STEPS, tc, ta)
                held = s26.hold_ladder(model, st0, stats, [HOLD_STEPS[-1]], tc, ta)[HOLD_STEPS[-1]]
                y12, y24, y48 = (np.asarray(outs[n], dtype=np.float64) for n in HOLD_STEPS)
                cases.append({"seed": seed, "coolant": tc, "ambient": ta, "model_pt_sha256": sha,
                              "cold_output": y0.tolist(), "after_12_h": y12.tolist(), "after_48_h": y48.tolist(),
                              "limit_minus_cold": (y48 - y0).tolist(),
                              "largest_change_24_to_48_h": float(np.abs(y48 - y24).max()),
                              "largest_change_12_to_48_h": float(np.abs(y48 - y12).max()),
                              "largest_loss_state_at_the_limit": float(held.s.max()),
                              "smallest_loss_state_at_the_limit": float(held.s.min())})
    d = np.array([c["limit_minus_cold"] for c in cases])
    doc = {"what": "the estimator's own steady state at standstill against the cold state at the same boundary temperatures",
           "time": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "boundary_c": [list(b) for b in BOUNDARY_C],
           "hold_steps": list(HOLD_STEPS), "targets": list(TARGETS), "cases": cases}
    OUT_JSON.write_text(json.dumps(doc, indent=1))

    L = ["# Step 26: the stored state after a long standstill (the estimator's own steady state at standstill)", "",
         f"Written {doc['time']} by `scripts/26_standstill_idle_limit.py`. No dataset is opened, nothing is fitted. The three "
         "checkpoints are those of the scenario study (the SHA-256 of each `model.pt` equals the one in "
         "`reports/step26_standstill_scenarios.json`).", "",
         "A cold state (loss states and corrections zero, boundary states at the boundary temperature) is held with idle "
         "inputs and constant coolant and ambient temperatures by the chained closed-form hold of the stored-state restart. "
         "The cold state's output is the boundary temperature for all four targets. The output after 48 hours is the "
         "steady state at standstill: it is where every stored state ends, whatever it was at key-off.", "",
         "| seed | coolant | ambient | boundary temperature | steady state minus boundary temperature: rotor | winding | tooth | yoke | largest loss state there |",
         "|---|---|---|---|---|---|---|---|---|"]
    for c in cases:
        lm = c["limit_minus_cold"]
        L.append(f"| {c['seed']} | {c['coolant']:.0f} | {c['ambient']:.0f} | {c['cold_output'][0]:.2f} | {lm[0]:.2f} | {lm[1]:.2f} | "
                 f"{lm[2]:.2f} | {lm[3]:.2f} | {c['largest_loss_state_at_the_limit']:.3f} |")
    L += ["", "Read from the table:", ""]
    hot = np.array([c["limit_minus_cold"] for c in cases if c["coolant"] != c["ambient"]])
    eq = np.array([c["limit_minus_cold"] for c in cases if c["coolant"] == c["ambient"]])
    L.append(f"- Coolant 20 to 80 degrees with the ambient at 25 degrees, three seeds: the rotor output of the steady state lies "
             f"between {-hot[:, 0].min():.1f} K below and {hot[:, 0].max():.1f} K above the boundary temperature "
             f"({hot[:, 0].min():.2f} to {hot[:, 0].max():.2f} K). Over all four outputs: {hot.min():.2f} to {hot.max():.2f} K "
             f"({-hot.min():.1f} K below to {hot.max():.1f} K above).")
    L.append(f"- Coolant and ambient both at 25 degrees, where a machine at rest is at 25 degrees: the rotor output of the steady "
             f"state is {eq[:, 0].min():.2f} to {eq[:, 0].max():.2f} K above it ({eq[:, 0].min():.1f} to {eq[:, 0].max():.1f} K). "
             f"The three stator outputs: {eq[:, 1:].min():.2f} to {eq[:, 1:].max():.2f} K.")
    L.append(f"- The loss states at the steady state are not zero: the largest is {max(c['largest_loss_state_at_the_limit'] for c in cases):.3f} "
             f"(on a scale from 0 to 1), the smallest {min(c['smallest_loss_state_at_the_limit'] for c in cases):.3f}.")
    L.append(f"- Settled: the largest change of any output between 12 and 48 hours is "
             f"{max(c['largest_change_12_to_48_h'] for c in cases):.4f} K, between 24 and 48 hours "
             f"{max(c['largest_change_24_to_48_h'] for c in cases):.4f} K.")
    L.append("")
    L.append("So the restart after a long standstill does not equal a cold start. It equals this steady state, which the "
             "learned loss channels and the correction, both not zero at standstill, place away from the boundary temperature.")
    L.append("")
    OUT_MD.write_text("\n".join(L))
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
