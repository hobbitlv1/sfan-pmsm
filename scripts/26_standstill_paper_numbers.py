#!/usr/bin/env python3
"""The numbers of the standstill scenario study (step 26) as the article and its supplement quote them.

    .venv/bin/python -I -B scripts/26_standstill_paper_numbers.py [--tex-rows FILE]

Every value is computed here from the record of the one run, ``reports/step26_standstill_scenarios.json``, and written
to ``reports/step26_paper_numbers.md``, which the number check of the article reads. Nothing is run again: no model and
no session is loaded. With ``--tex-rows`` the body of the supplement's table is written as LaTeX rows.

Two conventions, both named in the output. A statistic over all 63 key-off moments of one kind is the record's own:
per seed over the moments, then the mean over the three seeds. A statistic over a subset of the moments (the rotor
below or above the coolant temperature, traces that end above their key-off value) is taken on the output averaged
over the three seeds, because the subset is a property of the moment and not of the seed.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
REC = REPO / "reports/step26_standstill_scenarios.json"
OUT = REPO / "reports/step26_paper_numbers.md"


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex-rows", type=Path, default=None)
    args = ap.parse_args(argv[1:])

    r = json.loads(REC.read_text())
    g = r["grids"]
    hs = [int(h) for h in g["hold_steps"]]
    ts = float(g["ts_s"])
    pos = {h: i for i, h in enumerate(hs)}
    Ts = [int(t) for t in g["T_part_a_min"]]
    Cs = [int(c) for c in g["c"] if int(c) != 1]
    F = int(g["conservative_factor"])

    def col(T: float, div: int = 1) -> int:
        n = T * 60.0 / ts / div
        assert abs(n - round(n)) < 1e-9 and int(round(n)) in pos, (T, div)
        return pos[int(round(n))]

    inst = r["instants"]
    A = r["part_a"]["per_seed_instant_outputs"]
    assert r["part_a"]["outputs_order"][0] == "pm" and len(A) == 3
    for seed in A:
        assert [(e["pid"], e["kind"], e["k"]) for e in seed] == [(e["pid"], e["kind"], e["k"]) for e in inst]
    Y = np.array([[row["outputs"] for row in seed] for seed in A], dtype=np.float64)[:, :, :, 0]   # [seed, moment, hold]
    ym = Y.mean(axis=0)                                                                            # [moment, hold]
    kind = np.array([e["kind"] for e in inst])
    pid = np.array([e["pid"] for e in inst])
    pm = np.array([e["temps"]["pm"] for e in inst])
    cool = np.array([e["coolant"] for e in inst])
    amb = np.array([e["ambient"] for e in inst])
    hot4 = np.array([max(e["temps"].values()) for e in inst])
    below = pm < cool
    K = {"H": kind == "H", "D": kind == "D"}

    def prod(c: int, T: int, y: np.ndarray = Y) -> np.ndarray:
        return y[..., col(T)] - y[..., col(T, c)]

    def cons(c: int, T: int, y: np.ndarray = Y) -> np.ndarray:
        return y[..., col(T, F)] - y[..., col(T, c)]

    def stats(e: np.ndarray, m: np.ndarray) -> tuple[float, float, float]:
        """The record's convention: per seed (mean, most negative, most positive) over the moments, then the seed mean."""
        v = e[:, m]
        return float(v.mean(1).mean()), float(v.min(1).mean()), float(v.max(1).mean())

    # the record's own summary must be reproduced exactly by the formulas above
    S = r["part_a"]["summary"]
    for rule, fn in (("product", prod), ("conservative", cons)):
        for k in ("H", "D"):
            for c in [int(c) for c in g["c"]]:
                for T in Ts:
                    rec = S[rule][k]["rotor"][f"c{c}"][f"T{T:g}"]["mean_over_seeds"]
                    mine = stats(fn(c, T), K[k])
                    assert all(abs(a - rec[q]) < 1e-9 for a, q in zip(mine, ("mean", "min", "max"))), (rule, k, c, T)

    L: list[str] = []
    add = L.append
    add("# Numbers of the standstill scenario study (step 26) as quoted in the article and in its supplement")
    add("")
    add("Computed by `scripts/26_standstill_paper_numbers.py` from `reports/step26_standstill_scenarios.json` "
        f"(run of {r['time']} at commit {r['git_commit'][:7]}). Nothing was run again. The summary of the record was "
        "reproduced from its per-moment outputs before any number below was written.")
    add("")
    add("Conventions. Over all 63 moments of a kind: per seed over the moments, then the mean of the three seeds (the "
        "record's own summary). Over a subset of the moments: on the output averaged over the three seeds.")
    add("")
    ses = r["sessions"]
    add("## Sessions, moments, grid")
    add("")
    add(f"- Fold {ses['fold']}: {len(ses['train'])} training sessions and {len(ses['val'])} validation session, "
        f"{len(ses['train']) + len(ses['val'])} sessions. Test sessions never loaded: {len(ses['test_refused_never_loaded'])}.")
    add(f"- Key-off moments: {int(K['H'].sum())} moments H (hottest measured rotor) and {int(K['D'].sum())} moments D "
        f"(largest measured winding-minus-rotor difference), after the first {g['skip_min']:g} min of each session, "
        f"{len(inst)} in all. Three seeds.")
    add(f"- Factors c: {', '.join(str(c) for c in Cs)}. Off-times: {', '.join(str(t) for t in Ts)} min "
        f"({Ts[-1] // 60} h). Conservative rule: the stored state advanced over T / {F}. Hold lengths recorded: {len(hs)}, "
        f"from 0 to {hs[-1] * ts / 3600:g} h.")
    for k in ("D", "H"):
        m = K[k] & below
        add(f"- Moments {k} with the measured rotor below the coolant temperature: {int(m.sum())} of {int(K[k].sum())} "
            f"(coolant {cool[m].min():.1f} to {cool[m].max():.1f} degrees, rounded {cool[m].min():.0f} to {cool[m].max():.0f}). "
            f"Below the ambient temperature: {int((K[k] & (pm < amb)).sum())}. Rotor above both: {int((K[k] & ~below & ~(pm < amb)).sum())}.")
    add("")

    add("## The restart of the article (the stored state advanced over T) against the scenario, rotor")
    add("")
    for k in ("H", "D"):
        for c in Cs:
            cells = {T: stats(prod(c, T), K[k]) for T in Ts}
            t_mean = min(Ts, key=lambda T: cells[T][0])
            t_min = min(Ts, key=lambda T: cells[T][1])
            add(f"- Moments {k}, c = {c}: largest mean under-estimate {-cells[t_mean][0]:.2f} K ({-cells[t_mean][0]:.1f}, "
                f"whole kelvin {-cells[t_mean][0]:.0f}) at {t_mean} min. Largest under-estimate {-cells[t_min][1]:.2f} K "
                f"({-cells[t_min][1]:.1f}, whole kelvin {-cells[t_min][1]:.0f}) at {t_min} min.")
    add("")
    add("After 12 hours (720 min):")
    add("")
    for c in Cs:
        h = stats(prod(c, 720), K["H"])
        d = stats(prod(c, 720), K["D"])
        big = max(abs(x) for x in h[1:] + d[1:])
        add(f"- c = {c}: moments H mean {h[0]:.2f}, most negative {h[1]:.2f}, most positive {h[2]:.2f} K. Moments D "
            f"mean {d[0]:.2f}, most negative {d[1]:.2f}, most positive {d[2]:.2f} K. Largest size over both kinds "
            f"{big:.2f} K ({big:.1f}).")
    add("")

    add("## Errors of the other sign (the restart above the scenario), by subset, output averaged over the seeds")
    add("")
    up = ym[:, -1] > ym[:, 0]
    grid = [(c, T) for c in Cs for T in Ts]

    def top(mask: np.ndarray, fn=prod, sign: float = 1.0, cs=None) -> tuple[float, int, int]:
        best = (-math.inf, 0, 0)
        for c, T in ([(c, T) for c in cs for T in Ts] if cs else grid):
            v = float((sign * fn(c, T, ym)[mask]).max())
            if v > best[0]:
                best = (v, c, T)
        return best

    add(f"- Traces at moments D that end above their key-off value after 12 h: {int((up & K['D']).sum())} "
        f"(sessions {', '.join(str(p) for p in sorted(pid[up & K['D']]))}), all with the rotor below the coolant: "
        f"{bool(below[up & K['D']].all())}. At moments H: {int((up & K['H']).sum())}.")
    fall = (ym[:, :1] - ym).max(axis=1)
    add(f"- Their first fall below the key-off value: {fall[up & K['D']].min():.1f} to {fall[up & K['D']].max():.1f} K.")
    v, c, T = top(up & K["D"])
    i = int(np.where(up & K["D"])[0][np.argmax(prod(c, T, ym)[up & K["D"]])])
    add(f"- Largest error of the other sign: {v:.2f} K ({v:.1f}) at c = {c}, {T} min, session {pid[i]} (measured rotor "
        f"{pm[i]:.1f}, coolant {cool[i]:.1f}, winding {inst[i]['temps']['stator_winding']:.1f} degrees). Its trace: "
        f"{ym[i, 0]:.2f} at key-off, {ym[i, col(5)]:.2f} at 5 min, {ym[i, col(15)]:.2f} at 15 min, "
        f"{ym[i, col(120)]:.2f} at 120 min, {ym[i, col(720)]:.2f} at 12 h.")
    v, c, T = top(K["D"] & ~up)
    add(f"- Largest error of the other sign at the other moments D (traces that end below their key-off value): "
        f"{v:.2f} K ({v:.1f}) at c = {c}, {T} min.")
    for k in ("D", "H"):
        for name, m in (("rotor below the coolant", K[k] & below), ("rotor above both boundary temperatures", K[k] & ~below)):
            v, c, T = top(m)
            add(f"- Moments {k}, {name} (n = {int(m.sum())}): largest error of the other sign {v:.2f} K ({v:.1f}) "
                f"at c = {c}, {T} min.")
    add("")

    add(f"## The conservative rule (the stored state advanced over T / {F}), rotor")
    add("")
    for k in ("H", "D"):
        cells = {T: stats(cons(1, T), K[k]) for T in Ts}
        t_mean = max(Ts, key=lambda T: cells[T][0])
        t_max = max(Ts, key=lambda T: cells[T][2])
        add(f"- Against a machine that cools as assumed (c = 1), moments {k}: largest mean over-estimate "
            f"{cells[t_mean][0]:.2f} K ({cells[t_mean][0]:.1f}, whole kelvin {cells[t_mean][0]:.0f}) at {t_mean} min, "
            f"largest over-estimate {cells[t_max][2]:.2f} K ({cells[t_max][2]:.1f}, whole kelvin {cells[t_max][2]:.0f}) "
            f"at {t_max} min. It is the error of the restart at c = {F} with the sign turned.")
    c_cons = [1] + [c for c in Cs if c < F]
    for k in ("D", "H"):
        for name, m in (("rotor below the coolant", K[k] & below), ("rotor above both boundary temperatures", K[k] & ~below)):
            v, c, T = top(m, fn=cons, sign=-1.0, cs=c_cons)
            add(f"- Largest under-estimate, moments {k}, {name}: {v:.2f} K ({v:.1f}) at c = {c}, {T} min.")
    for c in c_cons:
        v, _, T = top(K["D"], fn=cons, sign=-1.0, cs=[c])
        add(f"- Largest under-estimate at the moments D for c = {c}: {v:.2f} K at {T} min.")
    add("")

    add("## The estimator's own zero-input rotor output after key-off")
    add("")
    rise_s = (Y - Y[:, :, :1]).max(axis=2)            # [seed, moment]: each seed's largest rise above the key-off value
    rise = rise_s.mean(axis=0)
    t_rise = np.array(hs)[(ym - ym[:, :1]).argmax(axis=1)] * ts / 60.0
    for k in ("D", "H"):
        m = K[k] & ~below
        j = int(np.where(m)[0][np.argmax(rise[m])])
        add(f"- Moments {k} with the rotor above both boundary temperatures (n = {int(m.sum())}): largest rise above the "
            f"key-off value, mean over the seeds of each seed's largest rise over the {len(hs)} hold lengths, at most "
            f"{rise[m].max():.2f} K ({rise[m].max():.1f}), above 0.1 K in {int((rise[m] > 0.1).sum())} moments, mean "
            f"{rise[m].mean():.2f} K. Worst seed {rise_s[:, m].max():.2f} K ({rise_s[:, m].max():.1f}). "
            f"Time of the largest rise of the mean output at that moment: {t_rise[j]:g} min.")
    add("")

    add("## Measured temperatures at the key-off moments")
    add("")
    for k in ("D", "H"):
        d = hot4[K[k]] - pm[K[k]]
        bmax = np.maximum(cool[K[k]], amb[K[k]])
        add(f"- Moments {k}: hottest of the four measured temperatures minus the rotor, median {np.median(d):.1f} K "
            f"(whole kelvin {np.median(d):.0f}), at most {d.max():.1f} K (whole kelvin {d.max():.0f}). Coolant or ambient "
            f"above the hottest of the four: {int((bmax > hot4[K[k]]).sum())} moments (the nearest is "
            f"{(hot4[K[k]] - bmax).min():.1f} K below).")
    add("")

    add("## The check of the four-node network as a scenario machine (part B, not used)")
    add("")
    gate = r["check"]["gate"]
    ps = gate["per_seed"]
    add(f"- {ps[0]['n_events']} bench standstills. Mean absolute rotor error per standstill, averaged over the standstills: "
        f"{', '.join(format(p['event_mean_mae'], '.2f') for p in ps)} K for the three seeds, mean "
        f"{gate['gate_value_k']:.2f} K against the gate of {gate['gate_threshold_k']:.1f} K. Passed: {gate['passed']}.")
    add(f"- Largest absolute errors {', '.join(format(p['max_abs'], '.1f') for p in ps)} K.")
    add(f"- {r['part_b_status']}.")
    add("")

    add("## Worst of the four outputs (the record's summary), restart of the article")
    add("")
    W = S["product"]
    for k, c, T in (("H", 2, 5), ("H", 8, 5), ("D", 2, 5), ("D", 8, 5)):
        w = W[k]["worst4"][f"c{c}"][f"T{T:g}"]["mean_over_seeds"]
        add(f"- Moments {k}, c = {c}, {T} min: mean {w['mean']:.2f}, most negative {w['min']:.2f} K "
            f"(size {-w['min']:.2f}, whole kelvin {-w['min']:.0f}).")
    add("")

    add("## One lag (analytic)")
    add("")
    for c in Cs:
        add(f"- c = {c}: largest size of the error {(c - 1) * c ** (-c / (c - 1)):.3f} of the excess at key-off, at "
            f"T = {c * math.log(c) / (c - 1):.2f} time constants.")
    add("")
    OUT.write_text("\n".join(L))
    print("\n".join(L))

    if args.tex_rows is not None:
        rows: list[str] = []
        names = {"H": "moments H: the hottest measured rotor of each session",
                 "D": "moments D: the largest measured winding-minus-rotor difference of each session"}
        for bi, k in enumerate(("H", "D")):
            if bi:
                rows.append(r"\midrule")
            rows.append(rf"\multicolumn{{{len(Ts) + 2}}}{{l}}{{\rev{{\emph{{{names[k]}}}}}}} \\")
            for c in Cs:
                for q, label in (("mean", "mean"), ("min", "most negative"), ("max", "most positive")):
                    vals = [S["product"][k]["rotor"][f"c{c}"][f"T{T:g}"]["mean_over_seeds"][q] for T in Ts]
                    cells = " & ".join(r"\rev{" + (f"$-${-v:.2f}" if round(v, 2) < 0 else f"{abs(v):.2f}") + "}" for v in vals)
                    head = rf"\rev{{{c}}}" if q == "mean" else ""
                    rows.append(rf"{head} & \rev{{{label}}} & {cells} \\")
        args.tex_rows.write_text("\n".join(rows) + "\n")
        print(f"\nLaTeX rows written to {args.tex_rows}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
