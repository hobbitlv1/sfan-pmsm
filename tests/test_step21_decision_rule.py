"""Step 21: scripts/21_decision_rule.py -- the rate at which the §34 larger-sd rule declares a difference.
The rule on hand cases (the boundary is 'indistinguishable', as in the project's verdict functions), the closed forms
against the simulation, determinism, the count of verdict cells on a small table, and the agreement of the rule with
the step-20 verdict function."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


def _load(name: str, stem: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{stem}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s21 = _load("s21_decision_rule", "21_decision_rule")


def test_rule_on_hand_cases():
    a = np.array([[1.0, 2.0, 3.0]])                      # mean 2, population sd sqrt(2/3) = 0.8165
    assert s21.declares(a, a + 0.5).tolist() == [0]      # inside the larger sd
    assert s21.declares(a, a + 1.0).tolist() == [-1]     # a lower beyond it
    assert s21.declares(a + 1.0, a).tolist() == [1]
    flat = np.array([[1.0, 1.0, 1.0]])                   # difference 0 and threshold 0: the boundary is
    assert s21.declares(flat, flat).tolist() == [0]      # indistinguishable (|d| <= threshold)
    assert s21.declares(flat, flat + 0.25).tolist() == [-1]
    wide = np.array([[0.0, 3.0, 6.0]])                   # mean 3, sd 2.449: the larger sd governs
    assert s21.declares(a, wide).tolist() == [0]
    assert s21.declares_const(a, 2.5).tolist() == [0]
    assert s21.declares_const(a, 3.0).tolist() == [-1]
    assert s21.declares_const(a, 1.0).tolist() == [1]


def test_closed_forms():
    assert s21.closed_form_two_arms() == pytest.approx(0.29251, abs=1e-5)
    assert s21.closed_form_one_arm() == pytest.approx(0.29289, abs=1e-5)


def test_simulation_matches_the_closed_forms():
    two = s21.simulate(400_000, seed=3)
    one = s21.simulate(400_000, seed=4, one_arm=True)
    assert abs(two["rate_any"] - s21.closed_form_two_arms()) < 5 * two["se_any"]
    assert abs(one["rate_any"] - s21.closed_form_one_arm()) < 5 * one["se_any"]
    assert abs(two["rate_a_lower"] - two["rate_a_higher"]) < 5 * two["se_any"]
    assert two["rate_any"] == pytest.approx(two["rate_a_lower"] + two["rate_a_higher"])


def test_simulation_is_deterministic_and_ordered():
    assert s21.simulate(50_000, seed=7) == s21.simulate(50_000, seed=7)
    assert s21.simulate(50_000, seed=7) != s21.simulate(50_000, seed=8)
    rates = [s21.simulate(100_000, seed=9, delta=d)["rate_a_lower"] for d in (0.0, 1.0, 2.0, 3.0)]
    assert rates == sorted(rates) and rates[-1] > 0.95
    with pytest.raises(ValueError):
        s21.simulate(0, seed=1)
    with pytest.raises(ValueError):
        s21.simulate(10, seed=1, noise="cauchy")


def test_agrees_with_the_step20_verdict():
    s20 = _load("s20_rwth_oof_for_s21", "20_rwth_oof")
    rng = np.random.default_rng(5)
    word = {-1: "better", 0: "indistinguishable", 1: "worse"}
    for _ in range(200):
        a, b = rng.standard_normal(3), 0.7 + rng.standard_normal(3)
        got = s20.verdict({"mean": a.mean(), "sd": a.std()}, {"mean": b.mean(), "sd": b.std()})["class"]
        assert got == word[int(s21.declares(a[None], b[None])[0])]


def test_count_verdict_cells():
    tex = r"""
\begin{table}[H]
\caption{One.\label{tab:one}}
\begin{tabularx}{\textwidth}{lCC}
\toprule
\textbf{row} & \textbf{a} & \textbf{verdict}\\
\midrule
x & 1.0 $\pm$ 0.1 & \textbf{better} \\
y & 2.0 & indist. / worse \\
z & 3.0 & tie / mixed \\
w & 4.0 & better than the reference \\
\bottomrule
\end{tabularx}
\end{table}
\begin{table}[H]
\caption{Two.\label{tab:two}}
\begin{tabular}{ll}
u & no verdict here \\
\end{tabular}
\end{table}
"""
    got = s21.count_verdict_cells(tex)
    assert got["per_table"] == {"tab:one": {"cells": 3, "verdicts": 4}}
    assert (got["tables"], got["cells"], got["verdicts"]) == (1, 3, 4)


def test_build_and_render(tmp_path):
    doc = s21.build(trials=20_000, seed=1, manuscript=None)
    assert set(doc["cases"]) == {c[0] for c in s21.CASES} and "verdict_cells" not in doc
    text = s21.render(doc)
    assert "1 - 2/sqrt(3) + 1/sqrt(5) = 0.2925" in text and "| two arms, equal means" in text
    assert s21.main(["--trials", "20000", "--out", str(tmp_path / "r"), "--manuscript", str(tmp_path / "none.tex")]) == 0
    assert (tmp_path / "r.json").is_file() and (tmp_path / "r.md").is_file()
