"""Step 17: the size ladder of the step-16 default model (``sfan_runner.STEP17_VARIANTS``), its jobs file,
the f0-rest initializer per rung (``scripts/15_f0_rest.py train-one --max-params``) and the training samples per
parameter (``scripts/17_samples_per_param.py``). The registry resolves to the pre-registered effective parameter and
state counts with the pole grid re-derived per K, every spec resolves to its primary folder through the training
script's ``--print-name`` (the dry-run mechanism), the dense5 f0 follows the rung (widths, count, the 500 cap lifted only
on request, save / load, a tiny distillation), the samples-per-parameter script is checked on a synthetic CSV and its
stored output against the plan's numbers, and a truncated real-data smoke run of the smallest rung writes its folders
(skipped without the cache; validation / HPO sessions only, no test session)."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from thermal.data.load import REPO_ROOT, load_config
from thermal.models.sfan_init import F0Init, collect_samples, f0_config_of, load_f0_yaml, predict_f0, train_f0

from test_step11_init import _profile
from test_sfan import randomize_

F0_YAML = REPO_ROOT / "configs" / "init" / "f0.yaml"
JOBS = REPO_ROOT / "reports" / "runs" / "_matrix" / "step17_size.jobs"
SPP_JSON = REPO_ROOT / "reports" / "step17_samples_per_param.json"

#: rung: (K, J, loss_hidden, dense_hidden, effective parameters, states, dense5 f0 parameters); the specification table
RUNGS: dict[str, tuple[int, int, int, int, int, int, int]] = {
    "xs": (4, 3, 8, 5, 408, 30, 212),
    "s": (6, 4, 12, 8, 775, 45, 289),
    "m": (8, 4, 16, 10, 1097, 55, 337),
    "l": (8, 8, 24, 16, 2341, 91, 549),
    "xl": (12, 8, 32, 24, 4281, 127, 741),
    "xxl": (16, 10, 48, 32, 8223, 197, 1135),
}
DEFAULT = (8, 6, 16, 10, 1355, 73, 443)
FOLDS = ("C", "A_prime", "B_prime")


def _load(name: str, rel: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _model(variant: str, seed: int = 0):
    from thermal.train.sfan_runner import RunSpec, build_model

    torch.manual_seed(seed)
    return build_model(RunSpec.from_variant(variant))


def _f0_cfg(**over):
    return f0_config_of(load_f0_yaml(F0_YAML), "dense5-sp-rest", None, **over)


# ------------------------------------------------------------------------------------------------
# registry
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("rung", list(RUNGS))
def test_registry_counts(rung):
    from thermal.train.sfan_runner import STEP17_VARIANTS, VARIANTS, RunSpec, model_config_dict

    K, J, lh, dh, n_eff, n_state, _ = RUNGS[rung]
    name = f"s17-size-{rung}"
    assert name in STEP17_VARIANTS and VARIANTS[name] is STEP17_VARIANTS[name]
    s = RunSpec.from_variant(name)
    assert (s.epochs, s.min_epochs, s.loss, s.init_train) == (800, 800, "configs/loss/v1.yaml", "oracle")
    assert s.model_yaml == "configs/model/sfan_v3d_rpos.yaml"
    assert s.model == {"K": K, "J": J, "loss_hidden": lh, "dense_hidden": dh, "tau0_init_s": None}
    # the spec differs from the step-16 default (whose jobs pass --min-epochs 800) only by its name and the size keys
    a, b = RunSpec.from_variant("v3d-rpos", min_epochs=800).as_dict(), s.as_dict()
    assert {k for k in a if a[k] != b[k]} == {"variant", "model"}
    assert model_config_dict(s)["tau0_init_s"] is None
    assert s.eval_inits == [("oracle", "oracle-lsq"), ("cold", "cold"), ("oracle-pm", "oracle-pm")]
    assert s.primary_name == f"sfan__{name}__C__oracle__dg-slew1__s0"
    m = _model(name)
    c = m.cfg
    assert (c.K, c.J, c.loss_hidden, c.dense_hidden, c.R_init_total_k) == (K, J, lh, dh, 16.0)
    assert m.param_counts()["total"] == n_eff and m.n_state == n_state == K * J + K + 5 + (J + 1) + 5
    tau = np.asarray(c.tau0_init_s)
    assert tau.size == K and tau[0] == pytest.approx(30.0) and tau[-1] == pytest.approx(2400.0)
    assert np.allclose(np.diff(np.log(tau)), math.log(80.0) / (K - 1))          # log-spaced over 30-2,400 s
    assert c.tau0_span_s == (30.0, 2400.0)


def test_registry_default_unchanged_and_order():
    from thermal.train.sfan_runner import STEP17_VARIANTS, RunSpec

    assert list(STEP17_VARIANTS) == [f"s17-size-{r}" for r in RUNGS]
    m = _model("v3d-rpos")
    K, J, lh, _, n_eff, n_state, _ = DEFAULT
    assert (m.cfg.K, m.cfg.J, m.cfg.loss_hidden) == (K, J, lh)
    assert m.param_counts()["total"] == n_eff and m.n_state == n_state
    assert RunSpec.from_variant("v3d-rpos").model == {}
    # ordered by size
    sizes = [_model(v).param_counts()["total"] for v in STEP17_VARIANTS]
    assert sizes == sorted(sizes) and sorted(sizes + [n_eff]) == [408, 775, 1097, 1355, 2341, 4281, 8223]


@pytest.mark.parametrize("fold", FOLDS)
def test_print_name_resolves(fold, capsys):
    """``scripts/02b_train_sfan.py --print-name`` (the launcher's per-job resolution) for every rung."""
    tr = _load("step02b_train_sfan_under_test", "scripts/02b_train_sfan.py")
    for rung in RUNGS:
        assert tr.main(["--variant", f"s17-size-{rung}", "--fold", fold, "--seed", "2", "--min-epochs", "800",
                        "--print-name"]) == 0
        assert capsys.readouterr().out.strip() == f"sfan__s17-size-{rung}__{fold}__oracle__dg-slew1__s2"


def test_jobs_file():
    """The 54 GPU jobs (gitignored file: skipped when absent): six rungs x C, A', B' x seeds 0-2, min_epochs 800, fold
    C first; every spec resolves to its rung's effective parameter count."""
    if not JOBS.exists():
        pytest.skip(f"{JOBS} absent (untracked)")
    from thermal.train.sfan_runner import RunSpec

    lines = [x.strip() for x in JOBS.read_text(encoding="utf-8").splitlines()]
    jobs = [x.split() for x in lines if x and not x.startswith("#")]
    assert len(jobs) == 54
    keys = []
    for a in jobs:
        assert a[0::2] == ["--variant", "--fold", "--seed", "--min-epochs"] and a[7] == "800"
        keys.append((a[1], a[3], int(a[5])))
    assert sorted(keys) == sorted((f"s17-size-{r}", f, s) for r in RUNGS for f in FOLDS for s in (0, 1, 2))
    assert [k[1] for k in keys] == ["C"] * 18 + ["A_prime"] * 18 + ["B_prime"] * 18
    names = set()
    for v, f, s in keys:
        spec = RunSpec.from_variant(v, fold=f, seed=s, min_epochs=800)
        names.add(spec.primary_name)
        assert (spec.epochs, spec.min_epochs) == (800, 800)
    assert len(names) == 54
    for r, (*_, n_eff, _, _) in RUNGS.items():
        assert _model(f"s17-size-{r}").param_counts()["total"] == n_eff


# ------------------------------------------------------------------------------------------------
# f0-rest per rung (36.11 recipe: dense5-sp-rest, temps all, hidden 5, 1,500 iterations)
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("rung", list(RUNGS) + ["default"])
def test_f0_dense5_follows_the_rung(rung, tmp_path):
    K, J, *_, n_f0 = DEFAULT if rung == "default" else RUNGS[rung]
    m = _model("v3d-rpos" if rung == "default" else f"s17-size-{rung}")
    base = _f0_cfg()
    assert (base.kind, base.hidden, base.temps, base.iterations, base.t0_zero_frac, base.max_params) == \
        ("dense", 5, "all", 1500, 0.33, 500)
    n_in, n_out = 4 + 14 + J, K * J + 5
    assert n_f0 == 5 * (n_in + 1) + 6 * n_out                                  # (n_in + 1) h + (h + 1) n_out, h = 5
    if n_f0 > 500:                                                             # l / xl / xxl: the YAML's cap refuses
        with pytest.raises(ValueError, match="max_params 500"):
            F0Init(base, m)
    f0 = F0Init(_f0_cfg(max_params=n_f0), m) if n_f0 > 500 else F0Init(base, m)
    assert f0.net.l1.in_features == n_in and f0.net.l1.out_features == 5 and f0.net.l2.out_features == n_out
    assert f0.n_params == n_f0
    f0.save(tmp_path / "f0.pt")                                                # the raised cap travels with the file
    f1 = F0Init.load(tmp_path / "f0.pt", m)
    assert f1.cfg == f0.cfg and all(torch.equal(a, b) for a, b in zip(f0.parameters(), f1.parameters()))


@pytest.mark.parametrize("rung", ["xs", "xxl"])
def test_tiny_f0_distillation_on_a_rung(rung):
    """The distillation and the f0 prediction run unchanged for K != 8, J != 6 (synthetic profiles, a few iterations
    of the dense5-sp-rest recipe with session starts)."""
    torch.set_num_threads(1)
    m = randomize_(_model(f"s17-size-{rung}"), seed=3).float().eval()
    inputs = {1: _profile(1, 900, 11), 2: _profile(2, 700, 12)}
    *_, n_f0 = RUNGS[rung]
    cfg = _f0_cfg(max_params=max(n_f0, 500), t0_min_s=30.0, samples_per_hour=400.0, horizon_s=60.0, batch=8,
                  iterations=6, warmup=2, threads=1)
    smp = collect_samples(m, inputs, cfg, seed=0)
    assert smp.s.shape[1:] == (m.cfg.K, m.cfg.J) and smp.c.shape[1] == 5 and not smp.all_state_ok
    f0, hist, info = train_f0(m, inputs, cfg, samples=smp, log=None)
    assert info["n_params"] == n_f0 and all(math.isfinite(h["loss"]) for h in hist)
    preds = predict_f0(m, f0, list(inputs.values()))
    assert preds[1].shape == (900, 4) and np.isfinite(preds[2]).all()


def test_train_one_max_params(tmp_path, monkeypatch):
    """``15_f0_rest.py train-one``: without ``--max-params`` the config is the YAML's (cap 500, 2 threads); with it only
    the cap changes."""
    S = _load("step15_f0_rest_under_test", "scripts/15_f0_rest.py")
    seen = []

    def fake(run_dir, cfg, out, exclude, log=print):
        seen.append((Path(run_dir).name, cfg, Path(out), tuple(exclude)))
        return {"n_params": 0, "n_samples": 0, "train_time_s": 0.0}

    monkeypatch.setattr(S, "run_f0_training", fake)
    monkeypatch.setattr(S, "F0_DIR", tmp_path)
    run = "sfan__s17-size-xxl__B_prime__oracle__dg-slew1__s1"
    assert S.main(["train-one", "--run", run, "--variant", "dense5-sp-rest", "--name", "a"]) == 0
    assert S.main(["train-one", "--run", run, "--variant", "dense5-sp-rest", "--name", "b", "--max-params", "1135"]) == 0
    (r0, c0, o0, e0), (r1, c1, o1, e1) = seen
    assert r0 == r1 == run and o0 == tmp_path / "a" and o1 == tmp_path / "b" and e0 == e1 == ()
    assert c0 == replace(_f0_cfg(), threads=2) and c0.max_params == 500
    assert c1 == replace(c0, max_params=1135)


# ------------------------------------------------------------------------------------------------
# training samples per parameter
# ------------------------------------------------------------------------------------------------
def _synthetic_csv(path: Path) -> dict[int, int]:
    folds = load_config()["folds"]
    listed = {int(p) for f in folds.values() for r in ("test", "val", "hpo") for p in (f.get(r) or ())}
    ids = sorted(listed | {1, 2, 3, 5, 8, 13})
    rows = {p: 10 + 3 * p for p in ids}
    pid = np.repeat(np.array(ids), [rows[p] for p in ids])
    rng = np.random.default_rng(0)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("u_q,coolant,pm,profile_id\n")
        for p in pid:
            fh.write(f"{rng.normal():.3f},{rng.normal():.3f},{rng.normal():.3f},{p}\n")
    return rows


def test_samples_per_param_synthetic(tmp_path):
    sp = _load("step17_samples_per_param_under_test", "scripts/17_samples_per_param.py")
    rows = _synthetic_csv(tmp_path / "x.csv")
    out = tmp_path / "out" / "spp"
    assert sp.main(["--csv", str(tmp_path / "x.csv"), "--out", str(out)]) == 0
    res = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    md = out.with_suffix(".md").read_text(encoding="utf-8")
    folds = load_config()["folds"]
    assert list(res["folds"]) == ["C", "A_prime", "B_prime", "D"] and res["csv_rows"] == sum(rows.values())
    for f, d in res["folds"].items():
        held = {int(p) for r in ("test", "val", "hpo") for p in (folds[f].get(r) or ())}
        train = sorted(set(rows) - held)
        assert d["train"] == train and d["n_train_sessions"] == len(train)
        assert d["train_rows"] == sum(rows[p] for p in train) and d["train_hours"] == d["train_rows"] / 7200.0
    by = {m["key"]: m for m in res["models"]}
    nC = res["folds"]["C"]["train_rows"]
    assert by["sfan-default"]["samples_per_param"]["C"] == nC / 1355
    assert by["pfndm"]["rate_divisor"] == 8 and by["pfndm"]["samples_per_param"]["C"] == nC / 8 / 15200
    assert [by[f"sfan-{r}"]["params"] for r in RUNGS] == [v[4] for v in RUNGS.values()]
    assert by["gru-retrain-oracle"]["params"] == 24987 + 1577 and by["lstm-oracle"]["params"] == 24996 + 2698
    assert (by["tcn-raw-cold"]["params"], by["tcn-raw-oracle"]["params"]) == (25627, 25951)
    # the two caveats, in both outputs
    assert len(res["caveats"]) == 2
    for c in res["caveats"]:
        assert c in md
    assert "autocorrelated" in md and "independent unit is the session" in md
    assert "complement of their own test sets" in md and "validation session" in md
    # deterministic: a second run writes the same bytes
    first = (out.with_suffix(".json").read_bytes(), out.with_suffix(".md").read_bytes())
    assert sp.main(["--csv", str(tmp_path / "x.csv"), "--out", str(out)]) == 0
    assert (out.with_suffix(".json").read_bytes(), out.with_suffix(".md").read_bytes()) == first


def test_samples_per_param_stored_output():
    """The stored output (written from data/raw/measures_v2.csv) carries the plan's numbers."""
    if not SPP_JSON.exists():
        pytest.skip("reports/step17_samples_per_param.json absent")
    res = json.loads(SPP_JSON.read_text(encoding="utf-8"))
    F = res["folds"]
    assert {f: (F[f]["n_train_sessions"], F[f]["train_rows"], round(F[f]["train_hours"], 1)) for f in F} == {
        "C": (62, 1149194, 159.6), "A_prime": (63, 1178135, 163.6), "B_prime": (66, 1242039, 172.5),
        "D": (59, 1172107, 162.8)}
    by = {m["key"]: m for m in res["models"]}
    c = lambda k: int(math.floor(by[k]["samples_per_param"]["C"] + 0.5))  # noqa: E731
    assert [c(f"sfan-{r}") for r in ("xs", "s", "m", "default", "l", "xl", "xxl")] == \
        [2817, 1483, 1048, 848, 491, 268, 140]
    assert [c(k) for k in ("gru-dissertation", "tnn-dissertation", "tnn-hpo", "tcn-dissertation", "complexndm",
                           "pfndm")] == [47, 638, 766, 23, 144, 9]


# ------------------------------------------------------------------------------------------------
# smoke run (real data; validation / HPO sessions only)
# ------------------------------------------------------------------------------------------------
def test_smoke_run_smallest_rung(real_profiles, tmp_path):
    """A truncated two-epoch run of s17-size-xs writes the three folders; the params line is the effective count.
    The sessions are cut to 25 min, past the 20-min burn-in, so the selection score is defined."""
    from thermal.train.sfan_runner import RunSpec, is_done, run_sfan

    spec = RunSpec.from_variant("s17-size-xs", epochs=2, min_epochs=0, eval_every=1, train_ids=(4, 6),
                                eval_ids=(71, 58), truncate=3000, figures=False)
    lines: list[str] = []
    res = run_sfan(spec, runs_root=tmp_path, log=lines.append)
    assert is_done(spec, tmp_path) and set(res) == {"oracle", "cold", "oracle-pm", "_done"}
    assert any(f"[{spec.primary_name}] params 408, train profiles 2, val [71]" in x for x in lines)
    done = json.loads((tmp_path / spec.primary_name / "done.json").read_text())
    assert done["folders"] == [spec.run_name(t) for t in ("oracle", "cold", "oracle-pm")]
    for tag in ("oracle", "cold", "oracle-pm"):
        met = json.loads((tmp_path / spec.run_name(tag) / "metrics.json").read_text())
        assert met["n_params"] == 408 and met["n_state"] == 30 and math.isfinite(met["best_val_score"])
        assert (tmp_path / spec.run_name(tag) / "model.pt").exists()
    ck = torch.load(tmp_path / spec.primary_name / "model.pt", weights_only=False)
    assert ck["config"]["K"] == 4 and len(ck["config"]["tau0_init_s"]) == 4
