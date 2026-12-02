"""Step 25: ``scripts/25_headline_residuals.py``, the restart windows and the residual analysis of
``scripts/15_residuals.py`` on the headline form. Made-up modules, folders and records in a temporary directory only:
the wrapped script is replaced by a small made-up module that records the calls and the constants in effect; the real
``15_residuals.py`` is read as text only (never imported here), no checkpoint, no dataset and no session is opened.

Covered: the constants as replaced and as restored (also after an exception); the lifted constant of
``15_residuals.py`` holding its present value; the guard (a test session refused before its array is read, another
let through, a cache rebuild refused, the peaks of the test sessions dropped, the training lists without the test
sessions); ``check`` (pass with no session opened, refusals); ``run`` (refusal when an output exists, the order of the
calls against the made-up module, the parts not repeated never called, a failure that writes nothing); ``compare`` on
small made-up records and the verification of the typed submitted values against the tracked report."""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import sys
import types
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import SimpleNamespace

import numpy as np
import pytest

from thermal.data.load import REPO_ROOT
from thermal.data.splits import Fold as T_FOLD


def _load():
    name = "step25_headline_residuals_under_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / "25_headline_residuals.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


T = _load()
LOAD, FD = T.LOAD, T.FOLD_DATA
RECORD_RUNS = REPO_ROOT / "reports" / "runs"
WINDOWS = (("0-1 min", 0, 120), ("1-5 min", 120, 600), ("5-20 min", 600, 2400), ("20 min-end", 2400, None))
RESTART_WINDOWS = (("0-1 min", 0, 120), ("1-5 min", 120, 600), ("5-20 min", 600, 2400), ("20-30 min", 2400, 3600))
NOT_RUN = ("analysis1_windows_test", "window_agg", "claim_counts", "readout_eval", "analysis5_sessions", "fig_windows",
           "fig_traces")


def expected_replaced(reports: Path) -> dict:
    return {"RUNS": reports, "PREFIX": {"C": "runs/sfan__v3d-rpos__C",
                                        "A_prime": "runs_minep800/sfan__v3d-rpos__A_prime",
                                        "B_prime": "runs_minep800/sfan__v3d-rpos__B_prime"},
            "CV_RUN": "runs/sfan__v3d-rpos-cv{g}__C__oracle__dg-slew1__s0",
            "OUT_JSON": reports / "step25_headline_residuals.json",
            "FIG_DIR": reports / "figures" / "step25_headline_residuals", "POOLS": ("nontest",), "READOUT_SETS": {}}


def record_constants() -> dict:
    """The seven constants as they stand in 15_residuals.py (and the REPO_ROOT the tool requires)."""
    return {"RUNS": RECORD_RUNS, "PREFIX": dict(T.RECORD_PREFIX), "CV_RUN": T.RECORD_CV_RUN,
            "OUT_JSON": REPO_ROOT / "reports" / "step15_residuals.json",
            "FIG_DIR": REPO_ROOT / "reports" / "figures" / "step15", "POOLS": ("nontest", "test"),
            "READOUT_SETS": {"own (s, b, cbar_pm: readout refit)": ("own",)}}


class FakeR:
    def __init__(self, copper_min: float = 0.25):
        self.a = np.full((4, 8, 6), 0.5)
        self.a[0, 0, 0] = copper_min

    def detach(self):
        return self.a


# ------------------------------------------------------------------------------------------------
# the made-up module and the made-up folders
# ------------------------------------------------------------------------------------------------
def make_fake(w: SimpleNamespace) -> types.ModuleType:
    S = types.ModuleType("made_up_15_residuals")
    for k, v in record_constants().items():
        setattr(S, k, v)
    S.REPO_ROOT = REPO_ROOT
    S.FOLDS, S.SEEDS = ("C", "A_prime", "B_prime"), (0, 1, 2)
    S.TEST_ALL, S.NT_HELD = (16, 20, 48, 53, 60, 62, 65, 72, 74), (58, 71)
    S.TS, S.BURN, S.WINDOWS, S.RESTART_WINDOWS = 0.5, 2400, WINDOWS, RESTART_WINDOWS
    S.SAT_K, S.R_MAX, S.SPEED_BINS, S.CURRENT_BINS = 8.0, 10.0, (0.0, 500.0), (0.0, 25.0)
    S.H_RESTART, S.PROBE_N, S.PROBE_RNG, S.CV_N, S.CV_RNG, S.T0_LO = 3600, 40, 11000, 10, 12000, 600
    S.torch = SimpleNamespace(__version__="0.0-made-up", get_num_threads=lambda: 4)
    S.log = w.logs.append
    S.jsonable = lambda o: o

    def snap() -> dict:
        return {"constants": {k: getattr(S, k) for k in T.REPLACED_NAMES}, "repo_root": S.REPO_ROOT,
                "guard_load": getattr(LOAD.load_profiles, "test_session_guard", False),
                "guard_fold_data": getattr(FD.load_profiles, "test_session_guard", False),
                "guard_peaks": getattr(FD.load_peaks, "test_session_guard", False),
                "rebuild_refused": LOAD.build_cache is T._refuse_parse,
                "nontest_inputs": getattr(S.load_fold_data, "nontest_inputs", False)}

    def called(name, *args):
        w.calls.append((name,) + args)
        w.snaps.append(snap())
        if w.raise_in == name:
            raise RuntimeError(f"made-up failure in {name}")

    S.run_name = lambda fold, rule, seed: f"{S.PREFIX[fold]}__{rule}__dg-slew1__s{seed}"
    S.run_dir = lambda fold, rule, seed: S.RUNS / S.run_name(fold, rule, seed)

    def load_fold_data(fold_name="C", deglitch=None, splits=("test", "val", "hpo"), dataset="measures_v2",
                       targets=None):
        w.splits.append(tuple(splits))
        fold = T_FOLD(fold_name, train=(1, 2, 3, 16, 62, 65), val=(71,), hpo=(58,), test=T.TEST_SESSIONS[fold_name])
        raw = {p: np.zeros((2, 12), np.float32) for p in (1, 2, 3, 58, 71)}
        return FD.FoldData(fold, raw, None, {"profiles": {}}, [], None)
    S.load_fold_data = load_fold_data

    class FoldCtx:
        def __init__(self, fold, nt_ids=None):
            called("FoldCtx", fold)
            self.data = S.load_fold_data(fold, None)
            self.train_ids = [int(p) for p in self.data.fold.train]
            self.nt_ids = list(nt_ids) if nt_ids is not None else [1, 2, 3, 58, 71]
            self.inputs = {p: SimpleNamespace(length=7200) for p in self.nt_ids}
            self.cls = {p: "near_coolant" for p in self.nt_ids}
            w.raw_seen.append((type(self.data.raw), float(self.data.raw[1][0, 0])))
    S.FoldCtx = FoldCtx

    def analysis1_restarts(ctxC):
        called("analysis1_restarts")
        sel = json.loads((S.REPO_ROOT / "reports" / "step11_select.json").read_text())
        w.step11 = sel
        w.cv_names = [S.CV_RUN.format(g=g) for g in range(5)]
        return {"n_restarts": 876, "agg": {"all|mid_session|lsq": {"n": 810}}, "pair_5_20": {},
                "source_runs": [S.run_name("C", "oracle", 0)] + w.cv_names,
                "decomposition_lsq_vs_free": {}, "class_counts": {"warm": 634},
                "repro_vs_step11_select": {"n_matched": 0}, "stored_whole_window": {"fixed_rules": None}}
    S.analysis1_restarts = analysis1_restarts

    def novelty_cache(ctx):
        called("novelty_cache", ctx.data.fold.name)
        return {}
    S.novelty_cache = novelty_cache

    def session_pass(ctx, seed, pool, nov):
        called("session_pass", ctx.data.fold.name, seed, pool)
        return {"readout_stats": [{"pid": 1}], "gap": [{"pid": 1}]}
    S.session_pass = session_pass

    def aggregate_passes(ctxs, P):
        called("aggregate_passes")
        w.p_keys = sorted(P)
        w.p_readout = any("readout_stats" in d for d in P.values())
        return {"nontest": {"acf_rows": [], "gap": {}}}
    S.aggregate_passes = aggregate_passes

    def analysis3_residues(ctxs):
        called("analysis3_residues")
        return {"per_model": {}, "rpos": w.rpos, "consistency": {}, "source_runs": []}
    S.analysis3_residues = analysis3_residues

    def pm_vs_grid(acf_rows, r3):
        called("pm_vs_grid")
        return {"n": 0}
    S.pm_vs_grid = pm_vs_grid

    def nontest_worst(ctxs, A):
        called("nontest_worst")
        return []
    S.nontest_worst = nontest_worst

    def build_tables(ctxs, r1, r1b, A, RO, r3, r5, ntw):
        called("build_tables")
        w.tables_args = {"r1": r1, "RO": RO, "r5": r5, "r1b_keys": sorted(r1b)}
        return {**{k: "| made-up |" for k in T.TABLES_NOT_REPEATED}, "t1_restarts": "| made-up |",
                "t2_nontest_gap": "| 0.64 \u00b1 0.02 |"}
    S.build_tables = build_tables

    def fig(name):
        def f(*args):
            called(name)
            (S.FIG_DIR / f"{name}.png").write_bytes(b"made-up png")
        return f
    for name in ("fig_op", "fig_residues", "fig_acf", "fig_restarts"):
        setattr(S, name, fig(name))
    for name in NOT_RUN:
        setattr(S, name, (lambda n: (lambda *a, **k: called("NOT_RUN " + n)))(name))

    def _load_base(path):
        w.loaded.append(Path(path).name)
        if not (Path(path) / "done.json").exists():
            raise FileNotFoundError("made-up: not finished")
        b = w.bad.get(Path(path).name, {})
        model = SimpleNamespace(cfg=SimpleNamespace(copper_residue_nonneg=b.get("nonneg", True)),
                                dyn=SimpleNamespace(R=FakeR(b.get("copper_min", 0.25))))
        return model, {}, {}
    S._load_base = _load_base

    def base_spec_of(path):
        name = Path(path).name
        _, variant, fold, _, _, seed = name.split("__")
        cv = int(variant.rsplit("-cv", 1)[1]) if "-cv" in variant else None
        spec = {"variant": variant, "fold": fold, "seed": int(seed[1:]), "cv_group": cv, "dataset": "measures_v2",
                "dg": SimpleNamespace(tag="dg-slew1")}
        spec.update(w.bad.get(name, {}).get("spec", {}))
        return SimpleNamespace(**spec)
    S.base_spec_of = base_spec_of
    S.cv_groups_of = lambda fold: [[1, 2], [3, 16], [58], [62, 71], [65]]
    return S


def make_checkpoints(reports: Path) -> list[Path]:
    dirs = [reports / f"{T.HEADLINE_PREFIX[f]}__oracle__dg-slew1__s{s}" for f in T.FOLDS for s in T.SEEDS]
    dirs += [reports / T.HEADLINE_CV_RUN.format(g=g) for g in T.CV_GROUPS]
    lc = {"tau_at_speed_s": {"speed_0rpm": [1.0], "speed_6000rpm": [1.0]}, "tau_observed_s": {"min": [1], "max": [2]},
          "tau_bounds_s": {"min": [1], "max": [2]}}
    for i, d in enumerate(dirs):
        d.mkdir(parents=True)
        (d / "model.pt").write_bytes(f"made-up {d.name}".encode())
        (d / "config.yaml").write_text("spec: {}\n", encoding="utf-8")
        (d / "done.json").write_text("{}", encoding="utf-8")
        if i < 9:
            (d / "learned_constants.json").write_text(json.dumps(lc), encoding="utf-8")
    return dirs


def files_under(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.fixture
def world(tmp_path, monkeypatch):
    reports = tmp_path / "reports"
    w = SimpleNamespace(reports=reports, calls=[], snaps=[], logs=[], splits=[], raw_seen=[], loaded=[], bad={},
                        raise_in=None, rpos={}, step11=None, cv_names=None)
    w.dirs = make_checkpoints(reports)
    w.S = make_fake(w)
    monkeypatch.setattr(T, "REPORTS", reports)
    monkeypatch.setattr(T, "_S15R", w.S)
    monkeypatch.setattr(T, "git_head", lambda repo=None: "0123456789abcdef0123456789abcdef01234567")
    monkeypatch.setattr(T, "cache_lines", lambda: (True, ["[check] session cache: made-up"]))
    return w


EXPECTED_CALLS = ([("FoldCtx", f) for f in ("C", "A_prime", "B_prime")] + [("analysis1_restarts",)]
                  + [("novelty_cache", f) for f in ("C", "A_prime", "B_prime")]
                  + [("session_pass", f, s, "nontest") for f in ("C", "A_prime", "B_prime") for s in (0, 1, 2)]
                  + [("aggregate_passes",), ("analysis3_residues",), ("pm_vs_grid",), ("nontest_worst",),
                     ("build_tables",), ("fig_op",), ("fig_residues",), ("fig_acf",), ("fig_restarts",)])


# ------------------------------------------------------------------------------------------------
# names, the lifted constant, the constants as replaced and restored
# ------------------------------------------------------------------------------------------------
def test_names_as_defined():
    assert T.replaced() == expected_replaced(REPO_ROOT / "reports")
    assert T.TEST_IDS == frozenset({16, 20, 48, 53, 60, 62, 65, 72, 74})
    assert [T.HEADLINE_CV_RUN.format(g=g) for g in range(5)] == \
        [f"runs/sfan__v3d-rpos-cv{g}__C__oracle__dg-slew1__s0" for g in range(5)]
    assert T.ARM_NAMES == tuple(f"sfan__v3d-rpos__C__oracle__dg-slew1__s{s}" for s in (0, 1, 2))
    assert T.SUBMITTED_MD == REPO_ROOT / "reports" / "step15_residuals.md"


@pytest.mark.parametrize("flavour, root", [(PureWindowsPath, "C:/thermal/reports"),
                                           (PurePosixPath, "/home/x/thermal/reports")])
def test_names_join_on_both_path_flavours(flavour, root):
    for fold, pre in T.HEADLINE_PREFIX.items():
        run_set = "runs" if fold == "C" else "runs_minep800"
        p = flavour(root) / f"{pre}__oracle__dg-slew1__s1"
        assert p == flavour(root, run_set, f"sfan__v3d-rpos__{fold}__oracle__dg-slew1__s1")
    p = flavour(root) / T.HEADLINE_CV_RUN.format(g=3)
    assert p.parts[-2:] == ("runs", "sfan__v3d-rpos-cv3__C__oracle__dg-slew1__s0")


def test_the_lifted_constant_of_15_residuals_holds_its_present_value():
    src = (REPO_ROOT / "scripts" / "15_residuals.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    consts = {t.id: n.value.value for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
              for t in n.targets if isinstance(t, ast.Name)}
    assert consts["CV_RUN"] == "sfan__v3d-cv{g}__C__oracle__dg-slew1__s0" == T.RECORD_CV_RUN
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "analysis1_restarts")
    uses = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and n.func.attr == "format" and isinstance(n.func.value, ast.Name) and n.func.value.id == "CV_RUN"]
    assert len(uses) == 1 and [k.arg for k in uses[0].keywords] == ["g"]
    assert "sfan__v3d-cv" not in ast.get_source_segment(src, fn)
    # the names it yields are those of the literal it replaced (f"sfan__v3d-cv{g}__C__oracle__dg-slew1__s0")
    assert [consts["CV_RUN"].format(g=g) for g in range(5)] == \
        [f"sfan__v3d-cv{g}__C__oracle__dg-slew1__s0" for g in range(5)]
    # the other constants the tool replaces stand as the tool expects them
    assert ast.literal_eval(next(n.value for n in tree.body if isinstance(n, ast.Assign)
                                 and getattr(n.targets[0], "id", None) == "PREFIX")) == T.RECORD_PREFIX
    pools = next(n.value for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "POOLS")
    assert ast.literal_eval(pools) == ("nontest", "test")


def test_constants_replaced_inside_and_restored_after_also_on_an_exception(world):
    S = world.S
    before = {k: getattr(S, k) for k in T.REPLACED_NAMES}
    with T.headline_form(S):
        assert {k: getattr(S, k) for k in T.REPLACED_NAMES} == expected_replaced(world.reports)
        S.PREFIX["C"] = "made-up"                      # a mutation inside does not reach the tool's table
    assert all(getattr(S, k) is before[k] for k in before)
    assert T.HEADLINE_PREFIX["C"] == "runs/sfan__v3d-rpos__C"
    with pytest.raises(RuntimeError, match="made-up"):
        with T.headline_form(S):
            assert S.RUNS == world.reports
            raise RuntimeError("made-up")
    assert all(getattr(S, k) is before[k] for k in before)
    assert S.RUNS == RECORD_RUNS and S.POOLS == ("nontest", "test") and S.CV_RUN == T.RECORD_CV_RUN


def test_patched_refuses_an_unknown_name(world):
    with pytest.raises(AttributeError):
        with T.patched(world.S, NO_SUCH_CONSTANT=1):
            pass
    assert not hasattr(world.S, "NO_SUCH_CONSTANT")


def test_verify_module_refuses_a_changed_script(world):
    T.verify_module(world.S)
    world.S.CV_RUN = "sfan__made-up{g}"
    with pytest.raises(RuntimeError, match="CV_RUN"):
        T.verify_module(world.S)


# ------------------------------------------------------------------------------------------------
# the guard
# ------------------------------------------------------------------------------------------------
def make_cache(tmp_path: Path, ids=(3, 16, 58, 65)) -> Path:
    proc = tmp_path / "proc"
    profiles = {p: np.full((4, len(LOAD.COLUMNS)), float(p), dtype=np.float32) for p in ids}
    LOAD.save_cache(profiles, proc, {"path": "made_up.csv", "size": 1, "mtime_ns": 1})
    return proc


def test_guard_refuses_a_test_session_and_lets_another_pass(tmp_path, monkeypatch):
    proc = make_cache(tmp_path)
    asked = []
    real_key = LOAD.profile_key
    monkeypatch.setattr(LOAD, "profile_key", lambda pid: asked.append(int(pid)) or real_key(pid))
    real_lp, real_fd_lp, real_peaks, real_build = LOAD.load_profiles, FD.load_profiles, FD.load_peaks, LOAD.build_cache
    with T.session_guard() as st:
        assert FD.load_profiles is LOAD.load_profiles and FD.load_profiles is not real_lp
        prof = FD.load_profiles(csv_path=tmp_path / "absent.csv", processed_dir=proc)
        assert isinstance(prof, T.GuardedSessions) and sorted(prof) == [3, 58]
        assert float(prof[3][0, 0]) == 3.0 and float(prof.get(58)[0, 0]) == 58.0
        with pytest.raises(T.TestSessionRefused, match="session 16"):
            prof[16]
        with pytest.raises(T.TestSessionRefused, match="session 65"):
            prof.get(65)
    assert asked == [3, 58]                            # the arrays of 16 and 65 were never asked from the cache
    assert st["skipped_at_load"] == {16, 65} and st["loads"] == 1
    assert (LOAD.load_profiles, FD.load_profiles, FD.load_peaks, LOAD.build_cache) == \
        (real_lp, real_fd_lp, real_peaks, real_build)


def test_guard_refuses_a_rebuild_a_stale_cache_and_a_missing_cache(tmp_path):
    proc = make_cache(tmp_path)
    before = files_under(proc)
    csv = tmp_path / "stale.csv"
    csv.write_bytes(b"0123456789")                    # size differs from the cache's record: stale
    with T.session_guard():
        with pytest.raises(T.TestSessionRefused, match="every session"):
            LOAD.load_profiles(csv_path=csv, processed_dir=proc)
        with pytest.raises(T.TestSessionRefused, match="every session"):
            LOAD.load_profiles(csv_path=tmp_path / "absent.csv", processed_dir=proc, rebuild=True)
        with pytest.raises(T.TestSessionRefused, match="every session"):
            LOAD.load_profiles(csv_path=csv, processed_dir=tmp_path / "no_cache")
        with pytest.raises(T.TestSessionRefused):
            LOAD.read_csv_profiles(csv)
    assert files_under(proc) == before and not (tmp_path / "no_cache").exists()


def test_guard_restored_after_an_exception(tmp_path):
    real = (LOAD.load_profiles, FD.load_profiles, FD.load_peaks, LOAD.build_cache, LOAD.read_csv_profiles)
    with pytest.raises(RuntimeError, match="made-up"):
        with T.session_guard():
            raise RuntimeError("made-up")
    assert (LOAD.load_profiles, FD.load_profiles, FD.load_peaks, LOAD.build_cache, LOAD.read_csv_profiles) == real


def test_guard_drops_the_test_sessions_from_the_peaks(tmp_path):
    p = tmp_path / "peaks.json"
    p.write_text(json.dumps({"made_up": 1, "profiles": {"3": {"mask_intervals": []}, "16": {}, "72": {}}}),
                 encoding="utf-8")
    with T.session_guard() as st:
        doc = FD.load_peaks(p)
    assert sorted(doc["profiles"]) == ["3"] and doc["made_up"] == 1 and st["peaks_dropped"] == {16, 72}


def test_guard_through_the_real_load_fold_data_chain(tmp_path, monkeypatch):
    """The library's own load_fold_data (cache, peaks, de-glitch, eval_profiles) under the guard and the wrapper of
    the script: only the configuration and the split and stats readers are made up."""
    proc = make_cache(tmp_path, ids=(1, 2, 16, 58, 62, 71))
    (proc / "peaks.json").write_text(json.dumps({"profiles": {"1": {"mask_intervals": []}, "16": {}}}),
                                     encoding="utf-8")
    cfg = {"paths": {"raw_csv": str(tmp_path / "absent.csv"), "processed_dir": str(proc)}, "metrics": {}}
    fold = T_FOLD("C", train=(1, 2, 62), val=(71,), hpo=(58,), test=(16,))
    monkeypatch.setattr(LOAD, "load_config", lambda *a, **k: cfg)
    monkeypatch.setattr(FD, "load_config", lambda *a, **k: cfg)
    monkeypatch.setattr(FD, "load_splits", lambda p: ({"C": fold}, {}))
    monkeypatch.setattr(FD, "load_stats", lambda p: None)
    asked = []
    real_key = LOAD.profile_key
    monkeypatch.setattr(LOAD, "profile_key", lambda pid: asked.append(int(pid)) or real_key(pid))
    st = T.new_guard_state()
    with T.session_guard(state=st):
        fd = T.nontest_fold_data(FD.load_fold_data, st)("C", FD.DeglitchSpec("slew", 5, 1.0))
    assert asked == [1, 2, 58, 71] and st["skipped_at_load"] == {16, 62}
    assert sorted(fd.raw) == [1, 2, 58, 71] and fd.fold.train == (1, 2) and fd.evals == []
    assert sorted(fd.peaks["profiles"]) == ["1"] and st["peaks_dropped"] == {16}
    for p in (16, 62):
        with pytest.raises(T.TestSessionRefused):
            fd.raw[p]
    assert float(fd.raw[58][0, 0]) == 58.0


def test_guarded_sessions_refuse_every_test_session_of_the_three_folds():
    g = T.guarded_sessions({1: "a", 58: "b"})
    for fold, ids in T.TEST_SESSIONS.items():
        for p in ids:
            for how in (lambda: g[p], lambda: g.get(p), lambda: g.setdefault(p, 0), lambda: g.pop(p),
                        lambda: g.__setitem__(p, 0), lambda: g[np.int64(p)]):
                with pytest.raises(T.TestSessionRefused):
                    how()
    assert g[1] == "a" and g.get(58) == "b" and sorted(g) == [1, 58]
    with pytest.raises(T.TestSessionRefused):
        T.guarded_sessions({1: "a", 74: "b"})


def test_nontest_fold_data_asks_no_split_and_drops_the_test_sessions_from_training():
    seen = []

    def real(fold_name="C", deglitch=None, splits=("test", "val", "hpo"), dataset="measures_v2", targets=None):
        seen.append((fold_name, deglitch, tuple(splits)))
        fold = T_FOLD(fold_name, train=(1, 2, 16, 62, 65), val=(71,), hpo=(58,), test=(20,))
        return FD.FoldData(fold, {1: "a", 2: "b", 58: "c"}, None, {"profiles": {}}, [], None)
    st = T.new_guard_state()
    fd = T.nontest_fold_data(real, st)("C", "dg")
    assert seen == [("C", "dg", ())]
    assert fd.fold.train == (1, 2) and fd.fold.val == (71,) and fd.fold.hpo == (58,)
    assert isinstance(fd.raw, T.GuardedSessions) and fd.raw[1] == "a"
    with pytest.raises(T.TestSessionRefused):
        fd.raw[16]
    assert st["train_without_test_sessions"] == {"C": [16, 62, 65]}

    def with_evals(fold_name="C", deglitch=None, splits=(), dataset="measures_v2", targets=None):
        return FD.FoldData(T_FOLD("C", (1,), (71,), (58,), (20,)), {1: "a"}, None, {}, ["made-up eval"], None)
    with pytest.raises(T.TestSessionRefused):
        T.nontest_fold_data(with_evals, T.new_guard_state())("C")


def test_the_step11_stand_in_reads_only_the_step11_record(world):
    S = world.S
    with T.empty_step11_record(S) as reads:
        doc = json.loads((S.REPO_ROOT / "reports" / "step11_select.json").read_text())
        with pytest.raises(RuntimeError):
            (S.REPO_ROOT / "reports" / "other.json").read_text()
        with pytest.raises(RuntimeError):
            S.REPO_ROOT.exists()
    assert doc == {"A": {"restarts": [], "fixed_rules": None, "subpopulations": None}}
    assert reads == [("reports", "step11_select.json")] and S.REPO_ROOT == REPO_ROOT


# ------------------------------------------------------------------------------------------------
# check
# ------------------------------------------------------------------------------------------------
def test_check_passes_and_opens_no_session(world, capsys):
    before = files_under(world.reports)
    assert T.cmd_check(argparse.Namespace()) == 0
    out = capsys.readouterr().out
    assert out.count("[check] PASS") == 14 and "pass: all fourteen checkpoints" in out
    assert "[check] start" in out and "[check] end (exit 0)" in out
    assert not [c for c in world.calls if c[0] == "FoldCtx"] and world.splits == []
    assert len(world.loaded) == 14 and files_under(world.reports) == before
    assert world.S.RUNS == RECORD_RUNS


def test_check_makes_every_session_loader_raise(world):
    with T.no_sessions(world.S):
        for f in (LOAD.load_profiles, FD.load_profiles, LOAD.load_cache, world.S.load_fold_data):
            with pytest.raises(T.TestSessionRefused, match="no session"):
                f()


@pytest.mark.parametrize("what", ["variant", "cv_group", "nonneg", "negative_copper", "constants", "unfinished",
                                  "arm", "dataset"])
def test_check_fails_on_a_wrong_checkpoint(world, capsys, what):
    c0 = "sfan__v3d-rpos__C__oracle__dg-slew1__s1"
    cv = "sfan__v3d-rpos-cv2__C__oracle__dg-slew1__s0"
    if what == "variant":
        world.bad[c0] = {"spec": {"variant": "v3-dense"}}
    elif what == "cv_group":
        world.bad[cv] = {"spec": {"cv_group": 4}}
    elif what == "nonneg":
        world.bad[c0] = {"nonneg": False}
    elif what == "negative_copper":
        world.bad[cv] = {"copper_min": -0.1}
    elif what == "constants":
        (world.dirs[4] / "learned_constants.json").write_text(json.dumps({"tau_at_speed_s": {}}), encoding="utf-8")
    elif what == "unfinished":
        (world.dirs[10] / "done.json").unlink()
    elif what == "arm":
        (world.reports / T.ARM_NAMES[0]).mkdir()
        (world.reports / T.ARM_NAMES[0] / "model.pt").write_bytes(b"x")
    elif what == "dataset":
        world.bad[c0] = {"spec": {"dataset": "rwth"}}
    assert T.cmd_check(argparse.Namespace()) == 1
    out = capsys.readouterr().out
    assert "[check] FAIL" in out and "FAILED" in out


# ------------------------------------------------------------------------------------------------
# run
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("which", ["json", "md", "figures"])
def test_run_refuses_when_an_output_exists(world, capsys, which):
    p = {"json": T.out_json(), "md": T.out_md(), "figures": T.fig_dir()}[which]
    if which == "figures":
        p.mkdir(parents=True)
    else:
        p.write_text("existing", encoding="utf-8")
    before = files_under(world.reports)
    assert T.cmd_run(argparse.Namespace()) == 2
    out = capsys.readouterr().out
    assert "REFUSED" in out and "exists" in out
    assert world.calls == [] and world.loaded == [] and files_under(world.reports) == before


def test_run_refused_when_check_fails(world, capsys):
    world.bad["sfan__v3d-rpos__B_prime__oracle__dg-slew1__s2"] = {"nonneg": False}
    assert T.cmd_run(argparse.Namespace()) == 2
    assert world.calls == [] and not T.out_json().exists() and not T.fig_dir().exists()


def test_run_calls_in_the_order_of_main_and_leaves_out_the_parts_not_repeated(world, capsys):
    S = world.S
    real = (LOAD.load_profiles, FD.load_profiles, FD.load_peaks, LOAD.build_cache)
    assert T.cmd_run(argparse.Namespace(), ["run"]) == 0
    out = capsys.readouterr().out
    assert "[run] start" in out and "[run] end (exit 0)" in out
    # the order of main, nothing of the parts not repeated
    assert world.calls == EXPECTED_CALLS
    assert not [c for c in world.calls if c[0].startswith("NOT_RUN")]
    # the constants and the guard in effect at every call
    for c, snap in zip(world.calls, world.snaps):
        assert snap["constants"] == expected_replaced(world.reports), c
        assert snap["guard_load"] and snap["guard_fold_data"] and snap["guard_peaks"] and snap["rebuild_refused"], c
        assert snap["nontest_inputs"], c
        if c[0] == "analysis1_restarts":
            assert isinstance(snap["repo_root"], T.Step11Stub)
        else:
            assert snap["repo_root"] == REPO_ROOT
    # what the made-up module saw
    assert world.splits == [(), (), ()]
    assert all(t is T.GuardedSessions for t, _ in world.raw_seen)
    assert world.step11 == {"A": {"restarts": [], "fixed_rules": None, "subpopulations": None}}
    assert world.cv_names == [f"runs/sfan__v3d-rpos-cv{g}__C__oracle__dg-slew1__s0" for g in range(5)]
    assert world.p_keys == sorted((f, s, "nontest") for f in ("C", "A_prime", "B_prime") for s in (0, 1, 2))
    assert world.p_readout is False
    assert world.tables_args["r1"] == {"agg": {}, "claim_counts": {}, "claim": []}
    assert world.tables_args["RO"] == {"agg": {}} and world.tables_args["r5"] == {"table": {}, "worst": []}
    assert "repro_vs_step11_select" not in world.tables_args["r1b_keys"]
    # restored afterwards
    assert {k: getattr(S, k) for k in T.REPLACED_NAMES} == record_constants() and S.REPO_ROOT == REPO_ROOT
    assert not getattr(S.load_fold_data, "nontest_inputs", False)
    assert (LOAD.load_profiles, FD.load_profiles, FD.load_peaks, LOAD.build_cache) == real
    # the record and its tables
    doc = json.loads(T.out_json().read_text(encoding="utf-8"))
    assert doc["plan"] == "71.37" and doc["meta"]["git_head"] == "0123456789abcdef0123456789abcdef01234567"
    assert doc["meta"]["torch_threads"] == 4 and doc["meta"]["machine"] and doc["meta"]["started"]
    assert doc["meta"]["finished"] and doc["compute"]["torch_threads"] == 4
    assert len(doc["meta"]["checkpoints"]) == 14 and doc["meta"]["command"].endswith(" run")
    assert doc["replaced"]["POOLS"] == ["nontest"] and doc["replaced"]["CV_RUN"] == T.HEADLINE_CV_RUN
    assert doc["guard"]["test_sessions"] == {"C": [16, 20, 48, 53, 60], "A_prime": [60, 62, 74], "B_prime": [65, 72]}
    assert doc["guard"]["train_without_test_sessions"] == {"C": [16, 62, 65], "A_prime": [16, 62, 65],
                                                           "B_prime": [16, 62, 65]}
    assert set(doc["a1_restarts"]) == {"n_restarts", "agg", "pair_5_20", "source_runs", "decomposition_lsq_vs_free",
                                       "class_counts"}
    assert sorted(doc["tables_md"]) == ["t1_restarts", "t2_nontest_gap"]
    assert doc["pools"]["nontest"]["not_trained_on"] == {"C": [58, 71], "A_prime": [58, 71], "B_prime": [58, 71]}
    assert doc["pools"]["nontest"]["source_runs"][0].startswith("runs")
    md = T.out_md().read_text(encoding="utf-8")
    assert "## t1_restarts" in md and "0.64 \u00b1 0.02" in md and "## t1_test_class" not in md
    assert sorted(p.name for p in T.fig_dir().iterdir()) == ["fig_acf.png", "fig_op.png", "fig_residues.png",
                                                              "fig_restarts.png"]
    # a second run is refused
    assert T.cmd_run(argparse.Namespace()) == 2


def test_a_failure_inside_the_run_writes_no_record_and_restores_everything(world, capsys):
    world.raise_in = "session_pass"
    real = (LOAD.load_profiles, FD.load_profiles, FD.load_peaks, LOAD.build_cache)
    assert T.cmd_run(argparse.Namespace()) == 1
    assert "FAILED" in capsys.readouterr().out
    assert not T.out_json().exists() and not T.out_md().exists() and not T.fig_dir().exists()
    assert {k: getattr(world.S, k) for k in T.REPLACED_NAMES} == record_constants()
    assert (LOAD.load_profiles, FD.load_profiles, FD.load_peaks, LOAD.build_cache) == real


def test_run_refuses_a_constrained_arm_block(world):
    world.rpos = {"0": {"made_up": 1}}
    assert T.cmd_run(argparse.Namespace()) == 1
    assert not T.out_json().exists()


# ------------------------------------------------------------------------------------------------
# compare
# ------------------------------------------------------------------------------------------------
def test_the_typed_submitted_values_stand_in_the_tracked_report():
    if not T.SUBMITTED_MD.is_file():
        pytest.skip("the report of the submitted article (reports/step15_residuals.md) is not in this checkout")
    text = T.SUBMITTED_MD.read_text(encoding="utf-8")
    assert T.verify_submitted(text) == []
    assert len(T.SUBS) == 43
    lines = text.split("\n")
    assert all(s.text in lines[s.line - 1] for s in T.SUBS)


def test_numbers_are_read_as_written():
    assert T.numbers("| 5-20 min | -1.45 / 2.87 | 133/174 | \u22127.4 | 0.17\u20131.85 |") == \
        ["5", "20", "-1.45", "2.87", "133", "174", "-7.4", "0.17", "1.85"]


def made_up_record() -> dict:
    agg = {}
    for (c, rule), sub in T.SUB_RESTART.items():
        v = sub.values
        agg[f"all|{c}|{rule}"] = {"n": int(v[0]), **{w: {"mae_mean": float(v[1 + 3 * i]),
                                                          "maxabs_median": float(v[2 + 3 * i])}
                                                      for i, w in enumerate(T.RESTART_WINDOW_NAMES)}}
    for rule in T.RULES4:
        agg[f"all|warm|{rule}"] = {"n": 634, **{w: {"mae_mean": 1.0, "maxabs_median": 2.0 + i}
                                                for i, w in enumerate(T.RESTART_WINDOW_NAMES)}}
    gsat = {f"{f}|{s}": {"share_abs_gt_0p95": [float(x) / 100.0 for x in T.SUB_GSAT[(f, s)].values[1:]]}
            for f in T.FOLDS for s in T.SEEDS}
    bias = {f: {"bias_share_of_mse_after_burn_in": [float(T.SUB_BIAS[f].values[1]), 0.01],
                "bias_share_of_mse_after_burn_in_cold": [float(T.SUB_BIAS[f].values[3]), 0.0]} for f in T.FOLDS}
    per_model = {f"{f}|{s}": {"pm_copper_residues": [-1.0, -2.0, -1.0, -0.5, 1.0, 2.0, 3.0, 4.0],
                              "pm_copper_step_min_k": float(T.SUB_STEP[(f, s)].values[1])}
                 for f in T.FOLDS for s in T.SEEDS}
    return {"meta": {"finished": "made-up", "machine": "AMD64", "platform": "Windows-made-up", "torch": "0.0",
                     "torch_threads": 4, "git_head": "abc"},
            "a1_restarts": {"agg": agg, "decomposition_lsq_vs_free": {"mid_session": {"5-20 min": {
                "spine_part_signed": -1.45, "cbar_part_signed": 2.87}}}},
            "pool_results": {"nontest": {"gap": {"C|oracle|pm|all": {"full_mae": {"fold_mean": 0.64},
                                                                     "lin_mae": {"fold_mean": 2.60}}},
                                         "worst_decomposition": {"C|raw": {"n_same_sign": 133, "n": 174}},
                                         "g_sat": gsat, "bias_share": bias}},
            "a3_residues": {"per_model": per_model}}


def test_compare_on_a_small_made_up_record(world, tmp_path, capsys):
    if not T.SUBMITTED_MD.is_file():
        pytest.skip("the report of the submitted article (reports/step15_residuals.md) is not in this checkout")
    rec = made_up_record()
    rec["pool_results"]["nontest"]["gap"]["C|oracle|pm|all"]["full_mae"]["fold_mean"] = 0.70
    rec["a3_residues"]["per_model"]["B_prime|1"]["pm_copper_residues"][0] = 0.25    # one model loses a negative
    p = tmp_path / "new.json"
    p.write_text(json.dumps(rec), encoding="utf-8")
    assert T.cmd_compare(argparse.Namespace(new=str(p), report=None)) == 0
    out = json.loads(T.compare_path("json").read_text(encoding="utf-8"))
    rows = {r["id"]: r for r in out["rows"]}
    assert len(rows) == len(T.compare_rows())
    assert rows["gap.full_mae"]["submitted"] == "0.64" and rows["gap.full_mae"]["diff_printed"] == "+0.06"
    assert rows["gap.lin_mae"]["diff_printed"] == "+0.00" and rows["gap.lin_mae"]["source"] == "md line 106"
    assert rows["restarts.n.mid_session"]["submitted"] == "810" and rows["restarts.n.mid_session"]["new"] == 810
    assert rows["restarts.n.warm"]["submitted"] == "634" and rows["restarts.n.warm"]["source"].startswith("md line 74")
    assert rows["restarts.excess.low"]["submitted"] == "1.06" and rows["restarts.excess.low"]["new_printed"] == "1.06"
    assert rows["restarts.excess.high"]["submitted"] == "1.65" and rows["restarts.excess.high"]["new_printed"] == "1.65"
    assert rows["restarts.decomp.correction"]["submitted"] == "2.87"
    assert rows["restarts.decomp.spine"]["submitted"] == "-1.45" and rows["restarts.decomp.spine"]["new"] == -1.45
    assert rows["fig.mid_session.free.5-20 min"]["submitted"] == "1.93"
    assert rows["fig.warm.lsq.0-1 min"]["submitted"] is None and rows["fig.warm.lsq.0-1 min"]["new"] == 2.0
    assert rows["worst.same_sign"]["submitted"] == "133" and rows["worst.n"]["new"] == 174
    assert rows["gsat.range.poles67.low"]["submitted"] == "12.5" and rows["gsat.range.poles67.high"]["new_printed"] == \
        "31.8"
    assert rows["gsat.pole1.max"]["submitted"] == "100.0" and rows["gsat.pole2.max"]["new_printed"] == "67.8"
    assert rows["bias.range.lsq.low"]["new_printed"] == "31" and rows["bias.range.cold.high"]["new_printed"] == "43"
    assert rows["bias.A_prime.cold"]["submitted"] == "0.39"
    assert rows["residues.cu_neg_four_fastest"]["submitted"] == "9" and rows["residues.cu_neg_four_fastest"]["new"] == 8
    assert rows["residues.cu_any_negative"]["new"] == 9 and rows["residues.models"]["new"] == 9
    assert rows["residues.dip.deepest"]["submitted"] == "-7.4" and rows["residues.dip.deepest"]["new"] == -7.38
    assert rows["residues.dip.least"]["new"] == -3.40
    md = T.compare_path("md").read_text(encoding="utf-8")
    assert md.isascii() and "md line 436" in md and "| 0.64 | 0.70 | +0.06 |" in md and "AMD64" in md


def test_compare_refuses_a_missing_key_with_nothing_written(world, tmp_path, capsys):
    if not T.SUBMITTED_MD.is_file():
        pytest.skip("the report of the submitted article (reports/step15_residuals.md) is not in this checkout")
    rec = made_up_record()
    del rec["pool_results"]["nontest"]["g_sat"]["A_prime|2"]
    p = tmp_path / "new.json"
    p.write_text(json.dumps(rec), encoding="utf-8")
    assert T.cmd_compare(argparse.Namespace(new=str(p), report=None)) == 2
    assert "g_sat/A_prime|2" in capsys.readouterr().out
    assert not T.compare_path("json").exists() and not T.compare_path("md").exists()


def test_compare_refuses_a_report_that_differs_from_the_typed_values(world, tmp_path, capsys):
    if not T.SUBMITTED_MD.is_file():
        pytest.skip("the report of the submitted article (reports/step15_residuals.md) is not in this checkout")
    lines = T.SUBMITTED_MD.read_text(encoding="utf-8").split("\n")
    lines[126] = lines[126].replace("133/174", "134/174")
    bad = tmp_path / "step15_residuals.md"
    bad.write_text("\n".join(lines), encoding="utf-8")
    p = tmp_path / "new.json"
    p.write_text(json.dumps(made_up_record()), encoding="utf-8")
    assert T.cmd_compare(argparse.Namespace(new=str(p), report=str(bad))) == 2
    assert "line 127" in capsys.readouterr().out
    assert not T.compare_path("json").exists() and not T.compare_path("md").exists()


def test_compare_refuses_a_missing_record(world, tmp_path):
    assert T.cmd_compare(argparse.Namespace(new=str(tmp_path / "absent.json"), report=None)) == 2
    assert not T.compare_path("json").exists()


# ------------------------------------------------------------------------------------------------
# the commit read from made-up .git folders (no git call)
# ------------------------------------------------------------------------------------------------
def test_git_head_from_made_up_git_folders(tmp_path):
    r1 = tmp_path / "r1"
    (r1 / ".git" / "refs" / "heads").mkdir(parents=True)
    (r1 / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (r1 / ".git" / "refs" / "heads" / "main").write_text("aaa111\n", encoding="utf-8")
    assert T.git_head(r1) == "aaa111"
    store = tmp_path / "store"
    (store / "worktrees" / "w2").mkdir(parents=True)
    (store / "worktrees" / "w2" / "HEAD").write_text("ref: refs/heads/b2\n", encoding="utf-8")
    (store / "worktrees" / "w2" / "commondir").write_text("../..\n", encoding="utf-8")
    (store / "packed-refs").write_text("# pack-refs\nfff222 refs/heads/b2\n^000\n", encoding="utf-8")
    r2 = tmp_path / "r2"
    r2.mkdir()
    (r2 / ".git").write_text(f"gitdir: {store / 'worktrees' / 'w2'}\n", encoding="utf-8")
    assert T.git_head(r2) == "fff222"
    r3 = tmp_path / "r3"
    (r3 / ".git").mkdir(parents=True)
    (r3 / ".git" / "HEAD").write_text("deadbeef\n", encoding="utf-8")
    assert T.git_head(r3) == "deadbeef"
    assert T.git_head(tmp_path / "none") is None
