"""Fold disjointness / coverage and CV assignment."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys

import numpy as np
import pytest

from thermal.data.splits import ROLES, build_splits, cv_assign, load_splits, make_fold

IDS = list(range(2, 30))
#: Fold D (pre-registered): the seeded, start-class-stratified draw from the least-touched sessions.
D_TEST = [11, 18, 32, 41, 46, 47, 64, 73]
C_TEST = [16, 20, 48, 53, 60]
#: sha256 of data/processed/splits.json as generated before fold D was added (folds C, A', B' only):
#: the entries profile_ids, hpo_profile, cv and folds C / A_prime / B_prime must reproduce these bytes exactly.
SPLITS_SHA256_BEFORE_D = "6266cdec2f7a2a4e88a79905b6668e256487fceb9b709451cf6e684729aaa4fa"


def test_make_fold_train_is_rest_and_disjoint() -> None:
    f = make_fold("x", IDS, test=[3, 4], val=[5], hpo=[6])
    assert set(f.train) == set(IDS) - {3, 4, 5, 6}
    assert f.role_of(3) == "test" and f.role_of(6) == "hpo" and f.role_of(2) == "train"
    assert f.pool == tuple(sorted(set(IDS) - {3, 4}))


def test_make_fold_rejects_unknown_and_overlap() -> None:
    with pytest.raises(AssertionError, match="not in the data"):
        make_fold("x", IDS, test=[99], val=[5])
    with pytest.raises(AssertionError, match="overlap"):
        make_fold("x", IDS, test=[3, 5], val=[5])


def test_cv_assign_partition_balance_determinism() -> None:
    rng = np.random.default_rng(1)
    hours = {i: float(h) for i, h in zip(IDS, rng.uniform(0.3, 6.0, len(IDS)))}
    g1 = cv_assign(IDS, hours, 5, seed=0)
    g2 = cv_assign(IDS, hours, 5, seed=0)
    assert g1 == g2
    flat = [p for g in g1 for p in g]
    assert sorted(flat) == IDS and len(flat) == len(set(flat))
    loads = [sum(hours[p] for p in g) for g in g1]
    assert max(loads) - min(loads) <= max(hours.values())


def test_config_folds_exact(cfg) -> None:
    hours = {i: 1.0 for i in range(2, 82)}
    ids = sorted(set(range(2, 82)) - {22, 25, 28, 33, 34, 35, 37, 38, 39, 40, 77})
    s = build_splits(cfg["folds"], ids, hours, cfg["hpo_profile"], 5, 0)
    c = s["folds"]["C"]
    assert c["test"] == [16, 20, 48, 53, 60] and c["val"] == [71] and c["hpo"] == [58]
    assert len(c["train"]) == 62
    a = s["folds"]["A_prime"]
    assert a["test"] == [60, 62, 74] and a["val"] == [58, 65, 72] and len(a["train"]) == 63
    b = s["folds"]["B_prime"]
    assert b["test"] == [65, 72] and b["val"] == [58] and len(b["train"]) == 66
    d = s["folds"]["D"]
    assert d["test"] == D_TEST and d["val"] == [71] and d["hpo"] == [58] and len(d["train"]) == 59
    assert set(C_TEST) <= set(d["train"])                     # fold-C test sessions train fold D
    assert list(s["folds"]) == ["C", "A_prime", "B_prime", "D"]
    for f in s["folds"].values():
        assert 58 not in f["test"]


def test_real_splits_json(real_profiles, processed_dir) -> None:
    folds, cv = load_splits(processed_dir / "splits.json")  # re-validates disjointness + coverage
    ids = set(real_profiles)
    for name, f in folds.items():
        roles = [set(getattr(f, r)) for r in ROLES]
        assert set().union(*roles) == ids
        assert sum(len(r) for r in roles) == len(ids)
        groups = cv[name]
        assert len(groups) == 5
        flat = [p for g in groups for p in g]
        assert sorted(flat) == sorted(f.pool) and not set(flat) & set(f.test)


def _real_splits(processed_dir) -> dict:
    d = json.loads((processed_dir / "splits.json").read_text(encoding="utf-8"))
    if "D" not in d["folds"]:
        pytest.fail("data/processed/splits.json has no fold D: run python -I scripts/00_audit_data.py --prepare-only")
    return d


def test_real_fold_d_composition(real_profiles, processed_dir, cfg) -> None:
    d = _real_splits(processed_dir)
    folds, cv = load_splits(processed_dir / "splits.json")    # re-validates disjointness + coverage
    f = folds["D"]
    assert list(f.test) == D_TEST and f.val == (71,) and f.hpo == (58,)
    assert len(f.train) == 59 and set(C_TEST) <= set(f.train)
    roles = [set(getattr(f, r)) for r in ROLES]
    assert set().union(*roles) == set(real_profiles) and len(real_profiles) == 69
    assert sum(len(r) for r in roles) == 69                   # pairwise disjoint
    # 5-group profile-grouped CV over the 61-session non-test pool, same seed and hour-balance rule as C / A' / B'
    hours = {p: a.shape[0] * float(cfg["sampling"]["ts_s"]) / 3600.0 for p, a in real_profiles.items()}
    assert cv["D"] == cv_assign(f.pool, hours, int(cfg["cv"]["n_splits"]), int(cfg["cv"]["seed"]))
    flat = sorted(p for g in cv["D"] for p in g)
    assert len(cv["D"]) == 5 and flat == sorted(f.pool) and len(flat) == 61 and not set(flat) & set(D_TEST)
    assert abs(d["folds"]["D"]["hours"]["test"] - 15.371) < 1e-3   # 15.4 h
    # the per-fold scaling stats file the fold loader reads (thermal.train.fold_data.load_fold_data)
    from thermal.data.features import load_stats

    st = load_stats(processed_dir / "stats_D.json")
    assert sorted(st.train_ids) == sorted(f.train)


def test_real_existing_folds_unchanged_by_fold_d(real_profiles, processed_dir) -> None:
    """Adding fold D left every pre-existing entry of splits.json byte-identical (and the file is current)."""
    d = _real_splits(processed_dir)
    old = {k: d[k] for k in ("profile_ids", "hpo_profile", "cv")}
    old["folds"] = {k: d["folds"][k] for k in ("C", "A_prime", "B_prime")}
    old_bytes = (json.dumps(old, indent=1) + "\n").encode("utf-8")
    assert hashlib.sha256(old_bytes).hexdigest() == SPLITS_SHA256_BEFORE_D


def test_real_splits_json_is_current(real_profiles, processed_dir, cfg) -> None:
    """splits.json equals what the prepare step builds from configs/data.yaml today (byte for byte)."""
    hours = {p: a.shape[0] * float(cfg["sampling"]["ts_s"]) / 3600.0 for p, a in real_profiles.items()}
    s = build_splits(cfg["folds"], real_profiles.keys(), hours, int(cfg["hpo_profile"]),
                     int(cfg["cv"]["n_splits"]), int(cfg["cv"]["seed"]))
    assert json.dumps(s, indent=1) + "\n" == (processed_dir / "splits.json").read_text(encoding="utf-8")


def test_trainer_cli_accepts_fold_d() -> None:
    from thermal.data.load import REPO_ROOT

    out = subprocess.run([sys.executable, "-I", "scripts/02b_train_sfan.py", "--variant", "v3d-v1", "--fold", "D",
                          "--seed", "0", "--min-epochs", "800", "--print-name"], cwd=REPO_ROOT, capture_output=True,
                         text=True)
    assert out.stdout.strip() == "sfan__v3d-v1__D__oracle__dg-slew1__s0", out.stderr
