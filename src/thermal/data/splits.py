"""Profile-level folds and the profile-grouped 5-fold CV assignment.

Folds (ids come from ``configs/data.yaml``; ``train`` = every cached profile not in test/val/hpo):

* ``C``       (dissertation 2024): test G = [16, 20, 48, 53, 60], early-stop val [71], HPO/selection [58]
* ``A_prime`` (TNN split):        test [60, 62, 74], val [58, 65, 72]
* ``B_prime`` (pfNDM split):      test [65, 72],     val [58]
* ``D``       (least-touched confirmation): test [11, 18, 32, 41, 46, 47, 64, 73], val [71], HPO [58]

Every listed id must exist and the roles of a fold must be disjoint and cover all profiles.

CV (for conformal calibration / variance): for every outer fold, its NON-TEST pool (train + val + hpo)
is split into ``n_splits`` groups of whole profiles, balanced by hours: a seeded permutation (tie-break)
followed by a stable sort by hours descending and greedy assignment to the currently lightest group
(longest-processing-time rule). Deterministic for a given seed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

ROLES: tuple[str, ...] = ("train", "val", "hpo", "test")


@dataclass(frozen=True)
class Fold:
    """Disjoint profile roles of one evaluation fold (sorted id tuples)."""

    name: str
    train: tuple[int, ...]
    val: tuple[int, ...]
    hpo: tuple[int, ...]
    test: tuple[int, ...]

    def role_of(self, pid: int) -> str:
        """Role ('train', 'val', 'hpo', 'test') of profile ``pid``."""
        for r in ROLES:
            if pid in getattr(self, r):
                return r
        raise KeyError(pid)

    @property
    def pool(self) -> tuple[int, ...]:
        """Non-test profiles (train + val + hpo), the CV pool of this fold."""
        return tuple(sorted(self.train + self.val + self.hpo))


def _ids(xs: Iterable[int]) -> tuple[int, ...]:
    return tuple(sorted(int(x) for x in xs))


def make_fold(
    name: str,
    all_ids: Iterable[int],
    test: Iterable[int],
    val: Iterable[int],
    hpo: Iterable[int] = (),
) -> Fold:
    """Build a fold with ``train`` = all ids minus test/val/hpo and validate it."""
    universe = set(_ids(all_ids))
    te, va, hp = _ids(test), _ids(val), _ids(hpo)
    held = set(te) | set(va) | set(hp)
    fold = Fold(name, _ids(universe - held), va, hp, te)
    validate_fold(fold, universe)
    return fold


def validate_fold(fold: Fold, all_ids: Iterable[int]) -> None:
    """Assert: every id exists, roles are pairwise disjoint, their union is the whole id set,
    no duplicates, test non-empty."""
    universe = set(_ids(all_ids))
    roles = {r: getattr(fold, r) for r in ROLES}
    for r, ids in roles.items():
        missing = set(ids) - universe
        assert not missing, f"fold {fold.name}: {r} ids not in the data: {sorted(missing)}"
        assert len(set(ids)) == len(ids), f"fold {fold.name}: duplicate ids in {r}"
    for i, a in enumerate(ROLES):
        for b in ROLES[i + 1:]:
            both = set(roles[a]) & set(roles[b])
            assert not both, f"fold {fold.name}: {a} and {b} overlap: {sorted(both)}"
    union = set().union(*roles.values())
    assert union == universe, f"fold {fold.name}: roles miss {sorted(universe - union)}"
    assert fold.test, f"fold {fold.name}: empty test set"


def cv_assign(
    ids: Iterable[int],
    hours: Mapping[int, float],
    n_splits: int = 5,
    seed: int = 0,
) -> list[list[int]]:
    """Profile-grouped CV groups balanced by hours (seeded LPT greedy). Returns sorted id lists."""
    pool = np.array(_ids(ids), dtype=np.int64)
    if len(pool) < n_splits:
        raise ValueError("fewer profiles than CV splits")
    rng = np.random.default_rng(seed)
    perm = pool[rng.permutation(len(pool))]
    order = sorted(perm.tolist(), key=lambda p: -hours[p])  # stable: permutation breaks ties
    load = np.zeros(n_splits)
    groups: list[list[int]] = [[] for _ in range(n_splits)]
    for pid in order:
        g = int(np.argmin(load))  # first lightest group
        groups[g].append(pid)
        load[g] += hours[pid]
    return [sorted(g) for g in groups]


def build_splits(
    fold_cfg: Mapping[str, Mapping[str, Iterable[int]]],
    all_ids: Iterable[int],
    hours: Mapping[int, float],
    hpo_profile: int,
    n_splits: int = 5,
    seed: int = 0,
) -> dict[str, Any]:
    """Materialise every fold of ``fold_cfg`` plus its CV assignment as a JSON-ready dict."""
    universe = _ids(all_ids)
    out: dict[str, Any] = {
        "profile_ids": list(universe),
        "hpo_profile": int(hpo_profile),
        "cv": {"n_splits": n_splits, "seed": seed, "balance_by": "hours",
               "pool": "per fold: train + val + hpo (test excluded)"},
        "folds": {},
    }
    for name, roles in fold_cfg.items():
        fold = make_fold(name, universe, roles.get("test", ()), roles.get("val", ()), roles.get("hpo", ()))
        assert hpo_profile not in fold.test, f"HPO profile {hpo_profile} is a test profile of fold {name}"
        groups = cv_assign(fold.pool, hours, n_splits, seed)
        out["folds"][name] = {
            **{r: list(getattr(fold, r)) for r in ROLES},
            "hours": {r: round(sum(hours[p] for p in getattr(fold, r)), 4) for r in ROLES},
            "cv_groups": groups,
            "cv_hours": [round(sum(hours[p] for p in g), 4) for g in groups],
        }
    return out


def save_splits(splits: Mapping[str, Any], path: Path | str) -> None:
    """Write ``splits.json``."""
    Path(path).write_text(json.dumps(splits, indent=1) + "\n", encoding="utf-8")


def load_splits(path: Path | str) -> tuple[dict[str, Fold], dict[str, list[list[int]]]]:
    """Read ``splits.json`` -> ({fold name: Fold}, {fold name: CV groups}); re-validates every fold."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    folds: dict[str, Fold] = {}
    cv: dict[str, list[list[int]]] = {}
    for name, f in d["folds"].items():
        fold = Fold(name, *(tuple(f[r]) for r in ROLES))
        validate_fold(fold, d["profile_ids"])
        folds[name] = fold
        cv[name] = [list(g) for g in f["cv_groups"]]
    return folds, cv
