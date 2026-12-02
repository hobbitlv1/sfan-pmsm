"""Step 25 (the specification (a), 71.13; addendum 71.14): the headline-form twins of the transfer variants and their run list.

Every twin equals its signed-residue variant of step 12 or step 18 except the model key ``copper_residue_nonneg``
(resolved model config, recipe, loss, parameter count); its run folders cannot collide with a name of the record; the
twin matrix has the 96 runs of the inventory; a twin model runs forward on a synthetic batch with non-negative
effective copper residues (``dyn.R[..., 0]``, the tensor the export reads). Synthetic only: no RWTH or HUST data is
loaded and nothing is trained."""

from __future__ import annotations

import importlib.util

import pytest
import torch

from thermal.data.load import REPO_ROOT
from thermal.models.sfan import SFANConfig
from thermal.train.sfan_runner import (RPOS_TWIN_OF, STEP12_VARIANTS, STEP18_VARIANTS, TRANSFER_RPOS_VARIANTS,
                                       VARIANTS, RunSpec, build_loss, build_model, model_config_dict, rpos_twin_name,
                                       train_config, ts_of)
from thermal.train.loop import config_dict

from test_sfan import randomize_, synthetic_inputs

KEY = "copper_residue_nonneg"
TWINS = sorted(RPOS_TWIN_OF)


def _script(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _resolved(spec: RunSpec) -> dict:
    return SFANConfig.from_dict(model_config_dict(spec)).to_dict()


def _args(cmd: str) -> dict[str, str]:
    a = cmd.split()
    return {a[i][2:]: a[i + 1] for i in range(len(a) - 1) if a[i].startswith("--") and not a[i + 1].startswith("--")}


# ------------------------------------------------------------------------------------------------
# the twins
# ------------------------------------------------------------------------------------------------
def test_twin_names_and_registry():
    assert RPOS_TWIN_OF == {
        "v3d-rpos-rwth-A": "v3d-rwth-A", "v3d-rpos-rwth-S1": "v3d-rwth-S1", "v3d-rpos-hust4": "v3d-hust4",
        "v3d-rpos-hust10": "v3d-hust10", "v3d-rpos-rwth-A2": "v3d-rwth-A2", "v3d-rpos-rwth-S3": "v3d-rwth-S3",
        "v3d-rpos-rwth-S1S3": "v3d-rwth-S1S3"}
    assert all(rpos_twin_name(b) == t for t, b in RPOS_TWIN_OF.items())
    assert set(TRANSFER_RPOS_VARIANTS) == set(RPOS_TWIN_OF)
    assert all(VARIANTS[t] is TRANSFER_RPOS_VARIANTS[t] for t in TWINS)
    # the tables of the record keep their members, and no twin name was registered before
    assert set(STEP12_VARIANTS) == {"v3d-rwth-A", "v3d-rwth-S1", "v3d-hust4", "v3d-hust10", "v3d-hust10b"}
    assert set(STEP18_VARIANTS) == {"v3d-rwth-A2", "v3d-rwth-S3", "v3d-rwth-S1S3"}
    assert not any(KEY in e.get("model", {}) for e in (*STEP12_VARIANTS.values(), *STEP18_VARIANTS.values()))
    for t, b in RPOS_TWIN_OF.items():               # the registry entry: the signed one plus the one model key
        e, eb = dict(TRANSFER_RPOS_VARIANTS[t]), dict(VARIANTS[b])
        assert e.pop("model") == {KEY: True} and "model" not in eb and e == eb, t
    with pytest.raises(ValueError):
        rpos_twin_name("rwth-A")


@pytest.mark.parametrize("twin", TWINS)
def test_twin_config_recipe_and_params_equal_but_one_key(twin):
    base = RPOS_TWIN_OF[twin]
    st, sb = RunSpec.from_variant(twin), RunSpec.from_variant(base)
    # resolved model config: the full dicts, equal except the one key
    ct, cb = _resolved(st), _resolved(sb)
    assert set(ct) == set(cb) and cb[KEY] is False and ct[KEY] is True
    assert {k: v for k, v in ct.items() if k != KEY} == {k: v for k, v in cb.items() if k != KEY}
    # the raw model dict (YAML + overrides): the same YAML, the key added
    rt, rb = model_config_dict(st), model_config_dict(sb)
    assert KEY not in rb and rt.pop(KEY) is True and rt == rb
    # the recipe: every RunSpec field except the name and the model override, the trainer config, the loss, Ts
    dt, db = st.as_dict(), sb.as_dict()
    assert dt.pop("variant") == twin and db.pop("variant") == base
    assert dt.pop("model") == {KEY: True} and db.pop("model") == {}
    assert dt == db
    assert (st.epochs, st.min_epochs, st.loss, st.dataset, st.fold, st.seed) == \
        (800, 800, "configs/loss/v1.yaml", sb.dataset, sb.fold, 0)
    assert st.loss_other_weight is None and st.dg.tag == "dg-slew2" and st.sensor_slew_k == 2.0
    assert config_dict(train_config(st)) == config_dict(train_config(sb)) and ts_of(st) == ts_of(sb) == 1.0
    assert build_loss(st)[1].to_dict() == build_loss(sb)[1].to_dict()
    # seeds and folds of the record: the same RunSpec for every fold and seed, the name the only difference
    for fold in ("paper", "cv3") if st.dataset == "rwth" else ("released",):
        for seed in (0, 1, 2):
            a = RunSpec.from_variant(twin, fold=fold, seed=seed, device="cuda", threads=1).as_dict()
            b = RunSpec.from_variant(base, fold=fold, seed=seed, device="cuda", threads=1).as_dict()
            a.pop("variant"), b.pop("variant"), a.pop("model"), b.pop("model")
            assert a == b
    # parameters: the same count; at the same seed the same initial weights (effective residues to float rounding)
    torch.manual_seed(0)
    mt = build_model(st)
    torch.manual_seed(0)
    mb = build_model(sb)
    assert mt.param_counts() == mb.param_counts()
    assert sum(p.numel() for p in mt.parameters()) == sum(p.numel() for p in mb.parameters())
    pt, pb = dict(mt.named_parameters()), dict(mb.named_parameters())
    assert set(pt) - set(pb) == {"dyn.R_raw"} and set(pb) - set(pt) == {"dyn.R"}
    assert all(torch.equal(pt[k], pb[k]) for k in pb if k != "dyn.R")
    assert torch.allclose(mt.dyn.R, mb.dyn.R, rtol=0, atol=1e-5)


def test_twin_parameter_counts_of_the_paper():
    """The counts the paper prints for the transfer models (1,039 / 1,065 / 1,075 / 1,355) hold for the twins."""
    want = {"v3d-rpos-rwth-A": 1_039, "v3d-rpos-rwth-S1": 1_065, "v3d-rpos-rwth-S1S3": 1_075, "v3d-rpos-hust4": 1_355,
            "v3d-rpos-hust10": 1_757}
    for t, n in want.items():
        torch.manual_seed(0)
        assert build_model(RunSpec.from_variant(t)).param_counts()["total"] == n, t


def _batch(cfg: SFANConfig, B: int = 2, T: int = 96):
    """Synthetic inputs shaped for ``cfg``: phi with the copper channel non-negative, y0 for every output."""
    phi, tc, ta, y0, mask = synthetic_inputs(B, T, torch.float64, seed=7, lengths=[T, T - 30])
    names = cfg.phi_all
    if len(names) <= phi.shape[-1]:
        phi = phi[..., :len(names)].clone()
    else:
        phi = torch.cat([phi, phi[..., : len(names) - phi.shape[-1]]], dim=-1)
    phi[..., names.index(cfg.copper_phi_name)] = phi[..., 0] ** 2
    n_out = len(cfg.outputs)
    y0 = torch.cat([y0] * (n_out // 4 + 1), dim=1)[:, :n_out]
    return phi, tc, ta, y0, mask


@pytest.mark.parametrize("twin", TWINS)
def test_twin_forward_and_nonnegative_copper_residues(twin):
    torch.manual_seed(0)
    m = build_model(RunSpec.from_variant(twin))
    m = randomize_(m, seed=5).double()
    with torch.no_grad():                           # copper raw values pushed negative: softplus keeps R >= 0
        m.dyn.R_raw[..., 0] = -3.0 - m.dyn.R_raw[..., 0].abs()
    cfg = m.cfg
    phi, tc, ta, y0, mask = _batch(cfg)
    kw = {}
    if cfg.innovation_on:                           # S3 twins read the measured stator through the innovation
        kw["sensor"] = tc + 5.0 + torch.sin(torch.arange(phi.shape[1], dtype=tc.dtype) / 20.0)
    for init in ("cold", "oracle-lsq"):
        out = m.forward_profiles(phi, tc, ta, mask, init=init, y0=y0, **kw)
        assert out.y.shape == (2, 96, len(cfg.outputs)) and torch.isfinite(out.y[mask]).all(), init
    R = m.dyn.R                                     # the effective residues, as the export reads them
    assert R.shape[0] == len(cfg.outputs) and (R[..., 0] > 0).all()
    assert (m.dyn.R_raw[..., 0] < 0).all()          # the raw parameter is negative, the residue is not
    assert (R[..., 1:] < 0).any()                   # the learned channels keep either sign


# ------------------------------------------------------------------------------------------------
# the twin matrix
# ------------------------------------------------------------------------------------------------
def _old_names() -> set[str]:
    """Every run folder name of the record's step-12 matrix (114 runs) and step-18 development matrix (54 runs)."""
    s12 = _script("s12", "12_transfer.py")
    runs = [_args(c) for c in s12.matrix_commands()]
    runs += [{"dataset": "rwth", "fold": f, "variant": v, "seed": str(s)}
             for f in ("paper", "cv0", "cv1", "cv2", "cv3", "cv4") for v in STEP18_VARIANTS for s in (0, 1, 2)]
    assert len(runs) == 168
    names = set()
    for r in runs:
        sp = RunSpec.from_variant(r["variant"], fold=r["fold"], seed=int(r["seed"]))
        names |= {sp.run_name(t) for t, _ in sp.eval_inits} | {sp.run_name("oracle-run-steady")}
    return names


def test_twin_matrix_is_the_inventory():
    s25 = _script("s25", "25_transfer_rpos.py")
    s12 = _script("s12", "12_transfer.py")
    cmds = s25.matrix_commands()
    assert len(cmds) == 96 and len(set(cmds)) == 96
    runs = [_args(c) for c in cmds]
    assert all(c.startswith("python -I -X utf8 scripts/12_transfer.py train ") for c in cmds)
    assert all(r["device"] == "cuda" and r["threads"] == "1" and r["runs-root"] == "reports/runs/step25_transfer_rpos"
               for r in runs)
    assert all(r["variant"] in TRANSFER_RPOS_VARIANTS for r in runs)
    assert all(TRANSFER_RPOS_VARIANTS[r["variant"]]["dataset"] == r["dataset"] for r in runs)
    # folds and seeds of the record, per twin
    per: dict[str, set[tuple[str, int]]] = {}
    for r in runs:
        per.setdefault(r["variant"], set()).add((r["fold"], int(r["seed"])))
    rwth = {(f, s) for f in ("paper", "cv0", "cv1", "cv2", "cv3", "cv4") for s in (0, 1, 2)}
    assert per == {**{t: rwth for t in ("v3d-rpos-rwth-A", "v3d-rpos-rwth-S1", "v3d-rpos-rwth-A2", "v3d-rpos-rwth-S3",
                                        "v3d-rpos-rwth-S1S3")},
                   "v3d-rpos-hust4": {("released", s) for s in (0, 1, 2)},
                   "v3d-rpos-hust10": {("released", s) for s in (0, 1, 2)}}
    assert set(s25.RWTH_FOLDS) <= set(s12.FOLDS["rwth"]) and tuple(s25.SEEDS) == tuple(s12.SEEDS)
    assert not any(r["fold"] == "paper-b" or r["variant"].endswith("hust10b") for r in runs)
    # seed-major order
    assert [int(r["seed"]) for r in runs] == sorted(int(r["seed"]) for r in runs)
    # no run folder of a twin can carry a name of the record (and the roots differ as well)
    new = set()
    for r in runs:
        sp = RunSpec.from_variant(r["variant"], fold=r["fold"], seed=int(r["seed"]))
        new |= {sp.run_name(t) for t, _ in sp.eval_inits} | {sp.run_name("oracle-run-steady")}
    assert len(new) == 96 * 4 and not new & _old_names()
    assert (REPO_ROOT / s25.DEFAULT_RUNS_ROOT).resolve() != s25.STEP12_RUNS_ROOT.resolve()


def test_twin_matrix_refuses_the_step12_root_and_lists(capsys):
    s25 = _script("s25", "25_transfer_rpos.py")
    for root in ("reports/runs/step12", "reports/runs/step12/rwth", str(REPO_ROOT / "reports" / "runs" / "step12")):
        with pytest.raises(SystemExit):
            s25.matrix_commands(runs_root=root)
    assert s25.main(["matrix", "--list"]) == 0
    out, err = capsys.readouterr()
    assert len(out.strip().splitlines()) == 96 and "# 96 runs" in err


def test_twin_matrix_run_spawns_train_only(tmp_path, monkeypatch):
    """``matrix --run`` starts ``scripts/12_transfer.py train`` and nothing else, appends to the logs, counts the
    failures."""
    import subprocess

    s25 = _script("s25", "25_transfer_rpos.py")
    seen = []

    def fake_call(cmd, stdout=None, cwd=None, env=None, **kw):
        seen.append((cmd, cwd, env))
        stdout.write("fake\n")
        return 1 if "--fold cv4" in " ".join(cmd) else 0

    monkeypatch.setattr(subprocess, "call", fake_call)
    root = str(tmp_path / "twin_root")
    log = tmp_path / "twin_root" / "logs" / "rwth_paper_v3d-rpos-rwth-A_0.log"
    log.parent.mkdir(parents=True)
    log.write_text("earlier\n", encoding="utf-8")
    bad = s25.run_matrix("cuda", 1, 2, None, root)
    assert len(seen) == 96 and bad == 5 * 3                       # cv4 of five rwth twins x three seeds
    for cmd, cwd, env in seen:
        assert cmd[1:5] == ["-I", "-X", "utf8", str(REPO_ROOT / "scripts" / "12_transfer.py")] and cmd[5] == "train"
        assert cwd == REPO_ROOT and env["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8" and env["OMP_NUM_THREADS"] == "1"
        assert cmd[cmd.index("--runs-root") + 1] == root and cmd[cmd.index("--device") + 1] == "cuda"
    text = log.read_text(encoding="utf-8")
    assert text.startswith("earlier\n") and text.rstrip().endswith("fake")
    assert len(list((tmp_path / "twin_root" / "logs").glob("*.log"))) == 96
    seen.clear()
    assert s25.run_matrix("cuda", 1, 1, "--variant v3d-rpos-hust4 ", root) == 0 and len(seen) == 3
