"""Generic trainer smoke tests (2 epochs on tiny synthetic problems): window mode, profile-sequence mode
with TBPTT carry, schedules, early stopping, EMA, run artefacts."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from thermal.data.features import onepole
from thermal.data.windows import ProfileStore, WindowLoader, WindowSpec, profile_windows
from thermal.train.adapters import ProfileArrays, ProfileBatcher, seq_masked_mse_step, tbptt_chunks, window_mse_step
from thermal.train.early_stop import EarlyStopper, composite_score
from thermal.train.logging import RunDir, read_log
from thermal.train.loop import TrainConfig, fit
from thermal.train.schedule import LRSchedule


def _toy(rng: np.random.Generator, n_prof: int = 3, T: int = 400):
    xs, ys = {}, {}
    for p in range(n_prof):
        u = np.repeat(rng.uniform(-1, 1, T // 20), 20)[:, None]
        xs[p] = u.astype(np.float32)
        ys[p] = (20.0 + 5.0 * onepole(u, 5.0)).astype(np.float32)       # "temperature" in K
    return xs, ys


class WinModel(torch.nn.Module):
    def __init__(self, L: int) -> None:
        super().__init__()
        self.lin = torch.nn.Linear(L, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x[:, :, 0])


def test_window_mode_two_epochs(tmp_path, rng: np.random.Generator) -> None:
    xs, ys = _toy(rng)
    yz = {p: (y - 20.0) / 5.0 for p, y in ys.items()}
    store = ProfileStore({p: xs[p] for p in (0, 1)}, {p: yz[p] for p in (0, 1)})
    spec = WindowSpec(16)
    loader = WindowLoader(store, spec, batch_size=64, stride=2, seed=0)
    torch.manual_seed(0)
    model = WinModel(16)

    def predict(m, prof: ProfileArrays) -> np.ndarray:
        return m(torch.from_numpy(profile_windows(prof.x, spec))).detach().numpy() * 5.0 + 20.0

    val = [ProfileArrays(2, xs[2], ys[2].astype(np.float64))]
    cfg = TrainConfig(epochs=2, lr=1e-2, schedule="cosine", warmup_epochs=2, grad_clip=1.0, ema_decay=0.9,
                      patience=None, score_metric="linf", num_threads=1)
    run = RunDir("toy", tmp_path)
    before = predict(model, val[0])
    res = fit(model, loader.epoch, window_mse_step, predict, val, cfg, run=run)
    assert res.epochs_run == 2 and res.best_epoch in (0, 1)
    log = read_log(run.file("log.csv"))
    assert len(log) == 2 and float(log[0]["lr"]) == pytest.approx(1e-2 * 0.5)      # warm-up epoch 0
    assert run.file("best.pt").exists()
    after = predict(model, val[0])
    err_before = np.abs(before - val[0].y).max()
    err_after = np.abs(after - val[0].y).max()
    assert math.isfinite(res.best_score) and err_after < err_before


class OnePoleSeq(torch.nn.Module):
    """h_t = a h_{t-1} + (1 - a)(w u_t + b): a tiny strictly proper sequence model."""

    def __init__(self) -> None:
        super().__init__()
        self.logit_a = torch.nn.Parameter(torch.tensor(2.0))
        self.w = torch.nn.Parameter(torch.tensor(0.1))
        self.b = torch.nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a = torch.sigmoid(self.logit_a)
        outs = []
        for t in range(x.shape[1]):
            h = a * h + (1 - a) * (self.w * x[:, t, 0:1] + self.b)
            outs.append(h)
        return torch.stack(outs, dim=1), h


def test_profile_sequence_mode_tbptt(tmp_path, rng: np.random.Generator) -> None:
    xs, ys = _toy(rng)
    yz = {p: (y - 20.0) / 5.0 for p, y in ys.items()}
    lens = {0: 400, 1: 250}
    batcher = ProfileBatcher([xs[p][:lens[p]] for p in (0, 1)], [yz[p][:lens[p]] for p in (0, 1)], (0, 1),
                             inits=[yz[p][0] for p in (0, 1)], chunk=64)
    chunks = list(batcher.epoch(0))
    assert len(chunks) == 7 and chunks[0].first and not chunks[1].first and chunks[0].x.shape == (2, 64, 1)
    assert chunks[-1].mask[1].sum() == 0 and chunks[-1].mask[0].sum() == 400 - 6 * 64

    seen_first = []

    def step(m, batch, carry):
        seen_first.append(batch.first)
        h = batch.init if batch.first else carry.detach()
        out, h = m(batch.x, h)
        w = batch.mask.to(out.dtype).unsqueeze(-1)
        return (((out - batch.y) ** 2) * w).sum() / w.sum().clamp_min(1.0), h

    def predict(m, prof: ProfileArrays) -> np.ndarray:
        out, _ = m(torch.from_numpy(prof.x)[None], torch.from_numpy(prof.extra["h0"])[None])
        return out[0].detach().numpy() * 5.0 + 20.0

    torch.manual_seed(0)
    model = OnePoleSeq()
    val = [ProfileArrays(2, xs[2], ys[2].astype(np.float64), {"h0": yz[2][0]})]
    cfg = TrainConfig(epochs=2, lr=5e-2, optimizer="adam", schedule="step", milestones=(1,), gamma=0.5,
                      grad_clip=None, patience=None, restore_best=False, score_metric="linf", num_threads=1)
    res = fit(model, batcher.epoch, step, predict, val, cfg, run=RunDir("toyseq", tmp_path))
    assert res.epochs_run == 2
    assert seen_first == [True] + [False] * 6 + [True] + [False] * 6     # carry reset every epoch
    log = read_log(tmp_path / "toyseq" / "log.csv")
    assert float(log[1]["lr"]) == pytest.approx(2.5e-2)


def test_seq_masked_mse_and_chunks() -> None:
    class Ident(torch.nn.Module):
        def forward(self, x, mask):
            return x

    from thermal.train.adapters import pad_profiles, SeqBatch
    x, y, m, n = pad_profiles([np.ones((3, 1)), np.ones((5, 1))], [np.zeros((3, 1)), np.zeros((5, 1))])
    b = SeqBatch(torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(m), (0, 1), n)
    loss, _ = seq_masked_mse_step(Ident(), b)
    assert float(loss) == pytest.approx(1.0)                         # padding ignored
    assert [c.t0 for c in tbptt_chunks(b, 2)] == [0, 2, 4]


def test_schedules_and_early_stop() -> None:
    cos = LRSchedule("cosine", epochs=10, base_lr=1e-2, warmup_epochs=2, min_lr=1e-4)
    assert cos.factor(0) == pytest.approx(0.5) and cos.factor(2) == pytest.approx(1.0)
    assert cos.factor(10) == pytest.approx(1e-2)
    pl = LRSchedule("plateau", base_lr=1e-3, min_lr=1e-6, plateau_patience=2, plateau_factor=0.1)
    for v in (1.0, 1.0, 1.0):
        pl.observe(v)
    assert pl.factor(3) == pytest.approx(0.1)
    st = LRSchedule("step", milestones=(75,), gamma=0.5)
    assert st.factor(74) == 1.0 and st.factor(75) == 0.5
    es = EarlyStopper(patience=2)
    assert es.update(3.0, 0) and not es.update(3.5, 1) and not es.should_stop and not es.update(4.0, 2)
    assert es.should_stop and es.best_epoch == 0
    assert composite_score([1.0, 3.0, float("nan")]) == pytest.approx(2.0 + 1.5)
    assert composite_score([float("nan")]) == math.inf


def test_min_epochs_blocks_early_stopping(tmp_path, rng: np.random.Generator) -> None:
    xs, ys = _toy(rng)
    store = ProfileStore({0: xs[0]}, {0: (ys[0] - 20.0) / 5.0})
    spec = WindowSpec(4)
    loader = WindowLoader(store, spec, batch_size=128, seed=0)

    def predict(m, prof: ProfileArrays) -> np.ndarray:
        return m(torch.from_numpy(profile_windows(prof.x, spec))).detach().numpy() * 5.0 + 20.0

    val = [ProfileArrays(1, xs[1], ys[1].astype(np.float64))]
    base = dict(epochs=6, lr=0.0, schedule="constant", patience=1, score_metric="linf", num_threads=1)
    torch.manual_seed(0)
    r1 = fit(WinModel(4), loader.epoch, window_mse_step, predict, val, TrainConfig(**base))
    torch.manual_seed(0)
    r2 = fit(WinModel(4), loader.epoch, window_mse_step, predict, val, TrainConfig(**base, min_epochs=5))
    assert r1.epochs_run == 2 and r1.stopped_early        # lr = 0: no improvement after the first eval
    assert r2.epochs_run == 5 and r2.stopped_early
