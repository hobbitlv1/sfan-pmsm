"""TNN port (one Euler step vs a numpy re-computation, oracle output at t = 0) and EWMA-TCN (conv
equivalence, causality / receptive field, parameter count)."""

from __future__ import annotations

import numpy as np
import torch

from thermal.data.load import COLUMNS, TARGET_COLUMNS
from thermal.models.ewma_tcn import CausalConv1d, EwmaTCN, n_params
from thermal.models.tnn_ref import TNN, adjacency_index, initial_state, scripted


def test_adjacency_index_matches_notebook_rule() -> None:
    adj = adjacency_index(6, 4)
    assert adj.shape == (4, 6)
    full = adjacency_index(6, 6)
    assert np.array_equal(full, full.T) and np.all(np.diag(full) == 0)
    assert sorted(full[np.triu_indices(6, 1)].tolist()) == list(range(15))


def test_tnn_step_matches_numpy() -> None:
    torch.manual_seed(0)
    m = TNN(n_inputs=9, temp_idx=(5, 6))
    x = torch.rand(3, 2, 9)
    h0 = torch.rand(3, 4) * 0.4
    out, h1 = m(x[:, :1], h0)
    c = m.cell
    z = torch.cat([x[:, 0], h0], dim=1).numpy().astype(np.float64)
    Wg, bg = c.conductance_net[0].weight.detach().numpy(), c.conductance_net[0].bias.detach().numpy()
    W1, b1 = c.ploss[0].weight.detach().numpy(), c.ploss[0].bias.detach().numpy()
    W2, b2 = c.ploss[2].weight.detach().numpy(), c.ploss[2].bias.detach().numpy()
    g = np.abs(1.0 / (1.0 + np.exp(-(z @ Wg.T + bg))))
    P = np.abs(np.tanh(z @ W1.T + b1) @ W2.T + b2)
    h = h0.numpy().astype(np.float64)
    temps = np.concatenate([h, x[:, 0, 5:7].numpy()], axis=1)
    adj = adjacency_index(6, 4)
    q = np.stack([np.sum((temps - h[:, [i]]) * g[:, adj[i]], axis=1) for i in range(4)], axis=1)
    ref = np.clip(h + 0.5 * np.exp(c.caps.detach().numpy()) * (q + P), -1, 5)
    np.testing.assert_allclose(h1.detach().numpy(), ref, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(out[:, 0].detach().numpy(), h0.numpy())        # output = state before update
    assert sum(p.numel() for p in m.parameters()) == 506


def test_tnn_scripted_equals_eager() -> None:
    torch.manual_seed(1)
    m = TNN()
    s = scripted(m)
    x = torch.rand(2, 20, 9)
    h0 = torch.rand(2, 4) * 0.3
    torch.testing.assert_close(m(x, h0)[0], s(x, h0)[0])


def test_initial_state_protocols() -> None:
    raw = np.zeros((5, len(COLUMNS)), dtype=np.float32)
    raw[0, COLUMNS.index("coolant")] = 40.0
    for j, t in enumerate(TARGET_COLUMNS):
        raw[0, COLUMNS.index(t)] = 50.0 + j
    np.testing.assert_allclose(initial_state(raw, "oracle", COLUMNS, TARGET_COLUMNS) * 200, [50, 51, 52, 53], rtol=1e-6)
    np.testing.assert_allclose(initial_state(raw, "cold", COLUMNS, TARGET_COLUMNS) * 200, [40] * 4, rtol=1e-6)


def test_causal_conv_equals_conv1d() -> None:
    torch.manual_seed(0)
    c = CausalConv1d(5, 3, kernel=2, dilation=4)
    x = torch.randn(2, 17, 5)
    ref = c.conv(torch.nn.functional.pad(x.transpose(1, 2), (4, 0))).transpose(1, 2)
    torch.testing.assert_close(c(x), ref, rtol=1e-5, atol=1e-6)


def test_tcn_causality_receptive_field_and_size() -> None:
    torch.manual_seed(0)
    m = EwmaTCN()
    assert n_params(m) == 7924 and m.receptive_field == 16
    x = torch.randn(1, 32, 108)
    y = m(x)
    x2 = x.clone()
    x2[:, :32 - 16] += 5.0                     # outside the receptive field of the last output
    torch.testing.assert_close(m(x2), y)
    x3 = x.clone()
    x3[:, -1] += 1.0
    assert not torch.allclose(m(x3), y)
    assert y.shape == (1, 4)
