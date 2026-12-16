"""Cayley response invariants (Eq. 4-5): energy balance and exact ranges."""

import pytest
import torch

from Unemployment_Forecast.cayley import envelope, response


def tensor(values):
    return torch.tensor(values, dtype=torch.float64)


def direct_next(k, state, drive, decay, offset, gain):
    """Independent midpoint solve of (I - A/2) z' = (I + A/2) z + u."""
    a = offset + gain * k
    operator = torch.stack((-decay[..., 0].expand_as(a), -a, a, -decay[..., 1].expand_as(a)), dim=-1)
    operator = operator.reshape(*a.shape, 2, 2)
    half = operator / 2
    identity = torch.eye(2, dtype=state.dtype)
    rhs = ((identity + half) @ state.unsqueeze(-1)) + drive.unsqueeze(-1)
    return torch.linalg.solve(identity - half, rhs).squeeze(-1)


def direct_delta(k, state, drive, read, decay, offset, gain):
    at_k = direct_next(k, state, drive, decay, offset, gain)
    baseline = direct_next(torch.zeros_like(k), state, drive, decay, offset, gain)
    return ((at_k - baseline) * read).sum(dim=-1)


def test_skew_energy_balance():
    k = tensor([-1.3, 0.0, 1.8])
    state = tensor([[1.0, 2.0], [-2.0, 1.0], [0.3, -1.5]])
    drive = tensor([[0.0, 0.0], [0.3, -0.1], [0.8, 1.2]])
    decay = tensor([[0.0, 0.0], [0.4, 0.8], [1.2, 0.1]])
    offset = tensor([0.3, -0.2, -1.4])
    gain = tensor([3.0, 1.1, -2.3])
    baseline = direct_next(torch.zeros_like(k), state, drive, decay, offset, gain)
    columns = []
    for read in torch.eye(2, dtype=k.dtype):
        read = read.expand_as(state)
        observed = response(k, state, drive, read, decay, offset, gain)
        expected = direct_delta(k, state, drive, read, decay, offset, gain)
        torch.testing.assert_close(observed, expected, rtol=1e-13, atol=1e-13)
        assert observed[1].item() == 0.0  # zero cycle, zero change
        columns.append(observed)
    step = baseline + torch.stack(columns, dim=-1)
    midpoint = (state + step) / 2
    change = (step.square() - state.square()).sum(dim=-1) / 2
    balance = (midpoint * drive - decay * midpoint.square()).sum(dim=-1)
    # H(z') - H(z) = -m'Dm + m'u: the skew term contributes nothing.
    torch.testing.assert_close(change, balance, rtol=1e-13, atol=1e-13)
    assert change[0].item() == pytest.approx(0.0, abs=1e-13)  # zero decay and drive: lossless
    # Shifting the skew gain moves the response but never the balance identity.
    for scale in (0.5, 2.0):
        other = direct_next(k, state, drive, decay, offset * scale, gain * scale)
        mid = (state + other) / 2
        lhs = (other.square() - state.square()).sum(dim=-1) / 2
        torch.testing.assert_close(lhs, (mid * drive - decay * mid.square()).sum(dim=-1),
                                   rtol=1e-12, atol=1e-12)


def test_exact_range_contains_grid():
    # d(k) = 2k / (1 + k^2): both endpoints of [0.5, 2] give 0.8, the interior value at 1 is 1.
    args = (tensor([[1, 0]]), tensor([[0, 0]]), tensor([[0, 1]]),
            tensor([[0, 0]]), tensor([0]), tensor([2]))
    low, high = envelope(tensor([0.5]), tensor([2.0]), *args)
    torch.testing.assert_close(response(tensor([0.5]), *args), tensor([0.8]))
    torch.testing.assert_close(response(tensor([2.0]), *args), tensor([0.8]))
    torch.testing.assert_close(high, tensor([1.0]))  # an endpoint-only check would say 0.8
    torch.testing.assert_close(low, tensor([0.8]))
    # Both interior extrema over [-3, 3] are missed by the endpoints.
    low, high = envelope(tensor([-3.0]), tensor([3.0]), *args)
    torch.testing.assert_close(low, tensor([-1.0]))
    torch.testing.assert_close(high, tensor([1.0]))
    assert response(tensor([-3.0]), *args).item() > low.item()
    assert response(tensor([3.0]), *args).item() < high.item()
    # Random systems: the range contains every sample of a dense independent solve grid and is tight.
    g = torch.Generator().manual_seed(108)
    n, size = 24, 8193
    state, drive, read, decay = torch.rand(4, n, 2, generator=g, dtype=torch.float64)
    state, drive, read = 2 * state - 1, 2 * drive - 1, 2 * read - 1
    offset, gain = 6 * torch.rand(2, n, generator=g, dtype=torch.float64) - 3
    lo = torch.linspace(-3, 1, n, dtype=torch.float64)
    hi = lo + torch.linspace(0, 5, n, dtype=torch.float64)
    system = (state, drive, read, decay, offset, gain)
    grid = lo + (hi - lo) * torch.linspace(0, 1, size, dtype=lo.dtype)[:, None]
    samples = direct_delta(grid, *system)
    low, high = envelope(lo, hi, *system)
    assert torch.all(low <= samples.min(dim=0).values + 1e-12)
    assert torch.all(high >= samples.max(dim=0).values - 1e-12)
    torch.testing.assert_close(low, samples.min(dim=0).values, rtol=0, atol=3e-7)
    torch.testing.assert_close(high, samples.max(dim=0).values, rtol=0, atol=3e-7)


def test_gradients_and_degenerate_rows():
    lo, hi = tensor([-3, -2, -1, 3, 0, 1]), tensor([3, 2, 3, 3, 3, 3])
    state = tensor([[1, 0]] * 6)
    drive = tensor([[0, 0]] * 6)
    read = tensor([[1, 0], [0, 1], [0, 0], [0, 1], [1, 0], [0, 1]])
    decay = tensor([[0, 0]] * 6)
    offset, gain = tensor([0, 1, -1, 0, 0, 0]), tensor([2, 0, -2, 2, 2, 2])
    inputs = (lo, hi, state, drive, read, decay, offset, gain)
    for value in inputs:
        value.requires_grad_()
    low, high = envelope(*inputs)
    torch.testing.assert_close(low, tensor([-1.8, 0, 0, 0.6, -1.8, 0.6]))
    torch.testing.assert_close(high, tensor([0, 0, 0, 0.6, 0, 1]))
    (low + high).sum().backward()
    assert all(torch.isfinite(value.grad).all() for value in inputs)
    # A tiny gain shift survives a nonzero offset.
    shifted = response(tensor([1e-18]), tensor([[1, 0]]), tensor([[0, 0]]),
                       tensor([[0, 1]]), tensor([[0, 0]]), tensor([1]), tensor([2]))
    torch.testing.assert_close(shifted, tensor([9.6e-19]), rtol=1e-13, atol=0)
