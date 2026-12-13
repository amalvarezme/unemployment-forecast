"""Shared neural shell and E1 training schedule, adapted from the E1 timing probe."""

__provenance__ = {
    "revision": "research-concept-hamiltonian-informed-neural-forecasting-of-unemployment-r08.md",
    "sections": ["Model"],
    "equations": ['3', '4'],
    "invariants": ['solver_rejects_unresolved_and_nonfinite', 'fit_resolves_masked_loss'],
}

import math
import time

import torch
from torch import nn

from . import attribution
from .data import examples, HISTORY
from .dynamics import DTYPE, LATENT, DRIVERS, LADDER, PHCore, core, mlp

STEPS, BATCH, LR, LR_LATE, LATE = 300, 64, .01, .003, 225
WIDTHS = range(4, 129)
BOUND = .3  # decoder residual bound, as in the v4b.6 student the protocol builds on
BALANCE_LIMIT = 1e-8


class Shell(nn.Module):
    def __init__(self, arm, width, cached=True):
        super().__init__()
        self.core = core(arm, width)
        self.encoder = mlp([3*HISTORY, 24, 16, LATENT])
        self.decoder = mlp([LATENT, 12, 1])
        self.log_sigma = nn.Parameter(torch.tensor(math.log(.2), dtype=DTYPE))
        self.cached = cached and arm == 'b'
        self.reset_stats()

    def reset_stats(self):
        self.stats = dict(substeps={str(s): 0 for s in LADDER}, retries=0,
                          residual=0., fallback=0, evaluations=0, iterations=0, max_ratio=None,
                          balance=0. if isinstance(self.core, PHCore) else None)

    def initial(self, history):
        last = history[:, HISTORY-1]
        return torch.stack((last, torch.zeros_like(last)), 1) + self.encoder(history)

    def decode(self, x):
        return x[:, 0] + BOUND*self.decoder(x).squeeze(-1).tanh()

    def month(self, x, w, trace=None):
        if not torch.isfinite(x).all() or not torch.isfinite(w).all():
            raise ArithmeticError("nonfinite implicit solve input")
        stats = self.stats
        for s in LADDER:
            accepted = []
            y = x
            for _ in range(s):
                y, aux = self.core.substep(y, w, 1/s, collect=True)
                residual = float(aux['res_norm'].max())
                ratio = aux['contraction_ratio']
                # A first-iteration convergence has no previous error for a ratio.
                if not math.isfinite(residual) or not torch.isfinite(y).all():
                    raise ArithmeticError('nonfinite implicit solve')
                if aux['iters'] > 1 and not math.isfinite(ratio):
                    raise ArithmeticError('nonfinite contraction ratio')
                if float(aux['converged_frac']) != 1 or residual > self.core.tol or ratio > .5:
                    reason = f"ratio={ratio}, residual={residual}, converged={float(aux['converged_frac'])}"
                    break
                if stats['balance'] is not None:
                    balance = float(aux['balance_err'].abs().max())
                    if not math.isfinite(balance) or balance > BALANCE_LIMIT:
                        raise ArithmeticError(f'pH balance error: {balance}')
                    stats['balance'] = max(stats['balance'], balance)
                    if trace is not None:
                        accepted.append((float(aux['power'].sum())/s, float(aux['diss'].sum())/s,
                                         float(aux['balance_err'].item())))
                    stats['fallback'] += int(aux['fallback'].sum())
                    stats['evaluations'] += aux['fallback'].numel()
                stats['residual'] = max(stats['residual'], residual)
                stats['iterations'] = max(stats['iterations'], aux['iters'])
                if math.isfinite(ratio):
                    stats['max_ratio'] = max(stats['max_ratio'] or 0., ratio)
            else:
                stats['substeps'][str(s)] += 1
                if accepted:
                    forcing, dissipation, balance = map(sum, zip(*accepted))
                    trace.append(dict(step=len(trace)+1, energy=float(self.core.H(y).item()),
                                      forcing=forcing, dissipation=dissipation, balance=balance))
                return y
            if s != LADDER[-1]:
                stats['retries'] += 1
        raise ArithmeticError(f'unresolved solve at {s} substeps: {reason}')

    def forecast(self, history, w, steps, trace=None):
        x, ys = self.initial(history), []
        if self.cached:
            # Sharing autograd nodes changes gradient summation order and the
            # training trajectory. Keep differentiable calls identical to B.
            with torch.no_grad():
                self.core.weights = tuple(layer.weight_sn() for layer in self.core.f_layers)
        try:
            for t in range(steps):
                x = self.month(x, w[:, t], trace)
                ys.append(self.decode(x))
            out = torch.stack(ys, 1)
            if not torch.isfinite(out).all():
                raise ArithmeticError('nonfinite forecast')
            return out
        finally:
            if self.cached:
                self.core.weights = None


def params(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


def matched_widths():
    torch.manual_seed(0)
    target = params(Shell('ph', 16))
    widths, counts = {'ph': 16}, {'ph': target}
    for arm in ('a', 'b'):
        best = min(WIDTHS, key=lambda w: (abs(params(Shell(arm, w)) - target), w))
        counts[arm] = params(Shell(arm, best))
        if abs(counts[arm] - target) > .05*target:
            raise ValueError(f'Parameter matching failed for {arm}: {counts[arm]} vs {target}')
        widths[arm] = best
    return widths, counts


def fit(arm, width, data, seed=0, *, steps=STEPS, cached=True):
    """Fit one CPU member from scratch. No evaluation targets enter the loss."""
    if steps < 1:
        raise ValueError("positive training budget required")
    leads = data["leads"]
    losses = []
    torch.manual_seed(seed)
    net = Shell(arm, width, cached=cached)
    history, drivers, target = examples(data['z'], leads)
    optimizer = torch.optim.Adam(net.parameters(), lr=LR)
    sigma_steps = [lead-1 for lead in leads]

    start = time.perf_counter()
    for step in range(steps):
        if step == LATE:
            optimizer.param_groups[0]['lr'] = LR_LATE
        idx = torch.randint(len(history), (BATCH,))
        optimizer.zero_grad()
        try:
            y = net.forecast(history[idx], drivers[idx], max(leads))[:, sigma_steps]
        except ArithmeticError as exc:
            raise ArithmeticError(f'training step {step+1}: {exc}') from exc
        resolved = ~torch.isnan(target[idx])
        # Zero-fill unresolved targets before the loss: a masked NaN still poisons the gradient (0*NaN).
        r = (torch.where(resolved, target[idx], 0.) - y)/net.log_sigma.exp()
        term = .5*r.square()
        nll = term + net.log_sigma
        per_lead = [nll[resolved[:, j], j].mean() for j in range(len(leads)) if resolved[:, j].any()]
        loss = torch.stack(per_lead).mean()
        if not torch.isfinite(loss):
            raise ArithmeticError(f'nonfinite training loss at step {step+1}')
        losses.append(dict(step=step+1, loss=loss.item(), log_scale=net.log_sigma.item(),
                           loss_data=loss.item()-net.log_sigma.item()))
        loss.backward()
        optimizer.step()
    train = time.perf_counter() - start
    training = net.stats
    count = params(net)
    if not all(torch.isfinite(p).all() for p in net.parameters()):
        raise ArithmeticError('nonfinite fitted parameters')
    net.eval().requires_grad_(False)
    z = data['z']
    test_history = z[-HISTORY:].T.reshape(1, -1)
    test_drivers = z[-1, 1:].expand(1, max(leads), DRIVERS)
    net.reset_stats()
    start = time.perf_counter()
    trace = []
    center, scale = float(data["raw"][:, 0].mean()), float(data["raw"][:, 0].std())
    if data["constant"][0]:
        scale = 1.
    sigma = scale * net.log_sigma.exp().item()
    if not 0 < sigma < math.inf:
        raise ArithmeticError("nonfinite or zero observation spread")
    with torch.no_grad():
        try:
            y = net.forecast(test_history, test_drivers, max(leads), trace=trace)
            means = center + scale*y[0, sigma_steps]
            prediction = net.stats
            predict = time.perf_counter()-start
            net.reset_stats()
            median = torch.quantile(z[:, 1:], .5, dim=0)
            effects = attribution.explain(net, test_history, test_drivers, sigma_steps,
                                          means, center, scale, median)
        except ArithmeticError as exc:
            raise ArithmeticError(f"prediction: {exc}") from exc
    return dict(arm=arm, width=width, seed=seed, parameters=count, anchors=len(history),
                train_seconds=train, forecast_seconds=predict, seconds_per_step=train/steps,
                training=training, prediction=prediction, coalition_solver=net.stats,
                means=means.tolist(), sigma=sigma, history=losses, trace=trace,
                attribution=effects)
