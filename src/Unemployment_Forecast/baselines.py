"""Comparators of the stability and forecast contrasts, all origin-only (Eq. 8).

* the matched v3 comparator (`Model`, `inputs`, `anchor`, `loss`, `train`),
  ported from `datasets/ia-hln-v3/model_v3.py` and `study_v3.py`: the release
  conditioned IA-HLN whose encoder sees a mask-aware row and whose shift is the
  closest-to-zero endpoint of a linear support interval;
* the observable OLS anchor shared by v3 and v4, fitted on the training
  partition only (`anchor`);
* seasonal persistence, lagged OLS and the regression with SARIMA errors on the
  conditional grid of the national study, adapted to a period parameter, plus a
  `statsmodels` reference of the same model family.

Every baseline receives the series and an `origin`; nothing after the origin
is read, which `baseline_uses_origin_information_only` verifies by perturbing
the future.
"""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy

import numpy as np
import torch as t

from . import releases
from .accounting import decode
from .bottleneck import edge_support
from .encoders import IAHLN

__provenance__ = {
    "revision": "research-concept-hamiltonian-informed-neural-forecasting-of-unemployment-r13.md",
    "sections": ["Data and evaluation"],
    "equations": ["8"],
    "invariants": ["baseline_uses_origin_information_only"],
}

#: Frozen v3 settings (datasets/ia-hln-v3/settings.json) re-estimated here, never reused as weights.
V3 = dict(seeds=(801, 802, 803), epochs=24, learning_rate=0.005, row_slack_thousands=2.0,
          total_slack_fraction=0.02, damping=1.0, worst_weight=0.25)


# ---------------------------------------------------------------- v3 comparator
def inputs(history, visible, quarter=None, slack=1., band=None):
    """All counts in thousands. No labels, true current margins or latent cells.

    `band` (E, U and fractional total tolerances, `joint.calibrate`) replaces the
    fixed v3 slack by the same calibrated pre-2015 box the proposed model sees.
    """
    h, v = t.as_tensor(history), t.as_tensor(visible)
    previous = h[:, -1]
    proxy = previous.sum(1)
    total = proxy.sum(1)
    missing = v.isnan()
    count = missing.sum((1, 2))
    complete = count == 0
    empty = count == 9
    fixed = v.nan_to_num()
    delta = V3["row_slack_thousands"] * slack
    tol = V3["total_slack_fraction"] * slack
    totals = total[:, None] * v.new_tensor([1 - tol, 1 + tol])
    lower, upper = (proxy - delta).clamp_min(0), proxy + delta
    lower[:, 2], upper[:, 2] = 0., totals[:, 1]
    if band is not None:
        from .joint import limits
        lower, upper, totals = (t.as_tensor(x).clone() for x in limits(previous.numpy(), np.asarray(band)))
    lower[complete] = upper[complete] = fixed[complete].sum(2)
    totals[complete] = lower[complete].sum(1, keepdim=True)
    _, _, valid = edge_support(t.zeros_like(v), v, lower, upper, totals)
    active = valid & ~empty

    # Previous-cell carry is only a predictor, never an input constraint; an
    # incompatible release is discarded for the fallback.
    fill = t.where(missing, previous, fixed)
    fill = t.where(active[:, None, None], fill, previous)
    series = t.cat((h, fill[:, None]), dim=1)
    levels = releases.linked_rates(series)
    diffs = (series.sum(3) - series.sum(2))[:, :, :2] / series.sum((2, 3))[:, :, None]
    q = t.zeros(len(v), dtype=t.long) if quarter is None else t.as_tensor(quarter)
    season = t.eye(4)[q % 4]
    flags = v.new_zeros(len(v), 4, 9)
    flags[:, -1] = t.where(valid[:, None], missing.flatten(1).to(v.dtype), 1.)
    x = t.cat([(levels - v.new_tensor([60, 55, 10])) / 10, 100 * diffs,
               season[:, None].expand(-1, 4, -1), flags], dim=-1)
    prev = levels[:, -2]
    features = t.cat([v.new_ones(len(v), 1), season[:, 1:], prev[:, [0, 2]],
                      (levels[:, 0] - prev)[:, [0, 2]], (levels[:, -1] - prev)[:, [0, 2]],
                      (~active)[:, None].to(v.dtype)], 1)
    return dict(x=x, design=features, ref=prev, total=total, previous=previous,
                visible=v, lower=lower, upper=upper, totals=totals, active=active,
                feasible=valid, missing=count)


def anchor(d, y=None, beta=None):
    """Observable OLS forecast; `beta` is fitted on the training partition only."""
    if beta is None:
        beta = t.linalg.lstsq(d["design"], y - d["ref"], driver="gelsd").solution
        d["beta"] = beta
    raw = d["ref"] + d["design"] @ beta
    return decode(raw, raw.new_zeros(len(raw)), "exact")


class Model(IAHLN):
    """Four conditional impulse gains for net EU, UI, IE and gross mobility."""

    def __init__(self, encoder, arm):
        super().__init__(18, encoder, arm)
        self.register_buffer("contrast", t.tensor([
            [[0, 1, 0], [-1, 0, 0], [0, 0, 0]], [[0, 0, 0], [0, 0, 1], [0, -1, 0]],
            [[0, 0, -1], [0, 0, 0], [1, 0, 0]], [[0, 1, 1], [1, 0, 1], [1, 1, 0]]], dtype=t.float64))

    def dynamics_for(self, d):
        j, r, a, inv = self.dynamics()
        n = len(d["x"])
        if self.arm in ("free", "static"):
            return a.expand(n, 4, 4), inv.expand(n, 4, 4)
        # Condition on release geometry, never on the hidden answers.
        g = V3["damping"] * d["missing"].double() / 9
        eye = t.eye(4)
        half = (j - r - g[:, None, None] * eye) / 2
        inv = t.linalg.solve(eye - half, eye.expand(n, 4, 4))
        return inv @ (eye + half), inv

    def forward(self, d):
        h = self.encode(d["x"])
        a, inv = self.dynamics_for(d)
        state = h.new_zeros(len(h), 4, 1)
        for pulse in self.observable(h).unbind(1):
            state = a @ state + inv @ (.1 * pulse.unsqueeze(-1))
        raw = d["base"] + state[:, :3, 0]
        raw = t.where(d["feasible"][:, None], raw, d["base"])
        row = t.eye(4)[2:3].expand(len(h), 1, 4)
        kernels = []
        for _ in range(4):
            kernels.append((row @ inv).squeeze(1))
            row = row @ a
        gains = (self.port(h) * t.stack(kernels[::-1], 1)).sum(-1) * .1
        if self.arm == "no_flow":
            gains = gains * 0
        w = t.einsum("ni,ijk->njk", gains, self.contrast) * 100 / d["total"][:, None, None]
        low, high, valid = edge_support(w, d["visible"], d["lower"], d["upper"], d["totals"])
        center = (w * d["previous"]).sum((1, 2))
        active = d["active"] & (self.arm != "no_flow")
        lo = t.where(active, low - center, 0.)
        hi = t.where(active, high - center, 0.)
        observed = (w * (d["visible"] - d["previous"]).nan_to_num()).sum((1, 2))
        # Closest-to-zero admissible shift; no orientation asserted across zero.
        effect = lo.relu() - (-hi).relu()
        return dict(pred=decode(raw, effect, "exact"), raw=raw, lo=lo, hi=hi, w=w,
                    observed=t.where(active, observed, 0.), effect=effect,
                    active=active, feasible=valid)


def loss(o, y, arm):
    def mse(p):
        return (p - y).square().mean(1)
    observed = mse(o["pred"])
    worst = t.maximum(*(mse(decode(o["raw"], o[k], "exact")) for k in ("lo", "hi")))
    alpha = 0 if arm == "plain" else V3["worst_weight"]
    return ((1 - alpha) * observed + alpha * worst).mean()


def build(clean, partial, keys, masks, mode, beta=None, slack=1., band=None):
    """Mask-aware v3 batch; `mode` is mixed, fit, partial, full, none or natural."""
    h, v, y = releases.examples(clean, partial, keys)
    n = len(keys)
    if mode == "mixed":
        none = np.zeros_like(v, dtype=bool)
        hide = np.stack([none, masks[np.arange(n) % len(masks)], ~none], axis=1)
    else:
        hide = releases.hide_pattern(masks, n, mode)
    idx = np.arange(n).repeat(hide.shape[1])
    shown = releases.mask_release(v[idx], hide.reshape(-1, 3, 3))
    expanded = [keys[i] for i in idx]
    d = inputs(h[idx], shown, [k[1] for k in expanded], slack, band)
    if beta is not None:
        d["base"] = anchor(d, beta=beta)
    d.update(keys=expanded, y=y[idx], truth=t.tensor(v[idx]))
    return d


def blind(d):
    """The batch without labels, truth, keys or fitted coefficients."""
    return {k: v for k, v in d.items() if k not in ("truth", "y", "keys", "beta")}


def train(d, val, encoder, arm, seed, epochs=V3["epochs"], log=None):
    """Re-estimate v3 (never reuse pilot weights); earliest best validation U MAE.

    `log`, when a list, receives one row per epoch: the point and worst-endpoint
    parts of the v3 loss, their total and the validation score; recording them
    does not change the fit. Keep the original Adam optimizer for the pilot
    and historical replay; the matched full comparator uses train_matched.
    """
    return _train(d, val, encoder, arm, seed, epochs, log,
                  lambda params: t.optim.Adam(params, lr=V3["learning_rate"]))


def train_matched(d, val, encoder, arm, seed, epochs, log=None):
    """Same v3 estimator and selection rule, with the v04 AdamW budget."""
    from .joint import matched_optimizer

    return _train(d, val, encoder, arm, seed, epochs, log, matched_optimizer)


def _train(d, val, encoder, arm, seed, epochs, log, make_optimizer):
    t.manual_seed(seed)
    net = Model(encoder, arm)
    optimizer = make_optimizer(net.parameters())
    best, selected, state = float("inf"), 0, None
    for epoch in range(1, epochs + 1):
        net.train()
        optimizer.zero_grad()
        out = net(blind(d))
        value = loss(out, d["y"], arm)
        if log is not None:
            with t.no_grad():
                alpha = 0 if arm == "plain" else V3["worst_weight"]
                worst = t.maximum(*(((decode(out["raw"], out[k], "exact") - d["y"]).square().mean(1))
                                    for k in ("lo", "hi")))
                parts = dict(loss_point=((1 - alpha) * (out["pred"] - d["y"]).square().mean(1)).mean().item(),
                             loss_endpoint=(alpha * worst).mean().item())
        value.backward()
        optimizer.step()
        net.eval()
        with t.no_grad():
            predicted = net(blind(val))["pred"]
            score = (predicted[:, 2] - val["y"][:, 2]).abs().mean().item()
        if not np.isfinite(score):
            raise ValueError("Nonfinite validation score")
        if score < best:
            best, selected, state = score, epoch, deepcopy(net.state_dict())
        if log is not None:
            log.append(dict(epoch=epoch, **parts, loss=value.item(), val_loss=score, selected=False))
    if log is not None:
        log[len(log) - epochs + selected - 1]["selected"] = True
    net.load_state_dict(state)
    return net, selected


@t.no_grad()
def shifts(net, d):
    """Issued structural correction of each row (zero when none), with its range."""
    net.eval()
    o = net(blind(d))
    out = dict(effect=o["effect"].numpy(), lo=o["lo"].numpy(), hi=o["hi"].numpy(),
               active=o["active"].numpy(), forecast=o["pred"].numpy())
    if "truth" in d:
        # The frozen-weights shift: the masked encoder's gains applied to the realised table.
        exact = (o["w"] * (d["truth"] - d["previous"])).sum((1, 2))
        out["frozen_shift"] = np.where(o["active"].numpy(), exact.numpy(), np.nan)
    return out


# ---------------------------------------------------------------- origin-only baselines
def history_segments(series, origin):
    """Contiguous [n, 3] segments of (P, E, U) up to `origin`; breaks and gaps split them.

    `series` maps a period index to `(triplet, break_flag)`. Nothing after
    `origin` is read. Returns (segments, start periods).
    """
    segments, starts = [], []
    for period in sorted(series):
        if period > origin:
            break
        row, flag = series[period]
        if not segments or flag or period - 1 not in series:
            starts.append(period)
            segments.append([])
        segments[-1].append(row)
    return [np.asarray(segment, dtype=float) for segment in segments], starts


def seasonal_persistence(series, target, period):
    """The triplet one season before the target (lag 4 quarterly, 12 monthly)."""
    origin = target - 1
    if target - period > origin or target - period not in series:
        raise KeyError("the seasonal lag is not available at the origin")
    return np.asarray(series[target - period][0], dtype=float)


def lagged_ols(series, target, period, min_length=None):
    """Each rate on an intercept and the other two rates at lag `period`, fitted through the origin."""
    segments, _ = history_segments(series, target - 1)
    segments = [s for s in segments if len(s) > period]
    if not segments or len(segments[-1]) < (min_length or 2 * period):
        raise ValueError(f"need {min_length or 2 * period} uninterrupted periods before the origin")
    lags = np.concatenate([s[:-period] for s in segments])
    nxt = np.concatenate([s[period:] for s in segments])
    exog = series[target - period][0]
    out = []
    for k in range(3):
        keep = [j for j in range(3) if j != k]
        design = np.column_stack([np.ones(len(lags)), lags[:, keep]])
        beta = np.linalg.lstsq(design, nxt[:, k], rcond=None)[0]
        out.append(beta[0] + np.asarray(exog)[keep] @ beta[1:])
    return np.clip(out, 0., 100.)


_GRID = np.linspace(-0.9, 0.9, 9)
_SHORT, _SEASONAL = (axis.ravel() for axis in np.meshgrid(_GRID, _GRID))
#: Conditional innovation filter over the stationary-pole grid (CONTROLS.md).
INNOVATION_WEIGHTS = np.column_stack((np.ones_like(_SHORT), -_SHORT, -_SEASONAL, _SHORT * _SEASONAL))


def sarima_regression(series, target, period, min_length=None, trace=None):
    """Regression with SARIMA(1,0,0)x(1,0,0)[period] errors, conditional on a pole grid.

    Three separate regressions on the other two rates at lag `period`, estimated
    from the origin prefix with presample errors reset to zero at each break;
    generalises the national monthly regression to any period. Returns the
    clipped (P, E, U) forecast of the target. A list given as `trace` receives
    the fitted equation of each rate.
    """
    origin = target - 1
    segments, _ = history_segments(series, origin)
    need = min_length or 2 * period
    if len(segments[-1]) < need:
        raise ValueError(f"need {need} uninterrupted periods since the last break")
    segments = [s for s in segments if len(s) > period]
    lags = np.concatenate([s[:-period] for s in segments])
    goal = np.concatenate([s[period:] for s in segments])
    weights = INNOVATION_WEIGHTS
    predictions = []
    for k in range(3):
        keep = [j for j in range(3) if j != k]
        centre, spread = lags[:, keep].mean(0), lags[:, keep].std(0).clip(.5)
        level = goal[:, k].mean()
        obs = np.column_stack((goal[:, k] - level, np.ones(len(lags)), (lags[:, keep] - centre) / spread))
        filtered = [obs]
        for lag in (1, period, period + 1):
            shifted = np.zeros_like(obs)
            start = 0
            for s in segments:
                stop = start + len(s) - period
                if stop - start > lag:
                    shifted[start + lag:stop] = obs[start:stop - lag]
                start = stop
            filtered.append(shifted)
        f = (weights @ np.stack(filtered).reshape(4, -1)).reshape(len(weights), -1, 4)
        y, x = f[:, :, :1], f[:, :, 1:]
        xt = x.swapaxes(1, 2)
        beta = np.linalg.solve(xt @ x + np.diag([0., .1, .1]), xt @ y)
        score = ((y - x @ beta) ** 2).sum((1, 2)) + .1 * (beta[:, 1:, 0] ** 2).sum(1)
        score += .25 * max(float(goal[:, k].var()), 1) * (weights[:, 1:3] ** 2).sum(1)
        best = int(score.argmin())
        coef = beta[best, :, 0]
        last = obs[-(len(segments[-1]) - period):]
        resid = np.r_[0., last[:, 0] - last[:, 1:] @ coef]
        exog = (segments[-1][-period, keep] - centre) / spread
        if trace is not None:
            trace.append(dict(level=level, coef=coef, centre=centre, spread=spread, weights=weights[best], keep=keep,
                              start=origin - len(segments[-1]) + 1))
        predictions.append(level + coef[0] + exog @ coef[1:] - weights[best, 1:] @ resid[[-1, -period, -period - 1]])
    return np.clip(predictions, 0., 100.)


def statsmodels_reference(series, target, period, rate=2):
    """Reference model family: the same regression through `statsmodels` SARIMAX.

    Order (1,0,0)x(1,0,0)[period] with the other two rates at lag `period` as
    exogenous terms, estimated on the origin prefix. A cross-check of the
    conditional grid, not the controlled comparator.
    """
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    segments, _ = history_segments(series, target - 1)
    segment = segments[-1]
    keep = [j for j in range(3) if j != rate]
    endog = segment[period:, rate]
    exog = segment[:-period, keep]
    model = SARIMAX(endog, exog=exog, order=(1, 0, 0), seasonal_order=(1, 0, 0, period), trend="c")
    fit = model.fit(disp=False, maxiter=200)
    forecast = fit.forecast(steps=1, exog=np.asarray(series[target - period][0])[keep][None])
    return float(np.clip(forecast[0], 0., 100.))
