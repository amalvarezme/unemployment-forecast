"""Forecast diagnostics and paired synthetic block inference."""

__provenance__ = {
    "revision": "research-concept-hamiltonian-informed-neural-forecasting-of-unemployment-r08.md",
    "sections": ["Model"],
    "equations": ["4", "5", "10"],
    "invariants": ['mixture_score_and_undefined_scale', 'delayed_resolution_and_support', "block_tests_keep_ties_and_family_slots"],
}

from collections import deque
import math

import numpy as np

from .data import ordinal


def references(data):
    """Persistence, same-season and conditional ARX(2) with frozen future inputs."""
    y, cpi, fx = data["raw"].T
    leads = data["leads"]
    lag = 12 if data["track"] == "COL-M" else 4
    design = np.column_stack([np.ones(len(y)-2), y[1:-1], y[:-2], cpi[2:], fx[2:]])
    coef, *_ = np.linalg.lstsq(design, y[2:], rcond=None)
    path = list(y[-2:])
    for _ in range(max(leads)):
        path.append(float(coef @ [1., path[-1], path[-2], cpi[-1], fx[-1]]))
    return dict(persistence=[float(y[-1])]*len(leads),
                seasonal=[float(y[(h-1) % lag-lag]) for h in leads],
                arx=[path[h+1] for h in leads])


def _absolute_normal(delta, sd):
    """Expected absolute normal deviation; used for both terms of mixture CRPS."""
    z = delta/sd
    return delta*math.erf(z/math.sqrt(2)) + sd*math.sqrt(2/math.pi)*math.exp(-z*z/2)


def score(target, means, sigmas, scale):
    """One matched origin and lead; equal weights, no Gaussian moment substitution."""
    n = len(means)
    if not n or len(sigmas) != n or not all(map(math.isfinite, [target, *means, *sigmas])) or min(sigmas) <= 0:
        raise ValueError("finite means and positive member spreads required")
    mean = math.fsum(means)/n
    spread = math.sqrt(math.fsum((m-mean)**2+s**2 for m, s in zip(means, sigmas))/n)
    absolute = abs(mean-target)
    first = math.fsum(_absolute_normal(m-target, s) for m, s in zip(means, sigmas))
    second = math.fsum(_absolute_normal(m-v, math.hypot(s, u))
                       for m, s in zip(means, sigmas) for v, u in zip(means, sigmas))
    return dict(forecast=mean, spread=spread, mae=absolute,
                mase=absolute/scale if scale is not None and 0 < scale < math.inf else None,
                crps=first/n-second/(2*n*n))


def intervals(origins, targets, forecasts, spreads, lead, coverage):
    """One chronological arm/lead/level stream; update only after resolution."""
    if lead <= 0 or coverage not in (.8, .95):
        raise ValueError("invalid lead or coverage")
    alpha = nominal = 1.-coverage
    pending, resolved = deque(), deque(maxlen=24)
    rows = []
    last = None
    for label, y, mu, sd in zip(origins, targets, forecasts, spreads, strict=True):
        now = ordinal(label)
        if last is not None and now <= last:
            raise ValueError("unordered origins")
        if not all(map(math.isfinite, [y, mu, sd])) or sd <= 0:
            raise ValueError("invalid forecast or spread")
        last = now
        while pending and pending[0][0] <= now:
            _, residual, missed = pending.popleft()
            resolved.append(residual)
            if missed is not None:
                alpha += .01*(nominal-missed)
        row = dict(origin=label, alpha=alpha, support=len(resolved), lower=None, upper=None,
                   covered=None, width=None, score=None, status="not_estimable")
        error = abs(y-mu)
        missed = None
        if len(resolved) >= 20:
            if alpha <= 0 or alpha >= 1:
                missed = alpha >= 1
                row.update(status="empty" if missed else "unbounded")
            else:
                radius = sd*float(np.quantile(resolved, 1.-alpha, method="inverted_cdf"))
                missed = bool(error > radius)
                row.update(status="finite", lower=mu-radius, upper=mu+radius, width=2*radius,
                           score=2*radius + (2/nominal)*max(0., error-radius))
            row["covered"] = not missed
        pending.append((now+lead, error/sd, missed))
        rows.append(row)
    return rows


def paired_inference(origins, losses):
    """Guard the pilot against unsupported tests and H1 decisions.

    Accept [common monthly origins, pH/A/B, native horizons]. Full MCS and
    hypothesis tests require the campaign and its dependence assessment.
    """
    n = len(origins)
    data = np.asarray(losses, dtype=float)
    result = dict(n=n, status="not_estimable", reason="incomplete matched support")
    if data.shape != (n, 3, 3) or not np.isfinite(data).all():
        return result
    if n < 48 or any("Q" in d for d in origins) or not np.all(np.diff(list(map(ordinal, origins))) == 1):
        return dict(result, reason="need 48 consecutive common monthly origins")
    by_origin = data.mean(axis=2)
    delta = by_origin[:, :1] - by_origin[:, 1:]
    return dict(n=n, status="descriptive_only", reason="pilot: no MCS or hypothesis decision",
                ph_minus_a=float(delta[:, 0].mean()), ph_minus_b=float(delta[:, 1].mean()))


def block_tests(origins, losses, *, dependence_ok=False):
    """v01 E1: monthly paired MBB and range-statistic MCS; never enabled by pilot data.

    Common resampled indices preserve arms and horizons. An external dependence
    assessment is necessary even when the date count passes the support gate.
    """
    guard = paired_inference(origins, losses)
    if guard["status"] != "descriptive_only" or not dependence_ok:
        return guard
    n = len(origins)
    values = np.asarray(losses, dtype=float).mean(axis=2)
    names = ("ph", "a", "b")
    means = values.mean(axis=0)

    def estimate(length):
        rng = np.random.default_rng(81001)
        starts = rng.integers(n-length+1, size=(10000, math.ceil(n/length)))
        idx = (starts[..., None]+np.arange(length)).reshape(10000, -1)[:, :n]
        boot = values[idx].mean(axis=1)
        contrasts = []
        for j in (1, 2):
            delta = means[0] - means[j]
            sample = boot[:, 0] - boot[:, j]
            low, high = np.percentile(sample, [2.5, 97.5])
            contrasts.append(dict(comparison=f"ph-{names[j]}", effect_size=float(delta),
                                  ci_low=float(low), ci_high=float(high),
                                  p_value=(1+int(np.sum(sample-delta <= delta)))/10001))
        first, last = sorted(contrasts, key=lambda row: row["p_value"])
        first["p_adjusted"] = min(1., 2*first["p_value"])
        last["p_adjusted"] = max(first["p_adjusted"], last["p_value"])

        active = list(range(3))
        stages = []
        while len(active) > 1:
            pairs = [(i, j) for i in active for j in active if i != j]
            diff = np.array([means[i]-means[j] for i,j in pairs])
            centered = np.stack([boot[:,i]-boot[:,j] for i,j in pairs], axis=1)-diff
            se = np.sqrt(np.mean(centered**2, axis=0))
            if np.any(se <= np.finfo(float).eps):
                return dict(status="not_estimable", reason="degenerate block variance")
            t = diff/se
            worst = int(np.argmax(t))
            p = (1+int(np.sum((centered/se).max(axis=1) >= t[worst])))/10001
            stages.append(dict(members=[names[i] for i in active], p_value=p))
            if p >= .10:
                break
            active.remove(pairs[worst][0])
        return dict(status="estimated", n=n, block_length=length, resamples=10000,
                    seed=81001, contrasts=contrasts, mcs=[names[i] for i in active], stages=stages)

    primary = estimate(12)
    primary["sensitivity"] = {str(k): estimate(k) for k in (6, 18)}
    return primary


def block_interval(values, *, median=False):
    """Paired whole-block resamples share a fixed index vector for every endpoint."""
    if len(values) != 20 or any(v is None for v in values):
        return dict(estimate=None, ci_low=None, ci_high=None)
    x = np.asarray(values, dtype=float)
    if not np.isfinite(x).all():
        raise ArithmeticError("nonfinite block endpoint")
    statistic = np.median if median else np.mean
    draws = np.random.default_rng(81002).integers(20, size=(10000, 20))
    low, high = np.percentile(statistic(x[draws], axis=1), [2.5, 97.5])
    return dict(estimate=float(statistic(x)), ci_low=float(low), ci_high=float(high))


def sign_family(effects):
    """One exact positive-direction test per slot; absent evidence never reduces Holm m."""
    if len(effects) != 10 or "H2" not in effects:
        raise ValueError("expected H2 and nine H3 contrasts")
    rows = []
    for name, values in effects.items():
        stats = block_interval(values, median=True)
        ties = [i for i, v in enumerate(values) if v == 0]
        n = sum(v is not None and v != 0 for v in values)
        wins = sum(v is not None and v > 0 for v in values)
        p = None
        if stats["estimate"] is not None and n:
            p = sum(math.comb(n, k) for k in range(wins, n+1))/2**n
        rows.append(dict(hypothesis="H2" if name == "H2" else "H3",
                         experiment="E2" if name == "H2" else "E3", comparison=name,
                         test="one-sided exact sign", alpha=.05, correction="Holm",
                         statistic=wins, n=n, ties=ties, win_fraction=wins/n if n else None,
                         p_value=p, p_adjusted=None, effect_size_name="median paired difference",
                         effect_size=stats["estimate"], ci_low=stats["ci_low"], ci_high=stats["ci_high"],
                         block_effects=values))
    adjusted = 0.
    ordered = sorted(rows, key=lambda row: row["p_value"] if row["p_value"] is not None else 1.)
    for i, row in enumerate(ordered):
        if row["p_value"] is not None:
            adjusted = max(adjusted, min(1., (10-i)*row["p_value"]))
            row["p_adjusted"] = adjusted
    return rows
