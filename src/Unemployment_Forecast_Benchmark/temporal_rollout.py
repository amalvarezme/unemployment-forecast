"""E1 solver on independent trajectories; discrete readout accounting on accepted steps."""

__provenance__ = {
    "revision": "experiments-retrospective-unemployment-forecasting-and-selective-shapley-v03.md",
    "sections": ["E1", "E4"], "experiments": ["E1", "E4"],
    "invariants": ["independent_batched_solver"],
}

import numpy as np
import torch

from Unemployment_Forecast import attribution, dynamics


def _solve(core, x, w, dt):
    """Vectorize ImplicitCore.substep without letting one path change another's grid."""
    update = core.fixed_point(x, w, dt)
    xp = update(x)
    live = torch.ones(len(x), dtype=torch.bool)
    previous = x.new_zeros(len(x))
    ratio = previous
    for iteration in range(1, core.max_iter+1):
        candidate = update(xp)
        error = (candidate-xp).abs().amax(-1)
        if iteration > 1:
            ratio = torch.where(live, error / torch.where(live, previous, 1.), ratio)
        xp = torch.where(live[:, None], candidate, xp)
        live = live & (error >= core.tol)
        if not live.any():
            break
        previous = error
    for _ in range(core.n_grad):
        xp = core.phi(x, xp, w, dt)[0]
    xn, aux = core.phi(x, xp, w, dt, collect=True)
    residual = (xp-xn).norm(dim=-1)
    if not torch.isfinite(torch.stack((ratio, residual, error))).all():
        raise ArithmeticError("nonfinite trajectory solve")
    keep = ~live & (ratio <= .5) & (residual <= core.tol)
    return xp, aux, keep, iteration, ratio, residual


def _project(net, x, y, w, aux, dt, accepted, defects):
    """Eq. 7. Masked decoder calls retain the entire coalition-major batch."""
    q = attribution._gradient(net, x, y)
    delta = net.decode(y)-net.decode(x)
    chain = delta-(q*(y-x)).sum(1)
    attribution.check(defects, "decoder", chain[accepted].numpy())
    if 'gbar' not in aux:
        return None
    core = net.core
    b = aux['gbar']
    balance = core.H(y)-core.H(x) - dt*(aux['power'].sum(-1)-aux['diss'])
    attribution.check(defects, 'balance', balance[accepted].numpy())
    j, r, g = core.mats((x+y)/2)
    fields = torch.stack([(m @ v[..., None]).squeeze(-1) for m, v in ((j, b), (-r, b), (g, w))], 1)
    projected = (q*(y-x-dt*fields.sum(1))).sum(-1)
    attribution.check(defects, 'projected', projected[accepted].numpy())
    components = dt*(q[:, None]*fields).sum(-1)

    # The fixed-energy gates act on the actual discrete gradient b (z in the
    # quadratic simulator). A skew shift omega Q adds omega Qb to interaction.
    # In the orthonormal frame (b,Qb) add [[0,omega],[omega,omega²/eps]]
    # to R. Its action on b cancels the shift; eps I plus this increment
    # has determinant eps² and positive first minor. G does not change.
    rotation = torch.stack((-b[:, 1], b[:, 0]), 1)
    slopes = torch.from_numpy(np.concatenate(attribution._gates(b.numpy()), -1))
    slopes *= dt*(q*rotation).sum(-1, keepdim=True)
    return torch.cat((components, (projected+chain)[:, None], slopes), 1)


def _month(net, x, w, defects):
    stats = net.stats
    pending = torch.ones(len(x), dtype=torch.bool)
    result = torch.zeros_like(x)
    channels = x.new_zeros((len(x), 8))
    for n in dynamics.LADDER:
        records, keep, y = [], pending.clone(), x
        for _ in range(n):
            xp, aux, valid, count, ratio, residual = _solve(net.core, y, w, 1/n)
            keep &= valid
            if not keep.any():
                break
            records.append((y, xp, aux, ratio, residual))
            stats['iterations'] = max(stats['iterations'], count)
            y = xp
        if keep.any():
            for start, end, aux, ratio, residual in records:
                terms = _project(net, start, end, w, aux, 1/n, keep, defects)
                if terms is not None:
                    channels[keep] += terms[keep]
                    stats['fallback'] += int(aux['fallback'][keep].sum())
                    stats['evaluations'] += int(keep.sum())
                    stats['balance'] = defects['balance']
                stats['residual'] = max(stats['residual'], float(residual[keep].max()))
                stats['max_ratio'] = max(stats['max_ratio'] or 0., float(ratio[keep].max()))
            stats['substeps'][str(n)] += int(keep.sum())
            result[keep] = y[keep]
            pending &= ~keep
        if not pending.any():
            return result, channels
        if n != dynamics.LADDER[-1]:
            stats['retries'] += int(pending.sum())
    raise ArithmeticError(f'unresolved trajectory rows: {torch.where(pending)[0].tolist()}')


@torch.no_grad()
def rollout(net, history, paths, leads, defects):
    """Each row: decoded forecast, then J, -R, G, residual and S/D/L slopes for pH."""
    x = net.initial(history)
    start = net.decode(x)
    channels = x.new_zeros((len(x), 8))
    output = []
    if net.cached:
        net.core.weights = tuple(layer.weight_sn() for layer in net.core.f_layers)
    try:
        for step in range(1, max(leads)+1):
            x, terms = _month(net, x, paths[:, step-1], defects)
            channels += terms
            if step not in leads:
                continue
            y = net.decode(x)
            snapshot = y[:, None]
            if isinstance(net.core, dynamics.PHCore):
                attribution.check(defects, "channels", (y-start-channels[:, :4].sum(1)).numpy())
                snapshot = torch.cat((snapshot, channels), 1)
            output.append(snapshot)
        values = torch.stack(output, 1)
        if not torch.isfinite(values).all():
            raise ArithmeticError("nonfinite trajectory output")
        return values
    finally:
        if net.cached:
            net.core.weights = None
