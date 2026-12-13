"""Exact output and signed-channel Shapley accounting conditional on history."""

__provenance__ = {
    "revision": "research-concept-hamiltonian-informed-neural-forecasting-of-unemployment-r08.md",
    "sections": ["Model"],
    "equations": ["6", "7", "8", "9"],
    "invariants": ["two_driver_efficiency", "oracle_and_permutations"],
}

import math
from time import perf_counter
from itertools import permutations, product
import numpy as np
from .simulation import AXIS, DT, HORIZONS, Student, rotate

import torch


def shapley(empty, cpi, fx, full):
    """Average the two possible entry orders, horizon by horizon."""
    return ((cpi-empty + (full-fx))/2, (fx-empty + (full-cpi))/2)


def explain(net, history, drivers, indices, full, center, scale, median):
    """Replace only future paths, preserving history, decoder and factual rollout."""
    result = {}
    for name, reference in [("mean", torch.zeros_like(median)), ("median", median)]:
        values = []
        for subset in ((), (0,), (1,)):
            paths = reference.expand_as(drivers).clone()
            for i in subset:
                paths[..., i] = drivers[..., i]
            y = net.forecast(history, paths, paths.shape[1])[0, indices]
            values.append(center + scale*y)
        cpi, fx = shapley(*values, full)
        if not torch.allclose(cpi+fx, full-values[0], atol=1e-10, rtol=1e-10):
            raise ArithmeticError("output Shapley closure failed")
        result[name] = dict(baseline=values[0].tolist(), cpi=cpi.tolist(), fx=fx.tolist())
    return result


def agreement(pairs):
    """Count exact sign agreement and strict reversals; zero vs nonzero is neither."""
    n = same = flips = 0
    for a, b in pairs:
        if not math.isfinite(a) or not math.isfinite(b):
            raise ValueError("invalid attribution")
        n += 1
        same += int((a == b == 0) or (a > 0 and b > 0) or (a < 0 and b < 0))
        flips += int((a < 0 < b) or (a > 0 > b))
    return dict(n=n, agreement=same, flips=flips, agreement_rate=same/n if n else None,
                flip_rate=flips/n if n else None)


def check(defects, key, actual, expected=0.):
    error = float(np.max(np.abs(actual-expected)))
    if not error < 1e-8:
        raise ArithmeticError(f"{key} defect {error}")
    defects[key] = max(defects.get(key, 0.), error)


def _gates(z):
    s = np.sum(z*z, axis=-1, keepdims=True)
    u = np.tanh(2*z[..., :1])
    return (s/(.2+s), s/(.35+s)*np.concatenate((1+u, 1-u), axis=-1)/2, .6*s/(.15+s)**2)


def _physical(phi, order):
    """Undo the per-origin relabeling before any metrics, masks or ranking."""
    return phi[np.arange(len(order))[:, None], np.argsort(order, axis=1)]


def _subsets(values):
    result = []
    for i in range(4):
        others = [j for j in range(16) if not j & (1 << i)]
        result.append(sum((values[j | (1 << i)]-values[j])/(4*math.comb(3, j.bit_count()))
                          for j in others))
    return np.stack(result, axis=1)


def _orders(values):
    result = np.zeros((len(values[0]), 4, *values.shape[2:]))
    for order in permutations(range(4)):
        mask = 0
        for i in order:
            nxt = mask | 1 << i
            result[:, i] += values[nxt]-values[mask]
            mask = nxt
    return result/24


def _gradient(net, x, xp, change=None):
    mid, dx = (x+xp)/2, xp-x
    with torch.enable_grad():
        q, = torch.autograd.grad(net.decode(mid.requires_grad_()).sum(), mid)
    norm = dx.square().sum(-1)
    if change is None:
        change = net.decode(xp)-net.decode(x)
    diff = change-(q*dx).sum(-1)
    return q + dx*torch.where(norm > 1e-24, diff/norm.clamp_min(1e-24), 0.)[:, None]


def _snapshots(horizons):
    leads = tuple(horizons)
    if not leads or leads != tuple(sorted(set(leads))) or any(h not in range(1, 13) for h in leads):
        raise ValueError("expected strictly increasing monthly leads in 1..12")
    return {2*h for h in leads}


@torch.no_grad()
def game(net, inputs, w, order, defects, *, illustrate=False, horizons=HORIZONS, timing=None):
    """All 16 paths, including the null. Integrate components before taking extrema."""
    snapshots = _snapshots(horizons)
    bits = (np.arange(16)[:, None] >> np.arange(4)) & 1
    masks = bits[:, np.argsort(order, axis=1)]
    paths = (w[None]*torch.from_numpy(masks)).reshape(-1, 4)
    x0 = net.initial(inputs) if isinstance(net, Student) else inputs
    x = x0.repeat(16, 1)
    previous = net.decode(x)
    acc = x.new_zeros((len(x), 7))
    shots, states, powers, deletions = [], [], [], []
    power, deletion = torch.zeros_like(w), torch.zeros_like(w)
    singleton = (w[:, None, :]*torch.eye(4, dtype=w.dtype)).reshape(-1, 4)
    omitted = torch.from_numpy(15 ^ (1 << np.argsort(order, axis=1)))
    traces = {"empty": [], "full": []}
    for step in range(1, max(snapshots)+1):
        if timing is not None:
            start = perf_counter()
        xp, aux = net.advance_checked(x, paths)
        if timing is not None:
            timing["solver"] = timing.get("solver", 0.) + (perf_counter()-start)
        z, dx = (x+xp)/2, xp-x
        j, r, g = net.fields(z, paths)
        output = net.decode(xp)
        change = output-previous
        previous = output
        q = _gradient(net, x, xp, change)
        energy = (xp.square()-x.square()).sum(1)/2-DT*(z*(g-r)).sum(1)
        chain = change-(q*dx).sum(1)
        projected = (q*(dx-DT*(j-r+g))).sum(1)
        check(defects, "state", aux["res_norm"].numpy())
        check(defects, "energy", energy.numpy())
        check(defects, "decoder", chain.numpy())
        check(defects, "projected_residual", projected.numpy())
        slopes = torch.from_numpy(np.concatenate(_gates(z.numpy()), -1))
        terms = DT*torch.stack([(q*f).sum(1) for f in (j, -r, g)], 1)
        if illustrate:
            # The same first origin in each endpoint coalition, not a batch maximum.
            for label, idx in (("empty", 0), ("full", -len(w))):
                traces[label].append(dict(time=step*DT, output=output[idx].item(),
                    interaction=terms[idx, 0].item(), resistance=terms[idx, 1].item(),
                    forcing=terms[idx, 2].item(), projected=projected[idx].item(),
                    chain=chain[idx].item(), state_residual=aux["res_norm"][idx].item(),
                    energy_residual=energy[idx].item()))
        acc[:, :3] += terms
        acc[:, 3:] += DT*slopes*(q*rotate(z)).sum(1, keepdim=True)
        # Eq. 6 uses latent energy, not the output gradient. Deletion uses
        # already-computed coalitions missing each physical port.
        factual = z[-len(w):].repeat_interleave(4, dim=0)
        forcing = net.fields(factual, singleton)[2]
        power += DT*(factual*forcing).sum(1).abs().reshape(-1, 4)
        x = xp
        if step % 2 == 0:
            outputs = output.reshape(16, len(w))
            deleted = outputs[omitted, torch.arange(len(w))[:, None]]
            deletion += (outputs[-1, :, None]-deleted).abs()
        if step in snapshots:
            powers.append(power.clone())
            deletions.append(deletion/(step//2))
            snap = torch.cat((output[:, None], acc), 1).reshape(16, len(w), 8)
            check(defects, "output", (snap[..., 0]-net.decode(x0)).numpy(), snap[..., 1:4].sum(-1).numpy())
            shots.append(snap.numpy())
            states.append(x.reshape(16, len(w), 2).numpy())
    values = np.stack(shots, 2)
    phi = _physical(_subsets(values), order)
    check(defects, "efficiency", phi.sum(1), values[-1]-values[0])
    check(defects, "shapley", phi[..., 0], phi[..., 1:4].sum(-1))
    radius = .8*np.maximum.reduce([abs(phi[..., 4]), abs(phi[..., 5:7]).sum(-1), abs(phi[..., 7])])
    # All alternatives perturb J and -R oppositely; G itself is never transformed.
    internal = phi[..., 1]+phi[..., 2]
    for shift in (-radius, radius):
        check(defects, "internal", (phi[..., 1]+shift)+(phi[..., 2]-shift), internal)
        check(defects, "port", phi[..., 0]-internal, phi[..., 3])
    return dict(phi=phi[..., :4], bounds=np.stack((phi[..., 1]-radius, phi[..., 1]+radius), -1),
                prediction=values[-1, ..., 0], paths=traces, states=np.stack(states, 2),
                power=torch.stack(powers, 2).numpy(), deletion=torch.stack(deletions, 2).numpy())


def _shear_range(coef):
    """Extrema of (a+b*t+c*t²)/(1-t²) on [-.4,.4]; stationary roots are reciprocal."""
    a, b, c = np.moveaxis(coef, -1, 0)
    s = a+c
    discr = s*s-b*b
    denom = s + np.copysign(np.sqrt(np.maximum(discr, 0)), s)
    root = np.divide(-b, denom, out=np.zeros_like(b), where=denom != 0)
    inside = np.where((discr >= 0) & (np.abs(root) <= .4), root, 0.)
    def value(t):
        return (a+t*(b+c*t))/(1-t*t)
    vals = np.stack([value(-.4), value(.4), value(inside)])
    lo, hi = vals.min(0), vals.max(0)
    for t in np.linspace(-.4, .4, 41):
        if np.any((value(t) < lo-1e-8) | (value(t) > hi+1e-8)):
            raise ArithmeticError("unverified shear enclosure")
    return np.stack((lo, hi), -1)


def _shear(plant, z, q, defects):
    """Simulated reference only. Reproject J(t)M(t)z through the actual nonlinear readout."""
    r = plant.offset + plant.amplitude*np.tanh(z @ plant.axes.T)
    d = (r[..., 1]-r[..., 0])/2
    omega = plant.omega
    p = q[..., 1]*z[..., 0]-q[..., 0]*z[..., 1]
    v = q[..., 1]*z[..., 1]-q[..., 0]*z[..., 0]
    coef = np.stack((omega*p, omega*v+d*p, d*v), -1)
    field = np.zeros((*z[-1].shape, 2))
    field[:, 0, 0], field[:, 1, 1] = -r[-1, :, 0], -r[-1, :, 1]
    field[:, 0, 1], field[:, 1, 0] = -omega, omega
    for t in (-.4, 0., .4):
        metric = np.array([[1., t], [t, 1.]])
        f = field @ np.linalg.inv(metric)
        j, resistance = (f-f.mT)/2, -(f+f.mT)/2
        if np.linalg.eigvalsh(resistance).min() <= 0:
            raise ArithmeticError("nonpositive shear resistance")
        check(defects, "shear_field", (j-resistance) @ metric, field)
        direct = ((j @ metric) @ z[-1, :, :, None])[..., 0]
        check(defects, "shear_projection", (q[-1]*direct).sum(-1),
              coef[-1] @ np.array([1., t, t*t])/(1-t*t))
    return coef


def reference(plant, origin, w, order, defects, *, horizons=HORIZONS):
    """Independent NumPy midpoint oracle, explicit S/D/L corners and 24 permutations."""
    snapshots = _snapshots(horizons)
    cols = (w.numpy()[..., None]*plant.ports)[np.arange(len(w))[:, None], order]
    bits = (np.arange(16)[:, None] >> np.arange(4)) & 1
    force = np.einsum("mk,nkj->mnj", bits, cols)
    x = np.broadcast_to(origin.numpy(), force.shape)
    acc, snaps, states = 0., [], []
    for step in range(1, max(snapshots)+1):
        xp, z, j, drag, g = plant.advance(x, force)
        dx = xp-x
        q = np.broadcast_to(np.array([1., 0.]), z.shape).copy()
        if not plant.linear:
            q += .18*(1-np.tanh(z @ AXIS)**2)[..., None]*AXIS
        denom = (dx*dx).sum(-1)
        num = plant.readout(xp)-plant.readout(x)-(q*dx).sum(-1)
        q += dx*np.divide(num, denom, out=np.zeros_like(num), where=denom > 1e-24)[..., None]
        parts = [(q*f).sum(-1, keepdims=True) for f in (j, drag, g)]
        p = np.stack((-z[..., 1], z[..., 0]), -1)
        s = (z*z).sum(-1, keepdims=True)
        rotation = (q*p).sum(-1, keepdims=True)
        for gate in _gates(z):
            corners = np.array(list(product((-.8, .8), repeat=gate.shape[-1])))
            weight = gate @ corners.T
            parts.append(parts[0] + rotation*weight)
            # Explicit action of the symmetric resistance increment on z.
            # The p p' term vanishes; evaluate it too as a cancellation check.
            ratios = gate/np.where(s == 0, 1., s)
            dot = (p*z).sum(-1, keepdims=True)
            drag_shift = (ratios @ corners.T)[..., None]*(s*p+dot*z)[..., None, :]
            drag_shift += 3*(ratios @ abs(corners).T)[..., None]*(dot*p)[..., None, :]
            check(defects, "gate_field", weight[..., None]*p[..., None, :], drag_shift)
        parts.append(_shear(plant, z, q, defects))
        acc = acc + DT*np.concatenate(parts, -1)
        x = xp
        if step in snapshots:
            snaps.append(np.concatenate((plant.readout(x)[..., None], acc), -1))
            states.append(x)
    values = np.stack(snaps, 2)
    phi = _physical(_orders(values), order)
    check(defects, "oracle_efficiency", phi.sum(1), values[-1]-values[0])
    check(defects, "known_null", phi[:, 3])
    corners = phi[..., 4:-3]
    return dict(phi=phi[..., :4], states=np.stack(states, 2),
                bounds=np.stack((corners.min(-1), corners.max(-1)), -1), shear=_shear_range(phi[..., -3:]))
