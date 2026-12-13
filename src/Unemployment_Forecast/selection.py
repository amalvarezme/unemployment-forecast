"""E3 pre-test selection and paired E2/E3 sign and magnitude accounting."""

import numpy as np

from .simulation import HORIZONS

__provenance__ = {
    "revision": "experiments-retrospective-unemployment-forecasting-and-selective-shapley-v03.md",
    "sections": ["E2", "E3"],
    "experiments": ["E2", "E3"],
    "invariants": ["calibration_screen_and_null_exclusion", "masked_matching_and_silence"],
}

EPS = .01
PORTS = ("port1", "port2", "port3", "null")
PORT_INDEX = tuple((name, i) for i, name in enumerate(PORTS))
GROUPS = tuple(f"{p}_h{h}" for p in PORTS[:3] for h in HORIZONS)
GRID = tuple((k, q, t) for k in range(3, 7) for q in range(k//2+1, k+1)
             for t in (.01, .025, .05, .10, .20, .40))
POLICIES = ("unanimous", "pooled", "separate")


def signs(bounds):
    return (bounds[..., 0] > EPS).astype(int) - (bounds[..., 1] < -EPS).astype(int)


def vote(values, rule):
    """Values have source-validation-ranked members on axis zero."""
    if rule is None:
        return np.zeros(values.shape[1:], dtype=int)
    k, q, threshold = rule
    positive = (values[:k] > threshold).sum(0) >= q
    negative = (values[:k] < -threshold).sum(0) >= q
    return positive.astype(int) - negative.astype(int)


def guard(unsupported, issued):
    n = len(issued)
    if n < 2 or issued.min() < 10:
        return None
    rate = unsupported.sum()/issued.sum()
    se = np.sqrt(n/(n-1)*np.sum((unsupported-rate*issued)**2))/issued.sum()
    return float(rate+1.645*se)


def _select(values, truth, eligible):
    accepted = []
    for rule in GRID:
        decisions = vote(values, rule)
        reported = eligible & (decisions != 0)
        n = reported.sum(1)
        u = (reported & (decisions*truth <= EPS)).sum(1)
        bound = guard(u, n)
        if bound is not None and bound <= .10:
            accepted.append((int(n.sum()), -bound, rule, int(u.sum())))
    if not accepted:
        return dict(rule=None, qualified=0)
    reports, negative, rule, errors = max(accepted)
    return dict(rule=list(rule), qualified=len(accepted), issued=reports, unsupported=errors,
                calibration_risk=errors/reports, screen=-negative)


def calibrate(systems):
    """Freeze one rule per pool across horizons. Null selection is diagnostic only."""
    choices = {}
    for name, ports in [("pooled", slice(0, 3)), *PORT_INDEX]:
        x = np.stack([s["values"][:, :, ports, :].reshape(6, -1) for s in systems], axis=1)
        y = np.stack([s["truth"][:, ports, :].ravel() for s in systems])
        eligible = np.stack([s["fine"][:, ports, :].ravel() == 0 for s in systems])
        choices[name] = _select(x, y, eligible)
    return choices


def match(values, eligible, budget):
    """Budget within a system and physical input; C order breaks ties by origin, lead."""
    idx = np.flatnonzero(eligible)
    selected = idx[np.argsort(-abs(values.ravel()[idx]), kind="stable")[:budget]]
    kept = np.zeros_like(eligible)
    kept.flat[selected] = True
    return np.sign(values).astype(int)*kept, kept


def combine(rows):
    total = {k: sum(r[k] for r in rows) for k in
             ("eligible", "issued", "correct", "opposite", "near_zero", "zero_prediction")}
    n, m, c = total["eligible"], total["issued"], total["correct"]
    return dict(total, coverage=m/n if n else None, recovery=c/n if n else None,
                risk=(m-c)/m if m else None, silent=not m)


def tally(eligible, decisions, truth, issued=None):
    if issued is None:
        issued = decisions != 0
    if (issued & ~eligible).any():
        raise ValueError("coarse claim on a fine release")
    signed = decisions*truth
    material = abs(truth) > EPS
    return combine([dict(eligible=int(eligible.sum()), issued=int(issued.sum()),
                         correct=int((issued & (signed > EPS)).sum()),
                         opposite=int((issued & (signed < -EPS)).sum()),
                         near_zero=int((issued & ~material).sum()),
                         zero_prediction=int((issued & material & (decisions == 0)).sum()))])


def report(system, choices, policy):
    """Determine both selections before consulting the test reference."""
    values, fine = np.asarray(system["values"]), np.asarray(system["fine"])
    eligible = fine == 0
    decisions, magnitude = np.zeros_like(fine), np.zeros_like(fine)
    matched = np.zeros_like(eligible)
    for port, i in PORT_INDEX:
        rule = (6, 6, EPS) if policy == "unanimous" else choices[port if policy == "separate" else "pooled"]["rule"]
        x, mask = values[:, :, i], eligible[:, i]
        decisions[:, i] = vote(x, rule)*mask
        magnitude[:, i], matched[:, i] = match(x.mean(0), mask, np.count_nonzero(decisions[:, i]))
    truth = np.asarray(system["truth"])
    rows = {}
    for port, i in PORT_INDEX:
        for j, h in enumerate(HORIZONS):
            key = (slice(None), i, j)
            rows[f"{port}_h{h}"] = dict(rule=tally(eligible[key], decisions[key], truth[key]),
                                         magnitude=tally(eligible[key], magnitude[key], truth[key], matched[key]))
    return rows, decisions, magnitude


def aggregate(reports):
    """Aggregate counts within block; never treat systems or horizons as blocks."""
    output = {}
    for group in (*reports[0], "all", *PORTS):
        if group == "all":
            keys = GROUPS
        elif group in PORTS:
            keys = [f"{group}_h{h}" for h in HORIZONS]
        else:
            keys = [group]
        output[group] = {policy: combine([r[key][policy] for r in reports for key in keys])
                         for policy in ("rule", "magnitude")}
    return output
