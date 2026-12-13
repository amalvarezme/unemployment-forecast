"""One fresh v03 nonlinear block. No test draw is generated before the freeze."""

from contextlib import contextmanager
from time import perf_counter

import numpy as np
import torch

from Unemployment_Forecast import attribution, selection, simulation as sim, uncertainty as uq
from . import synthetic
from .phase4_sim_scores import LEADS, calibrate, diagnose, propose, rows, score, summarize

__provenance__ = {
    "revision": "experiments-retrospective-unemployment-forecasting-and-selective-shapley-v03.md",
    "sections": ["E2", "E3", "E4"],
    "experiments": ["E2", "E3", "E4"],
    "invariants": ["five_leads_and_legacy_games", "isolated_simulation_seeds",
                   "recursive_ols_uses_coalition_history", "freeze_failure_never_opens_test"],
}


def _ids(plan):
    return [plan["training"], plan["validation"], *plan["members"],
            *(s for split in ("calibration", "test") for pair in plan[split] for s in pair)]


def seed_plan(block, development=False):
    """Reuse the role offsets, not any v01, rehearsal or pilot draws."""
    bases = (900000, 1900000)
    if block not in range(20):
        raise ValueError("expected block 0..19")
    # Reserve whole pilot ranges, including v4b.7, v3 and the dated v1/v2 seeds.
    pilot_ranges = (range(60000), range(1000000, 1200000), range(20261211, 20300000))
    seen = set()
    for b in range(20):
        for arm in sim.ARMS:
            for rehearsal in (True, False):
                seen.update(_ids(sim.seeds(arm, b, rehearsal)))
    seen.update((81001, 81002, 930001, 930002, 940001, 940002))
    for base in bases:
        for b in range(20):
            start = base + b*1000
            plan = dict(training=start, validation=start+1, members=list(range(start+10, start+16)),
                        calibration=[[start+100+i, start+200+i] for i in range(12)],
                        test=[[start+300+i, start+400+i] for i in range(12)])
            ids = _ids(plan)
            if (len(set(ids)) != len(ids) or not seen.isdisjoint(ids)
                    or any(s in pilot for s in ids for pilot in pilot_ranges)):
                raise ValueError("simulation seed collision")
            seen.update(ids)
            if b == block and base == bases[int(development)]:
                chosen = plan
    return chosen


def ols_fit(history, w, y):
    # The known input is constant throughout each simulated path. Repeated
    # columns would span exactly the same subspace. Fit six direct RHS at once.
    x = np.column_stack((np.ones(len(w)), history, w))
    beta, _, rank, _ = np.linalg.lstsq(x, y[:, :6], rcond=None)
    return beta, int(rank)


def ols_game(beta, history, w, defects):
    """Rebuild the entire shifted history independently in each physical coalition."""
    bits = (np.arange(16)[:, None] >> np.arange(4)) & 1
    paths = (bits[:, None]*w).reshape(-1, 4)
    intercept = np.ones(len(paths))
    first = np.column_stack((intercept, np.tile(history, (16, 1)), paths)) @ beta
    shifted = np.column_stack((first, np.tile(paths, (1, 6))))
    second = np.column_stack((intercept, shifted, paths)) @ beta
    values = np.column_stack((first, second))[:, np.array(LEADS)-1].reshape(16, len(w), -1)
    phi = attribution._subsets(values)
    attribution.check(defects, "ols_efficiency", phi.sum(1), values[-1]-values[0])
    attribution.check(defects, "ols_orders", phi, attribution._orders(values))
    return values[-1], phi


@contextmanager
def _timed(result, name):
    start = perf_counter()
    try:
        yield
    finally:
        timing = result["timing"]
        timing[name] = timing.get(name, 0.) + (perf_counter()-start)


def _dropout_fit(seed, train, steps):
    """Replay simulation.fit's initialization and minibatches; masks use no Torch RNG."""
    torch.manual_seed(seed)
    net = sim.Student("main")
    opt = torch.optim.Adam(net.parameters(), lr=.01)
    losses = []
    for step in range(steps):
        if step == 225:
            opt.param_groups[0]["lr"] = .003
        idx = torch.randint(len(train[0]), (64,))
        inputs, w, y = (a[idx] for a in train)
        opt.zero_grad()
        keys = [("simulation", "train", seed, step, i, case) for i, case in enumerate(idx.tolist())]
        with uq.locked(net, keys):
            loss = (sim.predict(net, inputs, w, 6)-y[:, :6]).square().mean()
            if not torch.isfinite(loss):
                raise ArithmeticError(f"nonfinite dropout loss at step {step+1}")
            losses.append(loss.item())
            loss.backward()
        opt.step()
    return net.eval().requires_grad_(False), dict(seed=seed, mse=losses)


def _fit(result, steps, train_size, uncertainty):
    plan = result["seeds"]
    with _timed(result, "source"):
        source = sim.Plant("main")
        train = sim.generate(source, plan["training"], train_size)[0]
        val = sim.generate(source, plan["validation"], 64)[0]
    with _timed(result, "ols"):
        beta, result["ols_rank"] = ols_fit(*(v.numpy() for v in train))
    result["ols_fit_seconds"] = result["timing"]["ols"]
    models = {"plain": [], "dropout": []}
    for seed in plan["members"]:
        with _timed(result, "train_plain"):
            net, record = sim.fit("main", seed, train, val, steps)
            models["plain"].append(net)
            result["fits"]["plain"].append(record)
        if uncertainty:
            with _timed(result, "train_dropout"):
                net, record = _dropout_fit(seed, train, steps)
                models["dropout"].append(net)
                result["fits"]["dropout"].append(record)
    return beta, models


def _paths(result, nets, history, w, order, split, system, draws, chunk):
    """Batched draw-major keys inside each coalition, in scheduled seed order."""
    mc = draws is not None
    tag = "mc" if mc else "plain"
    n, count = len(w), draws if mc else 1
    data = {k: [] for k in ("prediction", "output", "internal", "bounds")}
    for net, seed in zip(nets, result["seeds"]["members"], strict=True):
        pieces = {k: [] for k in data}
        for begin in range(0, count, chunk):
            size = min(chunk, count-begin)
            result["stage"] = dict(split=split, system=system, seed=seed, regime=tag,
                                   draw_range=[begin, begin+size])
            args = (net, history.repeat(size, 1), w.repeat(size, 1),
                    np.tile(order, (size, 1)), result["defects"])
            kw = dict(horizons=LEADS, timing=result["solver_seconds"][tag])
            if mc:
                keys = [("simulation", split, seed, system, o, d)
                        for d in range(begin, begin+size) for o in range(n)]
                with uq.locked(net, keys):
                    game = attribution.game(*args, **kw)
            else:
                game = attribution.game(*args, **kw)
            phi = game["phi"]
            internal = phi[..., 1]+phi[..., 2]
            attribution.check(result["defects"], "internal_shapley", internal, phi[..., 0]-phi[..., 3])
            for key, values in (("prediction", game["prediction"]), ("output", phi[..., 0]),
                                ("internal", internal), ("bounds", game["bounds"])):
                pieces[key].append(values.reshape(size, n, *values.shape[1:]))
        for key in data:
            data[key].append(np.concatenate(pieces[key]))
    return {key: np.stack(items) for key, items in data.items()}


def _system(result, models, beta, split, system, origins, draws, chunk, ranking):
    result["stage"] = dict(split=split, system=system)
    pair = result["seeds"][split][system]
    defects = result["defects"]
    with _timed(result, "source"):
        plant = sim.Plant("main", pair[0])
        (history, w, y), origin, order = sim.generate(plant, pair[1], origins)
    with _timed(result, "inference_plain"):
        plain = _paths(result, models["plain"], history, w, order, split, system, None, chunk)
    mc = None
    if models["dropout"]:
        with _timed(result, "inference_mc"):
            mc = _paths(result, models["dropout"], history, w, order, split, system, draws, chunk)
    result["stage"] = dict(split=split, system=system, operation="reference")
    with _timed(result, "reference"):
        ref = attribution.reference(plant, origin, w, order, defects, horizons=LEADS)
        teacher = attribution.game(plant, origin, w, order, defects, horizons=LEADS)
        for key in ("phi", "bounds", "states"):
            attribution.check(defects, "oracle_"+key, ref[key], teacher[key])
        actual = y[:, np.array(LEADS)-1].numpy()
        attribution.check(defects, "oracle_forecast", actual, teacher["prediction"])
    result["stage"]["operation"] = "diagnostics"
    with _timed(result, "diagnostics"):
        # Only E3 votes are ranked. The first model is ALWAYS the first seed.
        hull = synthetic._hull(plain["bounds"][:, 0])
        cells = dict(fine=selection.signs(hull), values=plain["internal"][ranking, 0],
                     truth=ref["phi"][..., 1]+ref["phi"][..., 2], y=actual)
        methods = summarize(plain, mc, calibration=split == "calibration")
        if split == "calibration":
            return dict(cells, methods=methods)
    with _timed(result, "ols"):
        ols = ols_game(beta, history.numpy(), w.numpy(), defects)
    with _timed(result, "persistence"):
        persistence = np.repeat(history[:, 5].numpy()[:, None], len(LEADS), axis=1)
    with _timed(result, "diagnostics"):
        if system == 0:
            result["example"] = dict(history=history[0].tolist(), w=w[0].tolist(),
                                     observed=actual[0].tolist(), leads=list(LEADS),
                                     oracle=ref["phi"][0].tolist(), estimators={})
        return diagnose(result, cells, methods, ref, system, ols, persistence, plain, mc)


def measure(block, *, freeze, steps=300, members=6, draws=50, chunk=10, uncertainty=True,
            development=False, train_size=2048, systems=12, origins=64):
    """Compute one independent block or return a failed block without resampling."""
    if (not callable(freeze) or members != 6 or systems not in range(2, 13)
            or min(origins, steps, train_size, draws, chunk) < 1):
        raise ValueError("expected freeze callback, six members, 2..12 systems and positive counts")
    if not development and (steps, train_size, systems, origins, draws) != (300, 2048, 12, 64, 50):
        raise ValueError("reduced designs require development=True")
    plan = seed_plan(block, development)
    for split in ("calibration", "test"):
        plan[split] = plan[split][:systems]
    result = dict(block=block, development=development, seeds=plan, fits=dict(plain=[], dropout=[]),
                  stage="fit", failures=[], timing={}, solver_seconds=dict(plain={}, mc={}),
                  defects={}, rows=[], counts=[], intervals=[], cells=[], diagnostics=[],
                  seed_diagnostics=[], ports=[])
    try:
        beta, models = _fit(result, steps, train_size, uncertainty)
        records = result["fits"]["plain"]
        rank = sorted(range(6), key=lambda i: (records[i]["rmse"], records[i]["seed"]))
        def run(split):
            return [_system(result, models, beta, split, i, origins, draws, chunk, rank)
                    for i in range(systems)]
        calibration = run("calibration")
        result["stage"] = "calibration"
        with _timed(result, "diagnostics"):
            keys = dict(training=["simulation", "train", "seed", "step", "position", "case"],
                        prediction=["simulation", "split", "seed", "system", "origin", "draw"],
                        steps=steps, batch=64, train_size=train_size, origins=origins, draws=draws,
                        probability=uq.DROP) if uncertainty else None
            locked = dict(block=block, development=development, seeds=plan, mask_keys=keys,
                          ranked_seeds=[plan["members"][i] for i in rank],
                          validation_rmse=[records[i]["rmse"] for i in rank],
                          choices=selection.calibrate(calibration),
                          calibration=calibrate(calibration))
        del calibration
        result["stage"] = "freeze"
        with _timed(result, "freeze"):
            freeze(locked)
            result["frozen"] = locked
        systems_data = run("test")
        result["stage"] = "aggregate"
        with _timed(result, "diagnostics"):
            result["rows"] = rows(result, systems_data)
    except (ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
        result["failures"].append(dict(stage=result["stage"], reason=str(exc)))
    del result["stage"]
    return result
