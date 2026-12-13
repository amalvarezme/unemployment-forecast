"""E2 simulator and output-only students, adapted from the v4b.6/7 design."""

import time
import numpy as np
import torch
from torch import nn

from .dynamics import DTYPE, ImplicitCore, mlp

__provenance__ = {
    "revision": "experiments-retrospective-unemployment-forecasting-and-selective-shapley-v03.md",
    "sections": ["E2"],
    "experiments": ["E2"],
    "invariants": ["disjoint_draws_and_paired_stress", "teacher_and_student_linear_ablation"],
}

ARMS = ("main", "rotate", "linear")
PORTS = np.array([[.4, .3], [0., .45], [.3, -.35], [0., 0.]])
AXIS = np.array([1.1, .65])
HORIZONS = (1, 6, 12)
DT = .5


def seeds(arm, block, rehearsal=False):
    if arm not in ARMS or not 0 <= block < 20:
        raise ValueError("unknown arm or block")
    base = (160000 if rehearsal else 60000) + 1000*block + (500 if arm != "main" else 0)
    return dict(training=base, validation=base+1, members=list(range(base+10, base+16)),
                calibration=[[base+100+i, base+200+i] for i in range(12)],
                test=[[base+300+i, base+400+i] for i in range(12)])


def rotate(z):
    return torch.stack((-z[:, 1], z[:, 0]), dim=1)


class Dynamics(ImplicitCore):
    def rate(self, x, xp, w, collect=False):
        j, r, g = self.fields((x+xp)/2, w)
        return j-r+g, {}

    def advance_checked(self, x, w):
        xp, aux = self.substep(x, w, DT, collect=True)
        if (float(aux["converged_frac"]) < 1 or not torch.isfinite(xp).all()
                or not float(aux["res_norm"].max()) < 1e-8):
            raise ArithmeticError("nonfinite or unconverged midpoint")
        return xp, aux


class Plant(Dynamics):
    """The latent simulator. Fit and validation callers receive observations only."""

    def __init__(self, arm, seed=None):
        super().__init__()
        self.linear = arm == "linear"
        self.ports = PORTS.copy()
        if seed is None:
            self.omega, self.offset = .35, np.array([.58, .58])
            self.amplitude, self.axes = .15, np.array([[2., 1.], [-1., 2.]])
        else:
            rng = np.random.default_rng(seed)
            self.omega, self.offset = rng.uniform(.2, .5), rng.uniform(.54, .65, 2)
            theta = rng.uniform(0, 2*np.pi, 2)
            self.amplitude = .12
            self.axes = 2*np.column_stack((np.cos(theta), np.sin(theta)))
            self.ports[:3] += rng.uniform(-.12, .12, (3, 2))
        if arm == "rotate":
            u, v = self.ports[1]
            self.ports[1] = v, -u

    def fields(self, z, w):
        r = torch.from_numpy(self.offset) + self.amplitude*torch.tanh(z @ torch.from_numpy(self.axes.T))
        gain = 1. if self.linear else 1+.2*torch.tanh(.9*z[:, :1]-.6*z[:, 1:])
        return self.omega*rotate(z), r*z, gain*(w @ torch.from_numpy(self.ports))

    def decode(self, x):
        if self.linear:
            return x[:, 0]
        return x[:, 0] + .18*torch.tanh(1.1*x[:, 0]+.65*x[:, 1])

    def readout(self, x):
        return x[..., 0] if self.linear else x[..., 0]+.18*np.tanh(x @ AXIS)

    def advance(self, x, force):
        """Independent NumPy midpoint iteration for generating and checking labels."""
        z = x
        for _ in range(60):
            r = self.offset + self.amplitude*np.tanh(z @ self.axes.T)
            rotation = self.omega*np.stack((-z[..., 1], z[..., 0]), -1)
            g = force if self.linear else (1+.2*np.tanh(z @ np.array([.9, -.6])))[..., None]*force
            mid = x + .25*(rotation - r*z + g)
            if np.max(abs(mid-z)) < 1e-13:
                return 2*mid-x, z, rotation, -r*z, g
            z = mid
        raise ArithmeticError("oracle midpoint did not converge")


def generate(plant, seed, n):
    rng = np.random.default_rng(seed)
    state = rng.uniform(-.6, .6, (n, 2))
    past = rng.uniform(-1., 1., (n, 6, 4))
    w = rng.uniform(-1., 1., (n, 4))*np.resize((.2, .6, 1.2, 1.8), n)[:, None]
    ys = []
    for month in range(18):
        force = (past[:, month] if month < 6 else w) @ plant.ports
        for _ in range(2):
            state = plant.advance(state, force)[0]
        if month == 5:
            origin = state
        ys.append(plant.readout(state))
    y = np.stack(ys, axis=1)
    history = np.column_stack((y[:, :6], past.reshape(n, -1)))
    observed = tuple(torch.from_numpy(a) for a in (history, w, y[:, 6:]))
    order = np.stack([rng.permutation(4) for _ in range(n)])
    return observed, torch.from_numpy(origin), order


class Student(Dynamics):
    def __init__(self, arm):
        super().__init__()
        self.linear = arm == "linear"
        # v4b.6 initialized the inherited encoder before replacing it. Preserve
        # that draw so that paired stress arms start from the same weights.
        mlp([30, 24, 16, 1])
        self.drag = mlp([2, 12, 2])
        self.omega = nn.Parameter(torch.zeros((), dtype=DTYPE))
        self.ports = nn.Parameter(.1*torch.randn(4, 2, dtype=DTYPE))
        self.encoder = mlp([30, 24, 16, 2])
        # Consume identical initialization draws before sampling paired batches.
        decoder, gains = mlp([2, 12, 1]), mlp([2, 12, 4])
        if not self.linear:
            self.decoder, self.gains = decoder, gains

    def initial(self, history):
        skip = torch.stack((history[:, 5], torch.zeros_like(history[:, 5])), 1)
        return skip + self.encoder(history)

    def decode(self, x):
        if self.linear:
            return x[:, 0]
        return x[:, 0] + .3*self.decoder(x).squeeze(-1).tanh()

    def fields(self, z, w):
        rotation = (.1+.5*self.omega.sigmoid()) * rotate(z)
        inputs = w if self.linear else w*(1+.25*self.gains(z).tanh())
        return rotation, (.4+.4*self.drag(z).sigmoid())*z, inputs @ self.ports


def predict(net, history, w, months):
    x, out = net.initial(history), []
    for _ in range(months):
        for _ in range(2):
            x, _ = net.advance_checked(x, w)
        out.append(net.decode(x))
    return torch.stack(out, 1)


def fit(arm, seed, train, validation, steps=300):
    start = time.perf_counter()
    torch.manual_seed(seed)
    net = Student(arm)
    opt = torch.optim.Adam(net.parameters(), lr=.01)
    history = []
    for step in range(steps):
        if step == 225:
            opt.param_groups[0]["lr"] = .003
        idx = torch.randint(len(train[0]), (64,))
        inputs, w, y = (a[idx] for a in train)
        opt.zero_grad()
        loss = (predict(net, inputs, w, 6)-y[:, :6]).square().mean()
        if not torch.isfinite(loss):
            raise ArithmeticError(f"nonfinite MSE at step {step+1}")
        history.append(loss.item())
        loss.backward()
        opt.step()
    net.eval().requires_grad_(False)
    error = predict(net, *validation[:2], 12)-validation[2]
    rmse = error[:, [0, 5, 11]].square().mean().sqrt().item()
    if not np.isfinite(rmse):
        raise ArithmeticError("nonfinite validation RMSE")
    return net, dict(seed=seed, rmse=rmse, mse=history, seconds=time.perf_counter()-start)
