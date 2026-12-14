"""Port-Hamiltonian and matched vector fields, adapted from the toy models and E1 timing probe."""

__provenance__ = {
    "revision": "research-concept-hamiltonian-informed-neural-forecasting-of-unemployment-r08.md",
    "sections": ["Model"],
    "equations": ['1', '2', '3'],
    "invariants": ['energy_and_discrete_balance', 'matched_additive_control'],
}

import torch
from torch import nn

D = LATENT = DRIVERS = 2
LADDER = (2, 4, 8, 16)
DTYPE = torch.float64


def mlp(sizes):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1], dtype=DTYPE))
        if i < len(sizes) - 2:
            layers.append(nn.Tanh())
    return nn.Sequential(*layers)


# --------------------------------------------------------------------------- cores
class ImplicitCore(nn.Module):
    """Implicit step x' = x + h * rate(x, x', w) solved by fixed-point iteration.

    The iteration runs without autograd to `tol`; the returned state is re-evaluated with
    `n_grad` differentiable iterations (one-/two-step implicit gradient, exact in the limit
    of a contraction with small Lipschitz constant)."""

    tol = 1e-10
    max_iter = 60
    n_grad = 2

    def rate(self, x, xp, w, collect=False):
        raise NotImplementedError

    def phi(self, x, xp, w, h, collect=False):
        r, aux = self.rate(x, xp, w, collect)
        return x + h * r, aux

    def fixed_point(self, x, w, h):
        return lambda xp: self.phi(x, xp, w, h)[0]

    def substep(self, x, w, h, collect=False):
        # explicit Euler predictor
        with torch.no_grad():
            update = self.fixed_point(x, w, h)
            xp = update(x)
            its, ratio = 0, float("nan")
            prev = None
            for its in range(1, self.max_iter + 1):
                xn = update(xp)
                err = (xn - xp).abs().amax(-1)
                if prev is not None and prev.max() > 0:
                    ratio = float((err.max() / prev.max()).item())
                prev = err
                xp = xn
                if err.max() < self.tol:
                    break
            conv = (err < self.tol).double().mean()
        for _ in range(self.n_grad):
            xp = self.phi(x, xp, w, h)[0]
        if not collect:
            return xp, None
        with torch.no_grad():
            xn, aux = self.phi(x, xp, w, h, collect=True)
            r = xp - xn  # step residual at the returned state
            aux = dict(aux)
            aux["res_norm"] = r.norm(dim=-1)
            aux["iters"] = its
            aux["converged_frac"] = conv
            aux["contraction_ratio"] = ratio
            if "gbar" in aux:
                aux["gbar_dot_r"] = (aux["gbar"] * r).sum(-1)
                dH = self.H(xp) - self.H(x)
                aux["balance_err"] = dH - (h * (-aux["diss"] + aux["power"].sum(-1)))
        return xp, aux


class PHCore(ImplicitCore):
    """Eqs. 1 and 3. H = 1/2 x'Mx + psi(x), M = BB' + m0 I, psi = nu*softplus(MLP) >= 0.
    J = A - A', R = LL' + eps I, G; all three evaluated at the midpoint (A2)."""

    def __init__(self, hid=16, eps=1e-2, rho=1e-6, psi_hid=8, nu=0.05, m0=0.1, n_drivers=DRIVERS):
        super().__init__()
        self.eps, self.rho, self.nu, self.m0 = eps, rho, nu, m0
        self.nd = n_drivers
        self.B = nn.Parameter(0.4 * torch.eye(D, dtype=DTYPE) + 0.05 * torch.randn(D, D, dtype=DTYPE))
        self.psi_W1 = nn.Parameter(0.5 * torch.randn(psi_hid, D, dtype=DTYPE))
        self.psi_b1 = nn.Parameter(torch.zeros(psi_hid, dtype=DTYPE))
        self.psi_w2 = nn.Parameter(0.3 * torch.randn(psi_hid, dtype=DTYPE))
        self.psi_b2 = nn.Parameter(torch.zeros((), dtype=DTYPE))
        self.l1 = nn.Linear(D, hid, dtype=DTYPE)
        self.l2 = nn.Linear(hid, D * D + D * D + D * n_drivers, dtype=DTYPE)
        with torch.no_grad():
            self.l2.weight.mul_(0.02)
            b = torch.zeros(D * D + D * D + D * n_drivers, dtype=DTYPE)
            b[: D * D] = 0.2 * torch.randn(D * D, dtype=DTYPE)                         # A
            b[D * D: D * D + D * D] = (0.25 * torch.eye(D, dtype=DTYPE)).reshape(-1)    # L (lower part used)
            b[2 * D * D:] = 0.1 * torch.randn(D * n_drivers, dtype=DTYPE)               # G
            self.l2.bias.copy_(b)

    # --- Hamiltonian
    def M(self):
        return self.B @ self.B.T + self.m0 * torch.eye(D, device=self.B.device, dtype=self.B.dtype)

    def _psi_hidden(self, x):
        return torch.tanh(x @ self.psi_W1.T + self.psi_b1)

    def psi(self, x):
        t = self._psi_hidden(x)
        return self.nu * torch.nn.functional.softplus(t @ self.psi_w2 + self.psi_b2)

    def H(self, x, matrix=None):
        matrix = self.M() if matrix is None else matrix
        return 0.5 * ((x @ matrix) * x).sum(-1) + self.psi(x)

    def fixed_point(self, x, w, h):
        # Keep constants local to a single solve. Differentiable iterations
        # and final residual checks always recompute from live parameters.
        fixed = (self.M(), self._psi_hidden(x))
        return lambda xp: x + h * self.rate(x, xp, w, fixed=fixed)[0]

    def _grad_psi(self, x):
        t = self._psi_hidden(x)
        s = t @ self.psi_w2 + self.psi_b2
        coef = self.nu * torch.sigmoid(s)                                    # d softplus / ds
        return (coef[:, None] * (self.psi_w2 * (1 - t ** 2))) @ self.psi_W1

    def gradH(self, x, matrix=None):
        return x @ (self.M() if matrix is None else matrix) + self._grad_psi(x)

    def _psi_increment(self, t, xp, dx):
        """Evaluate psi(xp) - psi(x) without subtracting nearby energies."""
        tp = self._psi_hidden(xp)
        # tanh(b) - tanh(a) = tanh(b-a) * (1 - tanh(a)*tanh(b)).
        dt = torch.tanh(dx @ self.psi_W1.T) * (1 - t * tp)
        ds = dt @ self.psi_w2
        s = t @ self.psi_w2 + self.psi_b2
        sp = tp @ self.psi_w2 + self.psi_b2
        # For small ds use the softplus log-ratio. Bound the inactive branch
        # too: an infinite expm1 can poison gradients through torch.where.
        close = torch.log1p(torch.sigmoid(s) * torch.expm1(ds.clamp(-1., 1.)))
        direct = torch.nn.functional.softplus(sp) - torch.nn.functional.softplus(s)
        # Match softplus's linear branch, including crossings of its threshold.
        delta = torch.where((ds.abs() <= 1) & (s <= 20) & (sp <= 20), close, direct)
        return self.nu * torch.where((s > 20) & (sp > 20), ds, delta)

    def mats(self, xb):
        h = torch.tanh(self.l1(xb))
        o = self.l2(h)
        n = xb.shape[0]
        A = o[:, : D * D].reshape(n, D, D)
        Lm = torch.tril(o[:, D * D: 2 * D * D].reshape(n, D, D))
        G = o[:, 2 * D * D:].reshape(n, D, self.nd)
        J = A - A.transpose(-1, -2)
        R = Lm @ Lm.transpose(-1, -2) + self.eps * torch.eye(D, device=Lm.device, dtype=Lm.dtype)
        return J, R, G

    def dgrad(self, x, xp, fixed=None):
        """Midpoint discrete gradient (Ec. 3). Returns (gradbar, fallback_mask)."""
        xb = 0.5 * (x + xp)
        dx = xp - x
        matrix, t = fixed if fixed is not None else (self.M(), self._psi_hidden(x))
        if t.ndim == 1:  # Legacy (matrix, H(x)) cache has no hidden features.
            t = self._psi_hidden(x)
        gpsi = self._grad_psi(xb)
        g1 = xb @ matrix + gpsi
        n2 = (dx * dx).sum(-1)
        fb = n2.sqrt() < self.rho
        # The quadratic energy increment is exactly (xb @ M) dot dx.
        # Cancel it analytically before dividing by the squared step length.
        num = self._psi_increment(t, xp, dx) - (gpsi * dx).sum(-1)
        corr = torch.where(fb, torch.zeros_like(n2), num / torch.clamp(n2, min=self.rho ** 2))
        return g1 + corr[:, None] * dx, fb

    def rate(self, x, xp, w, collect=False, *, fixed=None):
        xb = 0.5 * (x + xp)
        gbar, fb = self.dgrad(x, xp, fixed)
        J, R, G = self.mats(xb)
        r = torch.bmm(J-R, gbar.unsqueeze(2)).squeeze(2) + torch.bmm(G, w.unsqueeze(2)).squeeze(2)
        if not collect:
            return r, None
        power = gbar.unsqueeze(-1).mul(G).sum(-2) * w                        # P_k = gbar' g_k w_k
        diss = torch.einsum("bi,bij,bj->b", gbar, R, gbar)
        return r, dict(gbar=gbar, fallback=fb, power=power, diss=diss,
                       gnorm=G.norm(dim=-2))

class SNLinear(nn.Linear):
    """Linear layer with exact spectral normalization: W / max(1, sigma_max(W)), Lipschitz <= 1."""

    def weight_sn(self):
        s = torch.linalg.matrix_norm(self.weight, 2)
        return self.weight / torch.clamp(s, min=1.0)

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight_sn(), self.bias)


class AField(ImplicitCore):
    """Control A: unconstrained neural vector field, same implicit midpoint solver."""

    def __init__(self, width):
        super().__init__()
        self.net = mlp([LATENT + DRIVERS, width, width, LATENT])
        with torch.no_grad():
            self.net[-1].weight.mul_(.1)

    def rate(self, x, xp, w, collect=False):
        return self.net(torch.cat(((x + xp)/2, w), -1)), {}


class StableField(ImplicitCore):
    """E1 control B: -1.5 x + f(x) + G w. Only the pH arm has state-dependent ports."""

    weights = None

    def __init__(self, width):
        super().__init__()
        self.f_layers = nn.ModuleList([SNLinear(LATENT, width, dtype=DTYPE),
                                       SNLinear(width, LATENT, dtype=DTYPE)])
        self.G = nn.Parameter(.1 * torch.randn(LATENT, DRIVERS, dtype=DTYPE))
        self.register_buffer('kappa', torch.tensor(1.5, dtype=DTYPE))

    def f(self, x):
        first, second = self.f_layers
        if self.weights is None or torch.is_grad_enabled():
            return second(torch.tanh(first(x)))
        h = nn.functional.linear(x, self.weights[0], first.bias)
        return nn.functional.linear(h.tanh(), self.weights[1], second.bias)

    def rate(self, x, xp, w, collect=False):
        midpoint = (x + xp) / 2
        return -self.kappa * midpoint + self.f(midpoint) + w @ self.G.T, {}


def core(arm, width):
    if arm == 'ph':
        return PHCore(width, n_drivers=DRIVERS)
    if arm == 'a':
        return AField(width)
    if arm == "b":
        return StableField(width)
    raise ValueError(f"unknown arm: {arm}")
