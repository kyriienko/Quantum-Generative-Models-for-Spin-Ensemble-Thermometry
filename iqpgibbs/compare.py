"""Competing generative models for Fig. 3.

All models are trained on the same bit strings as the closed-form method.

Quantum baselines, trained on the MMD^2 loss with a Gaussian kernel:

* :func:`mmd_same_model` -- our model (known circuit, unknown ``q``), gradient
  descent on MMD^2 instead of the closed form;
* :func:`mmd_iqp` -- an IQP Born machine with trainable gates.  Each visible
  qubit has a ``ZZ`` gate to its own unmeasured ancilla, which acts as a bit flip
  with probability ``sin^2(angle)``, so the family contains the target exactly.
  Variants: gates on the known graph, or on all pairs.

For ``n <= 20`` the MMD^2 loss is evaluated exactly through Walsh transforms
(``MMD^2 = sum_S w(S) (m_S - m_S^data)^2``), so these baselines carry no
estimator noise.  This favours them.

Classical baselines, trained on the negative log-likelihood:

* :func:`pairwise_maxent` -- maximum-entropy model with all pair couplings;
* :class:`MADE` -- autoregressive network;
* :class:`DiscreteFlow` -- binary discrete flow, layers ``z_d = x_d XOR mu_d(x_<d)``
  with a straight-through gradient (Tran et al., 2019) and a product base.

Strings are bit arrays ``[M, n]`` (column ``j`` = qubit ``j``); full distributions
are indexed by the integer with bit ``j`` = qubit ``j``, as elsewhere in the package.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch

F64 = torch.float64


# ---------------------------------------------------------------------------
# Walsh tools
# ---------------------------------------------------------------------------
def _hadamard(c):
    H = torch.ones(1, 1, dtype=F64)
    for _ in range(c):
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H


def fwht_t(v):
    """Unnormalised Walsh-Hadamard transform of a real torch vector of length ``2^n``."""
    n = v.shape[-1].bit_length() - 1
    chunks, r = [], n
    while r > 0:
        chunks.append(min(5, r))
        r -= chunks[-1]
    x = v.reshape([1 << c for c in chunks])
    for a, c in enumerate(chunks):
        x = torch.movedim(torch.tensordot(x, _hadamard(c).to(v.dtype), dims=([a], [0])), -1, a)
    return x.reshape(-1)


def fwht_np(v):
    return fwht_t(torch.as_tensor(np.asarray(v, float))).numpy()


def kron_ones(r):
    """Vector over subsets ``S`` (as masks) of ``prod_{j in S} r_j``."""
    out = torch.ones(1, dtype=r.dtype)
    for j in range(r.shape[0]):
        out = (torch.stack([torch.ones((), dtype=r.dtype), r[j]])[:, None] * out[None, :]).reshape(-1)
    return out


def popcount_table(n):
    out = np.zeros(1, dtype=np.int64)
    for _ in range(n):
        out = np.concatenate([out, out + 1])
    return out


def mmd_weights(n, sigmas):
    """Weights ``w(S)`` of the Gaussian-kernel MMD^2 in the Walsh basis.

    ``k(x, y) = exp(-|x - y|^2 / 2 sigma^2)`` gives, up to a constant factor,
    ``w(S) = p^|S| (1 - p)^(n - |S|)`` with ``p = (1 - exp(-1 / 2 sigma^2)) / 2``.
    Several bandwidths are averaged.  ``w(empty) = 0``.
    """
    k = popcount_table(n)
    w = np.zeros(1 << n)
    for s in sigmas:
        p = 0.5 * (1 - math.exp(-1 / (2 * s * s)))
        w += p ** k * (1 - p) ** (n - k) / len(sigmas)
    w[0] = 0.0
    return w


def default_sigmas(n):
    """Bandwidths ``sqrt(n) x {1, 1/2, 1/4}``: mean subset sizes from 1/4 to a few."""
    return [math.sqrt(n), math.sqrt(n) / 2, math.sqrt(n) / 4]


def empirical_moments(bits):
    """All Walsh moments of the data, ``m_S = <(-1)^{sum_{j in S} x_j}>``."""
    bits = np.asarray(bits)
    M, n = bits.shape
    idx = (bits.astype(np.int64) << np.arange(n)[None, :]).sum(axis=1)
    return fwht_np(np.bincount(idx, minlength=1 << n) / M)


# ---------------------------------------------------------------------------
# MMD^2 training
# ---------------------------------------------------------------------------
def mmd_same_model(c_all, m_data, w, steps=2000, lr=0.05, q0=0.25):
    """Gradient descent on the exact MMD^2 over ``q`` for the known circuit.

    ``c_all`` is the Walsh spectrum of the base distribution.  Returns
    ``(q, loss history, seconds)``.
    """
    c_all, m_data, w = (torch.as_tensor(np.asarray(a, float)) for a in (c_all, m_data, w))
    n = c_all.shape[0].bit_length() - 1
    u = torch.full((n,), math.log(q0 / (1 - q0)), dtype=F64, requires_grad=True)
    opt = torch.optim.Adam([u], lr=lr)
    hist, t0 = [], time.perf_counter()
    for _ in range(steps):
        opt.zero_grad()
        m = c_all * kron_ones(1 - 2 * torch.sigmoid(u))
        loss = (w * (m - m_data) ** 2).sum()
        loss.backward()
        opt.step()
        hist.append(loss.item())
    return torch.sigmoid(u).detach().numpy(), np.array(hist), time.perf_counter() - t0


def sign_matrix(n):
    x = np.arange(1 << n)
    return torch.as_tensor(1.0 - 2.0 * ((x[:, None] >> np.arange(n)[None, :]) & 1))


def iqp_ancilla_moments(S, ia, ib, theta, phi, anc):
    """Walsh spectrum of the visible marginal of the IQP Born machine with ancillas."""
    n = S.shape[1]
    N = S.shape[0]
    T = torch.zeros(n, n, dtype=F64).index_put((ia, ib), theta)
    Phi = ((S @ T) * S).sum(dim=1) + S @ phi
    p0 = (fwht_t(torch.cos(Phi)) ** 2 + fwht_t(torch.sin(Phi)) ** 2) / (N * N)
    return fwht_t(p0) * kron_ones(torch.cos(2 * anc))


def mmd_iqp(n, edges, m_data, w, steps=1500, lr=0.02, seed=0, init=0.2):
    """IQP Born machine with trainable gates on ``edges``, vertex phases and one ancilla
    per qubit, trained on the exact MMD^2.  Returns ``(p, params, history, seconds)``."""
    g = torch.Generator().manual_seed(seed)
    S = sign_matrix(n)
    ia = torch.as_tensor([a for a, b in edges])
    ib = torch.as_tensor([b for a, b in edges])
    theta = (init * torch.randn(len(edges), generator=g, dtype=F64)).requires_grad_()
    phi = (init * torch.randn(n, generator=g, dtype=F64)).requires_grad_()
    anc = (0.3 + 0.05 * torch.randn(n, generator=g, dtype=F64)).requires_grad_()
    m_data, w = torch.as_tensor(np.asarray(m_data, float)), torch.as_tensor(np.asarray(w, float))
    opt = torch.optim.Adam([theta, phi, anc], lr=lr)
    hist, t0 = [], time.perf_counter()
    best, best_state = math.inf, None
    for _ in range(steps):
        opt.zero_grad()
        loss = (w * (iqp_ancilla_moments(S, ia, ib, theta, phi, anc) - m_data) ** 2).sum()
        loss.backward()
        if loss.item() < best:
            best, best_state = loss.item(), [t.detach().clone() for t in (theta, phi, anc)]
        opt.step()
        hist.append(loss.item())
    secs = time.perf_counter() - t0
    with torch.no_grad():
        p = fwht_t(iqp_ancilla_moments(S, ia, ib, *best_state)) / (1 << n)
    p = np.clip(p.numpy(), 0, None)
    return p / p.sum(), [t.numpy() for t in best_state], np.array(hist), secs


# ---------------------------------------------------------------------------
# pairwise maximum entropy (exact partition function through Walsh transforms)
# ---------------------------------------------------------------------------
def pairwise_maxent(m_data, n, lam=0.0, maxiter=500):
    """Ising model with all pair couplings matching the data moments ``m_data`` (full
    Walsh spectrum of the data).  ``lam`` is a ridge penalty that keeps the couplings
    finite when a sample moment equals +-1.  Returns ``(p, seconds)``."""
    from scipy.optimize import minimize
    idx = np.array([1 << j for j in range(n)] +
                   [(1 << i) | (1 << j) for i in range(n) for j in range(i + 1, n)])
    target = np.asarray(m_data)[idx]
    t0 = time.perf_counter()

    def dist(th):
        v = np.zeros(1 << n)
        v[idx] = th
        e = fwht_np(v)
        shift = e.max()
        wgt = np.exp(e - shift)
        Z = wgt.sum()
        return wgt / Z, math.log(Z) + shift

    def negdual(th):
        p, logZ = dist(th)
        return logZ - th @ target + 0.5 * lam * th @ th, fwht_np(p)[idx] - target + lam * th

    res = minimize(negdual, np.zeros(len(idx)), jac=True, method="L-BFGS-B",
                   options={"maxiter": maxiter, "gtol": 1e-9, "ftol": 1e-14})
    return dist(res.x)[0], time.perf_counter() - t0


# ---------------------------------------------------------------------------
# autoregressive network and discrete flow
# ---------------------------------------------------------------------------
class _MaskedLinear(torch.nn.Linear):
    def __init__(self, mask):
        super().__init__(mask.shape[1], mask.shape[0])
        self.register_buffer("mask", mask)

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight * self.mask, self.bias)


class _MadeNet(torch.nn.Module):
    """Masked MLP: output ``d`` depends on inputs ``0..d-1`` only."""

    def __init__(self, n, hidden=256, layers=2):
        super().__init__()
        deg_in = torch.arange(1, n + 1)
        deg_h = (torch.arange(hidden) % max(n - 1, 1)) + 1
        mods, prev = [], deg_in
        for _ in range(layers):
            mods += [_MaskedLinear((deg_h[:, None] >= prev[None, :]).float()), torch.nn.ReLU()]
            prev = deg_h
        mods.append(_MaskedLinear((deg_in[:, None] > prev[None, :]).float()))
        self.net = torch.nn.Sequential(*mods)
        self.skip = _MaskedLinear((deg_in[:, None] > deg_in[None, :]).float())

    def forward(self, x):                 # x in {0, 1}
        s = 2 * x - 1
        return self.net(s) + self.skip(s)


class MADE(torch.nn.Module):
    def __init__(self, n, hidden=256, layers=2):
        super().__init__()
        self.net = _MadeNet(n, hidden, layers)

    def log_prob(self, x):
        return -torch.nn.functional.binary_cross_entropy_with_logits(
            self.net(x), x, reduction="none").sum(dim=1)


class DiscreteFlow(torch.nn.Module):
    """Binary autoregressive discrete flow with a product base distribution.

    Layer ``l``: ``z_d = x_d XOR mu_d(x_<d)`` in the ordering of that layer (orderings
    alternate between forward and reversed).  ``mu`` is a hard decision with a
    straight-through sigmoid gradient at temperature ``tau``.
    """

    def __init__(self, n, hidden=256, layers=2, flows=2, tau=0.1):
        super().__init__()
        self.nets = torch.nn.ModuleList([_MadeNet(n, hidden, layers) for _ in range(flows)])
        self.base = torch.nn.Parameter(torch.full((n,), -1.0))
        self.tau = tau

    def latent(self, x):
        z = x
        for l, net in enumerate(self.nets):
            if l % 2:
                z = z.flip(1)
            logit = net(z)
            soft = torch.sigmoid(logit / self.tau)
            mu = (logit > 0).float() + soft - soft.detach()
            z = z + mu - 2 * z * mu
            if l % 2:
                z = z.flip(1)
        return z

    def log_prob(self, x):
        z = self.latent(x)
        ls = torch.nn.functional.logsigmoid
        return (z * ls(self.base) + (1 - z) * ls(-self.base)).sum(dim=1)


def train_nll(model, bits, max_steps=20000, batch=256, lr=1e-3, patience=12, seed=0,
              weight_decay=1e-5):
    """Adam on the NLL with early stopping on a 10% validation split.
    Returns ``(steps taken, seconds)``; the model holds the best validation state."""
    g = torch.Generator().manual_seed(seed)
    X = torch.as_tensor(np.asarray(bits), dtype=torch.float32)
    M = X.shape[0]
    perm = torch.randperm(M, generator=g)
    nval = max(10, M // 10)
    Xv, Xt = X[perm[:nval]], X[perm[nval:]]
    batch = min(batch, Xt.shape[0])
    every = max(50, min(500, Xt.shape[0] // batch))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_state, bad, t0, step = math.inf, None, 0, time.perf_counter(), 0
    while step < max_steps:
        idx = torch.randint(0, Xt.shape[0], (batch,), generator=g)
        opt.zero_grad()
        loss = -model.log_prob(Xt[idx]).mean()
        loss.backward()
        opt.step()
        step += 1
        if step % every == 0:
            with torch.no_grad():
                v = float(-model.log_prob(Xv[:20000]).mean())
            if v < best - 1e-5:
                best, bad = v, 0
                best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.best_val = best            # validation NLL per string, for model selection
    return step, time.perf_counter() - t0


def log_prob_np(model, bits, batch=65536):
    X = np.asarray(bits)
    out = np.empty(X.shape[0])
    with torch.no_grad():
        for lo in range(0, X.shape[0], batch):
            xb = torch.as_tensor(X[lo:lo + batch], dtype=torch.float32)
            out[lo:lo + batch] = model.log_prob(xb).double().numpy()
    return out


def all_bits(n):
    x = np.arange(1 << n)
    return ((x[:, None] >> np.arange(n)[None, :]) & 1).astype(np.uint8)


def full_distribution(model, n):
    """``p(x)`` of a likelihood model on all ``2^n`` strings."""
    return np.exp(log_prob_np(model, all_bits(n)))
