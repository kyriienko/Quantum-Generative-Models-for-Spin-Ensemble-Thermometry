"""Reading a register from bitstrings (4x4 square lattice, exact simulation, 10 million strings).

Data: data/fig6_register_square.npz (single-qubit and pair averages at 40 evolution times, true
and fitted couplings and polarisations; couplings in rad/s).  Plots (figures/fig6_register.png):
single-qubit average m_j(t) of a corner, an edge and a bulk spin against time (points:
measured, line: fit; open markers: times withheld from the fit), fitted against true
coupling, and fitted against true polarisation (identity lines).

    python make_fig6_register.py [--recompute]
"""
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import figstyle as fs  # noqa: E402
from iqpgibbs import graphs, molecular as mol  # noqa: E402
from iqpgibbs.sampling import unpack_signs  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

SIDE = 4
TIMES_MS = np.linspace(3, 120, 40)
TOTAL_SHOTS = 10_000_000
WITHHELD = np.arange(3, 40, 4)            # every fourth time is withheld from the fit
J_RANGE_HZ = (3.0, 12.0)
R_RANGE = (0.05, 0.30)
G_MAX_HZ = 20.0
J_REF_HZ = 12.0                           # g0 = pi * J_REF_HZ, the largest coupling of the range
SHOW = [0, 1, 5]                          # corner, edge and bulk qubit in panel (b) (0-based)


def pair_chi2(m1, m2, shots):
    """Sum over times of the squared z-score of the pair covariance m_jk - m_j m_k.
    Off the graph it is zero, so the sum is about the number of times; on an edge it
    grows as (r_j r_k)^2 times the number of strings.  Stored, not used in the figure."""
    chi = np.zeros(m2.shape[1:])
    for l in range(len(shots)):
        chi += (m2[l] - np.outer(m1[l], m1[l])) ** 2 * shots[l]
    return chi


def compute():
    rng = np.random.default_rng(20261125)
    gr = graphs.square(SIDE, SIDE)
    n = gr.n
    edges = tuple(tuple(sorted(e)) for e in gr.edges)
    g = np.pi * rng.uniform(*J_RANGE_HZ, len(edges))
    r = rng.uniform(*R_RANGE, n)
    times = TIMES_MS * 1e-3
    shots = np.full(len(times), TOTAL_SHOTS // len(times))
    m1 = np.zeros((len(times), n))
    m2 = np.zeros((len(times), n, n))
    for l, (t, M) in enumerate(zip(times, shots)):
        x = mol.sample_output(edges, g, r, n, t, int(M), rng)
        s = unpack_signs(x, n).astype(np.float64)
        m1[l] = s.mean(axis=0)
        m2[l] = s.T @ s / M
    use = np.setdiff1d(np.arange(len(times)), WITHHELD)
    chi = pair_chi2(m1[use], m2[use], shots[use])
    t0 = time.perf_counter()
    settings = [mol.Setting(float(times[l]), int(shots[l]), m1[l]) for l in use]
    fit = mol.fit_multitime(settings, edges, n, np.pi * G_MAX_HZ, rng=rng)   # known graph
    secs = time.perf_counter() - t0
    return dict(times=times, shots=shots, m1=m1, m2=m2, withheld=WITHHELD, n=n,
                edges_true=np.array(edges), g_true=g, r_true=r,
                pair_chi2=chi, edges_found=np.array(edges), g_fit=fit.g, r_fit=fit.r,
                chi2=fit.chi2_per_point, fit_seconds=secs)

def J_matrix(n, edges, g):
    J = np.zeros((n, n))
    for (a, b), gg in zip(edges, g):
        J[a, b] = J[b, a] = gg / math.pi
    return J


if __name__ == "__main__":
    fs.use()
    d = fs.cached("fig6_register_square", compute)
    n = int(d["n"])
    et = [tuple(e) for e in d["edges_true"]]
    ef = [tuple(e) for e in d["edges_found"]]
    Jt, Jf = J_matrix(n, et, d["g_true"]), J_matrix(n, ef, d["g_fit"])
    print("edges: true %d, found %d, missed %d, false %d"
          % (len(et), len(ef), len(set(et) - set(ef)), len(set(ef) - set(et))))
    print("largest coupling error %.3f Hz, largest polarisation error %.4f, chi2/point %.2f, fit %.1f s"
          % (np.abs(Jt - Jf).max(), np.abs(d["r_true"] - d["r_fit"]).max(), float(d["chi2"]),
             float(d["fit_seconds"])))
    pc = d["pair_chi2"][np.triu_indices(n, 1)]
    on = np.array([(j, k) in set(et) for j, k in zip(*np.triu_indices(n, 1))])
    print("pair chi2 over %d times: on edges %s; largest off the graph %.1f"
          % (len(d["times"]) - len(d["withheld"]), np.round(np.sort(pc[on])).astype(int), pc[~on].max()))

    g0 = math.pi * J_REF_HZ
    fig, axs = plt.subplots(1, 3, figsize=(12, 3))
    ax = axs[0]
    tf = np.linspace(0, 1.03 * d["times"].max(), 600)
    pred = mol.predict_singletons(d["r_fit"], d["g_fit"], tf, ef, n)
    held = np.zeros(len(d["times"]), bool)
    held[d["withheld"]] = True
    se = 1 / np.sqrt(d["shots"])
    for j in SHOW:
        line, = ax.plot(1e3 * tf, pred[:, j], label="spin %d, fit" % (j + 1))
        ax.errorbar(1e3 * d["times"][~held], d["m1"][~held, j], yerr=se[~held], fmt="o", ms=3, color=line.get_color(),
                    label="spin %d, fitted times" % (j + 1))
        ax.plot(1e3 * d["times"][held], d["m1"][held, j], "s", ms=4, mfc="none", color=line.get_color(),
                label="spin %d, withheld times" % (j + 1))
    ax.set(xlabel="evolution time (ms)", ylabel="single-qubit average m_j(t)", title="single-qubit averages in time")
    ax.legend(fontsize=6)

    ax = axs[1]
    ax.plot(d["g_true"] / g0, d["g_fit"] / g0, "o", label="couplings")
    ax.plot([0, 1], [0, 1], "k-", label="identity")
    ax.set(xlabel="true coupling g / g0", ylabel="fitted coupling g / g0", title="fitted against true coupling")
    ax.legend()

    ax = axs[2]
    ax.plot(d["r_true"], d["r_fit"], "o", label="polarisations")
    ax.plot([0, 0.35], [0, 0.35], "k-", label="identity")
    ax.set(xlabel="true polarisation r", ylabel="fitted polarisation r", title="fitted against true polarisation")
    ax.legend()
    fig.tight_layout()
    fs.save(fig, os.path.join(HERE, "figures"), "fig6_register.png")
