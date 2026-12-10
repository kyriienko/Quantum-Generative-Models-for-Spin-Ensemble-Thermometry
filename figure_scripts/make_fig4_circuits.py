"""Fig. 4: which circuits are learnable, and which anticoncentrate (plain plots).

Plots: visibility c_j against entangling angle, closed form cos(2 phi) cos(2 theta)^d against
estimates from samples of the bare 4x4 circuit (d = 2, 3, 4); collision rate (1/n) ln Z_0 against
angle on square lattices up to 6x10 and per added qubit, with the proven lower bound.

Data: figure_scripts/data/fig4_collision_large.npz, fig4_visibility.npz (computed by this script).
Run from figure_scripts:  python make_fig4_circuits.py
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "figures")
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import figstyle as fs  # noqa: E402
from iqpgibbs import circuit, graphs, learn, sampling, sweep  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

PHI = math.pi / 8
SIZES = [(4, 4), (6, 6), (6, 8), (6, 10)]
THETAS = np.linspace(0, math.pi / 4, 25)
VIS_THETAS = np.arange(1, 12) * math.pi / 48     # includes pi/16, pi/12, pi/8, 3pi/16
VIS_M = 100_000
VIS_QUBITS = {2: 0, 3: 1, 4: 5}                  # neighbours -> qubit of the 4x4 lattice


def compute():
    lnZ = np.zeros((len(SIZES), len(THETAS)))
    for a, (w, L) in enumerate(SIZES):
        g = graphs.square(w, L)
        for b, th in enumerate(THETAS):
            lnZ[a, b] = sweep.collision_log(circuit.from_graph(g, th, PHI), w, L)
        print("  %dx%d done" % (w, L), flush=True)
    return dict(thetas=THETAS, n=np.array([w * L for w, L in SIZES]), lnZ=lnZ, phi=PHI)


def compute_visibility():
    """Single-qubit averages of VIS_M samples of the bare circuit on a 4x4 lattice."""
    g = graphs.square(4, 4)
    rng = np.random.default_rng(20261124)
    m, c = [], []
    for th in VIS_THETAS:
        spec = circuit.from_graph(g, th, PHI)
        z = sampling.ExactSampler(spec).sample_base(VIS_M, rng)
        m.append(1 - 2 * sampling.unpack_bits(z, g.n).mean(axis=0))
        c.append(learn.base_singletons(spec))
    return dict(thetas=VIS_THETAS, m=np.array(m), c=np.array(c), M=VIS_M, phi=PHI)


if __name__ == "__main__":
    fs.use()
    d = fs.cached("fig4_collision_large", compute)
    v = fs.cached("fig4_visibility", compute_visibility)
    fig, axs = plt.subplots(1, 2, figsize=(8, 3))
    th = np.linspace(0, math.pi / 4, 400)

    # visibility against angle: closed form (lines) and estimates from samples (markers)
    ax = axs[0]
    for deg in [2, 3, 4]:
        j = VIS_QUBITS[deg]
        l, = ax.plot(th, math.cos(2 * PHI) * np.cos(2 * th) ** deg, label="closed form, d=%d" % deg)
        ax.errorbar(v["thetas"], v["m"][:, j], yerr=np.sqrt((1 - v["m"][:, j] ** 2) / float(v["M"])),
                    fmt="o", color=l.get_color(), label="samples, d=%d" % deg)
    ax.legend(fontsize=6)
    ax.set_xlabel("entangling angle theta (rad)")
    ax.set_ylabel("visibility c_j")
    ax.set_title("visibility vs angle (4x4)")

    # collision rate against angle: finite lattices and rate per added qubit
    ax = axs[1]
    for a in [0, 1, 3]:
        ax.plot(d["thetas"], d["lnZ"][a] / d["n"][a], "o-", label="n=%d" % int(d["n"][a]))
    bulk = (d["lnZ"][3] - d["lnZ"][2]) / (d["n"][3] - d["n"][2])
    ok = bulk > 1e-5
    ax.plot(d["thetas"][ok], bulk[ok], "o-", label="per added qubit")
    cmin = math.cos(2 * PHI) * np.cos(2 * th) ** 4
    ax.plot(th, np.log1p(cmin ** 2) / 65, "k--", label="proven lower bound")
    ax.set_yscale("log")
    ax.set_ylim(2e-4, 1)
    ax.set_xlabel("entangling angle theta (rad)")
    ax.set_ylabel("collision rate (1/n) ln Z_0")
    ax.set_title("collision rate vs angle")
    ax.legend(fontsize=6)

    fig.tight_layout()
    fs.save(fig, FIGS, "fig4_circuits.png")
    print("largest |m - c| over all qubits and angles: %.4f" % np.abs(v["m"] - v["c"]).max())
