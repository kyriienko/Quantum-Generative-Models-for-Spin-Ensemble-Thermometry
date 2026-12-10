"""Spin thermometry in numbers; all arrays are analytic and stored in data/figA_thermometry.npz.

Plots (figures/figA_thermometry.png): occupation q = 1/(1 + exp(h f / k_B T)) against
temperature for four level splittings; number of bitstrings M that give the temperature of one
spin to 10 % against occupation q for |c_j| = 1, 0.5, 0.2; and the probe coefficient
c_j = cos(2 phi) cos(2 chi t) - rho sin(2 phi) sin(2 chi t) against time for three spectator
polarisations rho.  --check verifies the last formula against a state-vector calculation.

    python make_figA_thermometry.py [--recompute] [--check]
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle as fs  # noqa: E402

F_HYP = 0.03                # GHz, carbon-13 near 2.8 T
GHZ_PER_K = 20.837          # k_B / h in GHz per kelvin
EPS = 0.10                  # relative accuracy of the temperature in panel (b)
VIS = [1.0, 0.5, 0.2]
RHO = [0.0, 0.5, 1.0]
PHI = np.pi / 8

# name, splitting (GHz), temperature (K), label offset in points, alignment
POINTS = [
    ("transmon qubits", 5.0, 0.052, (5, -5), "left"),
    ("defects", 1.0, 0.05, (-5, 4), "right"),
    ("spin qubits, 0.2 K", 18.0, 0.2, (5, -5), "left"),
    ("spin qubits, 1 K", 18.0, 1.0, (-5, 4), "right"),
    ("nuclear spins, 10 mK", 0.3, 0.010, (-5, 4), "right"),
    ("nuclear spins, 300 K", F_HYP, 300.0, (6, 0), "left"),
]
# effective spin temperature of a hyperpolarized nuclear spin with r = 0.3
R_HYP = 0.3


def occupation(f_ghz, t_k):
    return 1.0 / (1.0 + np.exp(f_ghz / (GHZ_PER_K * t_k)))


def samples(q, c, eps=EPS):
    r = 1 - 2 * q
    sens = q * (1 - q) * np.log((1 - q) / q)
    return (1 - c**2 * r**2) / (4 * c**2 * eps**2 * sens**2)


def probe(t, rho, phi=PHI):
    """Coefficient of a probe spin with one spectator; t in units of 1/chi."""
    return np.cos(2 * phi) * np.cos(2 * t) - rho * np.sin(2 * phi) * np.sin(2 * t)


def check():
    """State-vector check of probe(): probe spin 0, spectator spin 1 in a Z mixture."""
    Hd = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    Z = np.diag([1.0, -1.0])
    worst = 0.0
    for chi in (0.3, 0.9, 1.7):
        for rho in (0.0, 0.4, 1.0):
            m = 0.0
            for s, w in ((1, (1 + rho) / 2), (-1, (1 - rho) / 2)):
                D = np.diag(np.exp(1j * (PHI + s * chi) * np.diag(Z)))
                psi = Hd @ D @ Hd @ np.array([1.0, 0.0])
                m += w * np.real(np.vdot(psi, Z @ psi))
            worst = max(worst, abs(m - probe(chi, rho)))
    print("spectator formula, largest deviation from the state vector: %.1e" % worst)
    # two spectators against the product form Re[e^{2i phi} prod(cos + i rho sin)]
    chi, rho = np.array([0.4, 1.1]), np.array([0.3, 0.8])
    m = 0.0
    for s1 in (1, -1):
        for s2 in (1, -1):
            w = (1 + s1 * rho[0]) / 2 * (1 + s2 * rho[1]) / 2
            m += w * np.cos(2 * (PHI + s1 * chi[0] + s2 * chi[1]))
    form = np.real(np.exp(2j * PHI) * np.prod(np.cos(2 * chi) + 1j * rho * np.sin(2 * chi)))
    print("two spectators, deviation: %.1e" % abs(m - form))


def compute():
    f = np.logspace(-2, 2, 161)          # GHz
    T = np.logspace(-3, 3, 241)          # K
    F, TT = np.meshgrid(f, T)
    q = np.logspace(np.log10(2e-3), np.log10(0.45), 200)
    t = np.linspace(0, np.pi, 300)
    out = dict(f=f, T=T, occ=occupation(F, TT), q=q, t=t)
    for c in VIS:
        out["M_c%g" % c] = samples(q, c)
    for rho in RHO:
        out["probe_rho%g" % rho] = probe(t, rho)
    return out


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
    D = fs.cached("figA_thermometry", compute)

    import matplotlib.pyplot as plt
    fs.use()
    fig, axs = plt.subplots(1, 3, figsize=(12, 3))

    ax = axs[0]
    for f0 in (F_HYP, 1.0, 5.0, 18.0):
        k = np.argmin(np.abs(np.log(D["f"] / f0)))
        ax.plot(D["T"], D["occ"][:, k], label="splitting %.3g GHz" % D["f"][k])
    ax.set(xscale="log", xlabel="temperature (K)", ylabel="occupation q",
           title="occupation against temperature")
    ax.legend()

    ax = axs[1]
    for c in VIS:
        ax.plot(D["q"], D["M_c%g" % c], label="|c_j| = %g" % c)
    ax.set(xscale="log", yscale="log", xlabel="occupation q", ylabel="bitstrings for 10% in temperature",
           title="bitstrings needed against occupation")
    ax.legend()

    ax = axs[2]
    for rho in RHO:
        ax.plot(D["t"] / np.pi, D["probe_rho%g" % rho], label="rho = %g" % rho)
    ax.set(xlabel="evolution time chi t / pi", ylabel="probe coefficient c_j", title="probe spin with one spectator")
    ax.legend()
    fig.tight_layout()
    fs.save(fig, os.path.join(HERE, "figures"), "figA_thermometry.png")
    T_h = F_HYP / (GHZ_PER_K * 2 * np.arctanh(R_HYP))

    # numbers quoted in the text
    for q in (0.005, 0.01, 0.03):
        print("q = %.3f at 5 GHz: T = %.0f mK" % (q, 1e3 * 5.0 / (GHZ_PER_K * np.log((1 - q) / q))))
    for q, c in ((0.01, 0.5), (0.01, 0.2), (0.05, 0.5), (0.2, 0.5)):
        print("q = %.2f, |c| = %.1f: M = %.2e for 10%%" % (q, c, samples(q, c)))
    qq = np.linspace(0.01, 0.49, 4801)
    for c in VIS:
        k = np.argmin(samples(qq, c))
        print("|c| = %.1f: fewest samples %.0f at q = %.3f" % (c, samples(qq[k], c), qq[k]))
    for name, f, T, _, _ in POINTS:
        print("%-24s q = %.4f" % (name.replace("\n", " "), occupation(f, T)))
    print("hyperpolarized, r = %.1f at %.0f MHz: spin temperature %.1f mK" % (R_HYP, 1e3 * F_HYP, 1e3 * T_h))
