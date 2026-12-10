"""E39 step 1: error model of the encoded circuit on a square-lattice processor.

Pauli errors are followed through the circuit exactly (Pauli frame, many shots at once).
The frame is that of the zero-angle circuit, which is a Clifford circuit.  Two kinds of
harm are recorded per shot:

  flips       output bits that differ from the ideal ones (what a zero-angle run shows);
  sign fault  an X or Y error sits on a qubit when a phase rotation acts on it.  At
              non-zero angles this reverses the sign of that rotation; it leaves no trace
              in the output of a zero-angle run and no check sees it.

Noise (per location, depolarizing): two-qubit gate p2, single-qubit gate p1, idle qubit
during a two-qubit layer p_idle, readout flip p_m.  Base values from the calibration
table of the processor (24 Nov 2026); a common factor is then fitted so that a bare
lattice circuit of the size of the 100-qubit run reproduces its measured flip rate.

Run from the project root:  python experiments/e39_error_model.py
"""

import json
import os
import time

import numpy as np

OUT = os.path.join("results", "e39")
BASE = dict(p2=0.0017, p1=0.0002, p_idle=0.0004, p_m=0.006)
SHOTS = 200_000
W, L = 10, 10          # physical lattice of the encoded circuits


# ---------------------------------------------------------------------------
# Pauli-frame simulation
# ---------------------------------------------------------------------------
def run(layers, n, noise, shots, rng, rz_all_counts=True):
    """``layers``: list of lists of ops ("h", q), ("cx", c, t), ("rz", q).
    Returns (flips [shots, n] bool, sign_fault [shots] bool)."""
    x = np.zeros((shots, n), bool)
    z = np.zeros((shots, n), bool)
    fault = np.zeros(shots, bool)
    p2, p1, pi_, pm = noise["p2"], noise["p1"], noise["p_idle"], noise["p_m"]

    def dep1(q, p):
        if p <= 0:
            return
        r = rng.random(shots)
        hit = r < p
        k = rng.integers(1, 4, shots)
        x[:, q] ^= hit & ((k & 1) > 0)
        z[:, q] ^= hit & ((k & 2) > 0)

    def dep2(a, b, p):
        if p <= 0:
            return
        hit = rng.random(shots) < p
        k = rng.integers(1, 16, shots)
        x[:, a] ^= hit & ((k & 1) > 0)
        z[:, a] ^= hit & ((k & 2) > 0)
        x[:, b] ^= hit & ((k & 4) > 0)
        z[:, b] ^= hit & ((k & 8) > 0)

    for layer in layers:
        busy = set()
        two = any(op[0] == "cx" for op in layer)
        for op in layer:
            if op[0] == "h":
                q = op[1]
                x[:, q], z[:, q] = z[:, q].copy(), x[:, q].copy()
                dep1(q, p1)
                busy.add(q)
            elif op[0] == "cx":
                c, t = op[1], op[2]
                x[:, t] ^= x[:, c]
                z[:, c] ^= z[:, t]
                dep2(c, t, p2)
                dep1(t, 2 * p1)          # the two Hadamards that turn CZ into CNOT
                busy.update((c, t))
            elif op[0] == "rz":
                fault |= x[:, op[1]]     # virtual gate: no error, no time
            else:
                raise ValueError(op)
        if two:
            for q in range(n):
                if q not in busy:
                    dep1(q, pi_)
    flips = x ^ (rng.random((shots, n)) < pm)
    return flips, fault


# ---------------------------------------------------------------------------
# Circuits
# ---------------------------------------------------------------------------
def zz(layers_a, layers_b, a, b):
    """ZZ rotation on (a, b): CNOT, RZ on the target, CNOT, spread over two layers."""
    layers_a.append(("cx", a, b))
    layers_a.append(("rz", b))
    layers_b.append(("cx", a, b))


def link_layers(pairs):
    la, lb = [], []
    for a, b in pairs:
        zz(la, lb, a, b)
    return [la, lb] if la else []


def bare(n, colours, phases=True):
    layers = [[("h", q) for q in range(n)]]
    if phases:
        layers.append([("rz", q) for q in range(n)])
    for pairs in colours:
        layers += link_layers(pairs)
    layers.append([("h", q) for q in range(n)])
    return layers


def grid_colours(w, l, keep=None):
    """Four colours of the edges of a w x l grid (qubit = y * w + x)."""
    q = lambda xx, yy: yy * w + xx
    cols = [[(q(xx, yy), q(xx + 1, yy)) for yy in range(l) for xx in range(s, w - 1, 2)] for s in (0, 1)]
    cols += [[(q(xx, yy), q(xx, yy + 1)) for xx in range(w) for yy in range(s, l - 1, 2)] for s in (0, 1)]
    if keep is not None:
        cols = [[e for e in c if e in keep] for c in cols]
    return cols


def brick_colours(w, l):
    """Logical graph of variant A on a w x l grid: all vertical edges, horizontal edges
    (0,1), (2,3), ... of each row."""
    c = grid_colours(w, l)
    return [c[0], c[2], c[3]]


def dimer_qubits(k, y):
    return y * W + 2 * k, y * W + 2 * k + 1      # (left, right)


def encoded_A(first_fanout=True):
    """Parities kept on one qubit of each dimer ("holder") through the whole circuit.
    Even dimers hold on the right, odd dimers on the left; logical graph = brick lattice."""
    n = W * L
    nk = W // 2
    hold, memb = {}, {}
    for y in range(L):
        for k in range(nk):
            a, b = dimer_qubits(k, y)
            hold[(k, y)], memb[(k, y)] = (b, a) if k % 2 == 0 else (a, b)
    comp = [("cx", memb[d], hold[d]) for d in hold]
    layers = [[("h", q) for q in range(n)]]
    if first_fanout:
        layers.append(list(comp))
    layers.append([("rz", hold[d]) for d in hold])
    layers += link_layers([(hold[(k, y)], hold[(k + 1, y)]) for y in range(L) for k in range(0, nk - 1, 2)])
    for s in (0, 1):
        layers += link_layers([(hold[(k, y)], hold[(k, y + 1)]) for k in range(nk) for y in range(s, L - 1, 2)])
    layers.append(list(comp))
    layers.append([("h", q) for q in range(n)])
    return layers, [dimer_qubits(k, y) for y in range(L) for k in range(nk)]


def encoded_B(per_colour=False):
    """Logical square lattice of degree 4.  ``per_colour`` False: the holder of a dimer is
    switched between its two qubits when needed.  True: parities are computed and
    uncomputed around every colour of links (the encoded state is exposed in between)."""
    n = W * L
    nk = W // 2
    D = [(k, y) for y in range(L) for k in range(nk)]
    left = {d: dimer_qubits(*d)[0] for d in D}
    right = {d: dimer_qubits(*d)[1] for d in D}
    to_right = lambda ds: [("cx", left[d], right[d]) for d in ds]
    to_left = lambda ds: [("cx", right[d], left[d]) for d in ds]
    even = [d for d in D if d[0] % 2 == 0]
    odd = [d for d in D if d[0] % 2 == 1]
    vert = [[((k, y), (k, y + 1)) for k in range(nk) for y in range(s, L - 1, 2)] for s in (0, 1)]
    hor_e = [((k, y), (k + 1, y)) for y in range(L) for k in range(0, nk - 1, 2)]
    hor_o = [((k, y), (k + 1, y)) for y in range(L) for k in range(1, nk - 1, 2)]
    layers = [[("h", q) for q in range(n)]]
    if not per_colour:
        layers.append(to_right(D))
        layers.append([("rz", right[d]) for d in D])
        for v in vert:
            layers += link_layers([(right[a], right[b]) for a, b in v])
        layers += [to_right(odd), to_left(odd)]                       # odd dimers now hold left
        layers += link_layers([(right[a], left[b]) for a, b in hor_e])
        layers += [to_right(even) + to_left(odd), to_left(even) + to_right(odd)]
        layers += link_layers([(right[a], left[b]) for a, b in hor_o])
        layers.append(to_left(even) + to_right(odd))
    else:
        first = True
        for v in vert:
            used = sorted({d for e in v for d in e})
            layers.append(to_right(used))
            if first:
                layers.append([("rz", right[d]) for d in used])
                first = False
            layers += link_layers([(right[a], right[b]) for a, b in v])
            layers.append(to_right(used))
        for h in (hor_e, hor_o):
            la = [d for d, _ in h]
            lb = [d for _, d in h]
            layers.append(to_right(la) + to_left(lb))
            layers += link_layers([(right[a], left[b]) for a, b in h])
            layers.append(to_right(la) + to_left(lb))
    layers.append([("h", q) for q in range(n)])
    return layers, [dimer_qubits(*d) for d in D]


def count(layers):
    two = sum(op[0] == "cx" for layer in layers for op in layer)
    depth = sum(any(op[0] == "cx" for op in layer) for layer in layers)
    return two, depth


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------
def score_bare(flips, fault):
    any_flip = flips.any(axis=1)
    return dict(flip_per_qubit=float(flips.mean()), shots_with_flip=float(any_flip.mean()),
                shots_with_flip_or_sign_fault=float((any_flip | fault).mean()),
                shots_with_sign_fault=float(fault.mean()))


def score_encoded(flips, fault, dimers):
    a = flips[:, [d[0] for d in dimers]]
    b = flips[:, [d[1] for d in dimers]]
    kept = ~(a ^ b).any(axis=1)
    logical = (a & b)
    k = kept.sum()
    return dict(kept=float(kept.mean()),
                flip_per_qubit=float(flips.mean()),
                one_of_pair=float((a ^ b).mean()), both_of_pair=float(logical.mean()),
                both_if_independent=float((a.mean(axis=0) * b.mean(axis=0)).mean()),
                kept_with_flip=float(logical[kept].any(axis=1).mean()) if k else None,
                kept_with_flip_or_sign_fault=float((logical[kept].any(axis=1) | fault[kept]).mean()) if k else None,
                kept_with_sign_fault=float(fault[kept].mean()) if k else None,
                residual_per_dimer=float(logical[kept].mean()) if k else None)


def scaled(noise, s):
    return {k: v * s for k, v in noise.items()}


def self_test(rng):
    for name, (layers, dimers) in (("A", encoded_A()), ("B", encoded_B()), ("B'", encoded_B(True))):
        f, ft = run(layers, W * L, dict(p2=0, p1=0, p_idle=0, p_m=0), 4, rng)
        assert not f.any() and not ft.any(), name


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(39)
    t0 = time.time()
    self_test(rng)

    # --- calibration: bare lattice circuit like the 100-qubit run (143 edges, 8 layers) ---
    all_edges = [e for c in grid_colours(10, 10) for e in c]
    pick = rng.choice(len(all_edges), 143, replace=False)
    keep = {all_edges[i] for i in pick}
    cal = bare(100, grid_colours(10, 10, keep))
    res = dict(base_noise=BASE, calibration={})
    target = 0.0205

    def cal_run(noise):
        f, _ = run(cal, 100, noise, 100_000, rng)
        pairs = np.array(sorted(keep))
        fa, fb = f[:, pairs[:, 0]], f[:, pairs[:, 1]]
        return float(f.mean()), float((fa & fb).mean()), float((fa.mean(0) * fb.mean(0)).mean())

    f1, both1, ind1 = cal_run(BASE)
    s = target / f1
    for _ in range(3):
        fs, boths, inds = cal_run(scaled(BASE, s))
        s *= target / fs
    fs, boths, inds = cal_run(scaled(BASE, s))
    res["calibration"] = dict(circuit="bare 10x10 lattice, 143 random edges", gates=count(cal),
                              table_rates=dict(flip=f1, both_flip_joined=both1, both_if_independent=ind1),
                              factor=s, fitted=dict(flip=fs, both_flip_joined=boths, both_if_independent=inds),
                              measured_100_qubit_run=dict(flip=0.0205, both_flip_joined=0.00254, both_if_independent=0.00043))
    print("calibration:", json.dumps(res["calibration"], indent=1), flush=True)

    circuits = {
        "bare brick, 50 qubits": (bare(50, brick_colours(5, 10)), None, 50),
        "bare square, 50 qubits": (bare(50, grid_colours(5, 10)), None, 50),
        "A: brick, holder fixed": (*encoded_A(), 100),
        "C: brick, copies before readout only": (*encoded_A(first_fanout=False), 100),
        "B: square, holder switched": (*encoded_B(), 100),
        "B': square, computed per colour": (*encoded_B(True), 100),
    }
    sources = {"all": None, "two-qubit gates only": "p2", "readout only": "p_m", "idle only": "p_idle",
               "single-qubit gates only": "p1"}
    res["runs"] = []
    for label, noise0 in (("table rates", BASE), ("fitted rates", scaled(BASE, s))):
        for cname, (layers, dimers, n) in circuits.items():
            for sname, key in sources.items():
                if label == "table rates" and key is not None:
                    continue
                noise = dict(noise0) if key is None else {k: (v if k == key else 0.0) for k, v in noise0.items()}
                f, ft = run(layers, n, noise, SHOTS, rng)
                sc = score_bare(f, ft) if dimers is None else score_encoded(f, ft, dimers)
                two, depth = count(layers)
                res["runs"].append(dict(rates=label, circuit=cname, source=sname, qubits=n,
                                        two_qubit_gates=two, two_qubit_layers=depth, **sc))
            print(f"{label} | {cname} done ({time.time() - t0:.0f} s)", flush=True)
    res["seconds"] = time.time() - t0
    json.dump(res, open(os.path.join(OUT, "error_model.json"), "w"), indent=1)

    for label in ("table rates", "fitted rates"):
        print(f"\n== {label}, all sources")
        for r in res["runs"]:
            if r["rates"] == label and r["source"] == "all":
                if "kept" in r:
                    print(f"{r['circuit']:38s} CZ {r['two_qubit_gates']:4d} layers {r['two_qubit_layers']:2d} | kept {r['kept']:.3f} | "
                          f"kept shots with flip {r['kept_with_flip']:.3f}, with flip or sign fault {r['kept_with_flip_or_sign_fault']:.3f} | "
                          f"pair: one {r['one_of_pair']:.4f} both {r['both_of_pair']:.5f} (indep {r['both_if_independent']:.5f})")
                else:
                    print(f"{r['circuit']:38s} CZ {r['two_qubit_gates']:4d} layers {r['two_qubit_layers']:2d} | flip/qubit {r['flip_per_qubit']:.4f} | "
                          f"shots with flip {r['shots_with_flip']:.3f}, with flip or sign fault {r['shots_with_flip_or_sign_fault']:.3f}")
    print("\n== fitted rates, by source: (bare) shots with flip | (encoded) kept, kept with flip, kept with sign fault")
    for r in res["runs"]:
        if r["rates"] == "fitted rates" and r["source"] != "all":
            if "kept" in r:
                print(f"{r['circuit']:38s} {r['source']:24s} kept {r['kept']:.3f}  flip {r['kept_with_flip']:.4f}  sign {r['kept_with_sign_fault']:.4f}")
            else:
                print(f"{r['circuit']:38s} {r['source']:24s} flip {r['shots_with_flip']:.4f}  sign {r['shots_with_sign_fault']:.4f}")


if __name__ == "__main__":
    main()
