"""E39 step 0: what the stored zero-angle device runs say about checks.

The runs stored parities of chosen sets, not shots.  At zero angles every qubit should
read its input bit, so a parity of a set S measures the flips on S:

    m_S = E[(-1)^(number of flips in S)].

Independent flips would give m_S = prod_j m_j.  For a pair, P(both flip) =
(1 - m_i - m_j + m_ij) / 4 is what a two-qubit check would miss and P(exactly one) =
(1 - m_ij) / 2 is what it would reject.

Run from the project root:  python experiments/e39_zero_angle_checks.py
"""

import glob
import json
import os

import numpy as np

OUT = os.path.join("results", "e39")
ROOT = os.path.join("hardware_runs", "results")


def analyse(cal_path, arm="raw"):
    cal = json.load(open(cal_path))
    if not cal.get("symmetrised") or arm not in cal["arms"]:
        return None
    base = cal_path[: -len("_anglesweep.json")]
    model = json.load(open(base + "_model.json"))
    n = model["n"]
    sets = [tuple(S) for S in cal["sets"]]
    order = np.array([len(S) for S in sets])
    Y = np.array(cal["Y_runs"])
    sc = np.array(cal["scale_runs"])
    R = len(cal["scale"])
    m = np.array(cal["arms"][arm]["m"], float)
    if np.isnan(m).any():
        return None
    sign = np.array([(-1.0) ** Y[:, list(S)].sum(axis=1) for S in sets])
    sb = np.ones_like(m)
    sb[:, R:] = np.array([(-1.0) ** len(S) for S in sets])[:, None]
    mc = (m * sign * sb)[:, sc == 0.0]            # sets x zero-angle runs, all should be +1
    runs = mc.shape[1]
    shots = cal.get("shots_per_run", cal["shots"]) * runs
    mm = mc.mean(axis=1)
    single = mm[:n]
    flip = (1 - single) / 2
    edges = {tuple(sorted(e)) for e in model["edges"]}
    out = dict(run=os.path.basename(os.path.dirname(cal_path)), arm=arm, n=n, zero_angle_runs=int(runs),
               shots=int(shots), flip_mean=float(flip.mean()), flip_median=float(np.median(flip)),
               flip_max=float(flip.max()), by_order={})
    for k in sorted(set(order[order > 1])):
        idx = np.where(order == k)[0]
        meas = mm[idx]
        prod = np.array([np.prod(single[list(sets[i])]) for i in idx])
        se = np.sqrt(np.maximum(1 - meas ** 2, 1e-12) / shots)
        z = (meas - prod) / se
        row = dict(sets=int(len(idx)), measured=float(meas.mean()), product_of_singles=float(prod.mean()),
                   excess=float((meas - prod).mean()), excess_se=float(np.sqrt((se ** 2).sum()) / len(idx)),
                   sets_above_3_sigma=int((z > 3).sum()), sets_below_minus_3_sigma=int((z < -3).sum()),
                   rejected_by_parity_check=float(((1 - meas) / 2).mean()))
        if k == 2:
            qi = np.array([flip[sets[i][0]] for i in idx])
            qj = np.array([flip[sets[i][1]] for i in idx])
            both = (1 - single[[sets[i][0] for i in idx]] - single[[sets[i][1] for i in idx]] + meas) / 4
            adj = np.array([tuple(sorted(sets[i])) in edges for i in idx])
            row.update(both_flip=float(both.mean()), both_flip_if_independent=float((qi * qj).mean()),
                       one_flips=float(((1 - meas) / 2).mean()),
                       pairs_joined_by_a_gate=int(adj.sum()),
                       both_flip_joined=float(both[adj].mean()) if adj.any() else None,
                       both_flip_not_joined=float(both[~adj].mean()) if (~adj).any() else None,
                       indep_joined=float((qi * qj)[adj].mean()) if adj.any() else None,
                       indep_not_joined=float((qi * qj)[~adj].mean()) if (~adj).any() else None,
                       worst=[dict(pair=list(sets[i]), both=float(b), independent=float(a * c), joined=bool(g))
                              for i, b, a, c, g in sorted(zip(idx, both, qi, qj, adj), key=lambda t: -(t[1] - t[2] * t[3]))[:3]])
        out["by_order"][int(k)] = row
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for path in sorted(glob.glob(os.path.join(ROOT, "batch*", "*_anglesweep.json"))):
        for arm in ("raw", "mitigated"):
            try:
                r = analyse(path, arm)
            except Exception as exc:  # old formats
                print("skipped", path, arm, repr(exc)[:80])
                continue
            if r:
                rows.append(r)
    json.dump(rows, open(os.path.join(OUT, "zero_angle.json"), "w"), indent=1)
    for r in rows:
        if r["arm"] != "raw":
            continue
        print(f"\n{r['run']}  n={r['n']}  shots={r['shots']}  flip mean {r['flip_mean']:.4f} median {r['flip_median']:.4f} max {r['flip_max']:.3f}")
        for k, b in r["by_order"].items():
            line = (f"  order {k}: {b['sets']} sets, measured {b['measured']:.4f}, product {b['product_of_singles']:.4f}, "
                    f"excess {b['excess']:+.4f} +- {b['excess_se']:.4f}, >3s {b['sets_above_3_sigma']}, <-3s {b['sets_below_minus_3_sigma']}")
            if k == 2:
                line += (f"\n     both flip {b['both_flip']:.5f} (independent {b['both_flip_if_independent']:.5f}), one flips {b['one_flips']:.4f}; "
                         f"joined pairs {b['pairs_joined_by_a_gate']}: {b['both_flip_joined']} vs {b['indep_joined']}; "
                         f"others: {b['both_flip_not_joined']} vs {b['indep_not_joined']}")
            print(line)


if __name__ == "__main__":
    main()
