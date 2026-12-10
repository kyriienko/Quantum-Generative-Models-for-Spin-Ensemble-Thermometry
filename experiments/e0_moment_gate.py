"""E0 - Moment gate.

Builds each circuit in ``configs/e0.yaml``, computes every base Walsh moment
``p_hat_0(S)`` for ``|S| <= max_order`` by the cut-term formula, cross-checks
against brute-force FWHT when ``n <= brute_force_max``, runs the even-cut support
check on Clifford families, and tabulates ``c_min``, incidence rank and
condition number.  Writes ``results/e0/<circuit>/moments.json`` and
``results/e0/REPORT.md``.

Run:  python experiments/e0_moment_gate.py [configs/e0.yaml]
"""

from __future__ import annotations

import itertools
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from iqpgibbs import circuit, exact, graphs, moments  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------------
def build_graph(gc):
    kind = gc["kind"]
    if kind == "square":
        return graphs.square(gc["w"], gc["L"])
    if kind == "strip":
        return graphs.strip(gc["w"], gc["L"])
    if kind == "rhg3d":
        return graphs.rhg3d_patch(gc.get("L", 2))
    if kind == "cubic3d":
        return graphs.cubic3d(gc["a"], gc["b"], gc["c"])
    if kind == "heavy_hex":
        return graphs.heavy_hex()
    if kind == "petersen":
        return graphs.petersen()
    raise ValueError(f"unknown graph kind {kind!r}")


def build_spec(entry, seed):
    g = build_graph(entry["graph"])
    fam = entry["family"]
    if fam == "fpi8":
        return g, circuit.f_pi8(g)
    if fam == "fgen":
        return g, circuit.f_gen(g, seed=seed)
    if fam == "rw_cz_t":
        return g, circuit.rw_cz_t(g, seed=seed)
    raise ValueError(f"unknown family {fam!r}")


def interior_mask(graph):
    """Boolean per-qubit 'is a boundary-free (bulk) vertex'.

    Defined only for the open square lattice (coords on a rectangle).  Returns
    ``None`` when the patch has no well-defined interior (single RHG cell,
    heavy-hex)."""
    if not graph.name.startswith(("square", "strip")) or not graph.coords:
        return None
    xs = [c[0] for c in graph.coords]
    ys = [c[1] for c in graph.coords]
    xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
    return [
        (xmin < c[0] < xmax) and (ymin < c[1] < ymax) for c in graph.coords
    ]


def connected(spec, S):
    Sset = set(S)
    if len(Sset) <= 1:
        return True
    adj = {v: set() for v in Sset}
    for i, j in spec.edges:
        if i in Sset and j in Sset:
            adj[i].add(j)
            adj[j].add(i)
    seen = set()
    stack = [next(iter(Sset))]
    while stack:
        v = stack.pop()
        if v in seen:
            continue
        seen.add(v)
        stack.extend(adj[v] - seen)
    return seen == Sset


# ---------------------------------------------------------------------------
def analyse(entry, cfg):
    g, spec = build_spec(entry, cfg["gen_seed"])
    n = spec.n
    max_order = cfg["max_order"]
    tol = cfg["tol"]
    degs = spec.degree()
    is_cz = moments.all_clifford(spec)

    # all moments up to max_order
    nonzero_counts = {k: 0 for k in range(1, max_order + 1)}
    total_counts = {k: 0 for k in range(1, max_order + 1)}
    connected_nonzero = []  # informative moments (connected support)
    all_moment_cache = {}
    for k in range(1, max_order + 1):
        for S in itertools.combinations(range(n), k):
            m = moments.cut_term_moment(spec, S)
            all_moment_cache[S] = m
            total_counts[k] += 1
            if abs(m) > tol:
                nonzero_counts[k] += 1
                if connected(spec, S):
                    connected_nonzero.append({"S": list(S), "order": k, "moment": m})

    # brute-force FWHT cross-check
    brute = {"checked": False, "max_abs_err": None, "n": n}
    if n <= cfg["brute_force_max"]:
        from iqpgibbs.conventions import subset_to_index

        P = exact.p0(spec.edges, spec.theta, spec.phi, n=n)
        ph = exact.fwht(P)  # ph[mask] = p_hat(S); compute the FWHT once
        err = 0.0
        for S, m in all_moment_cache.items():
            err = max(err, abs(m - ph[subset_to_index(S)]))
        prof = exact.fourier_profile(P, n)
        brute = {
            "checked": True,
            "max_abs_err": float(err),
            "n": n,
            "fourier_profile": prof.tolist(),
            "chi2_to_uniform": float(exact.chi2(P)),
        }

    # even-cut support check (predicate vs observed), Clifford families
    even = None
    if is_cz:
        exceptions = []
        n_pred = n_obs = 0
        for k in range(1, max_order + 1):
            for S in itertools.combinations(range(n), k):
                pred = moments.even_cut_allows(spec, S)
                obs = abs(all_moment_cache[S]) > tol
                n_pred += int(pred)
                n_obs += int(obs)
                if obs and not pred:
                    exceptions.append(list(S))
        even = {
            "n_predicted_allowed": n_pred,
            "n_observed_nonzero": n_obs,
            "n_exceptions": len(exceptions),
            "exceptions": exceptions[:50],
        }

    # bulk (boundary-free) moment magnitude for CZ families
    bulk = {"defined": False, "max_abs_bulk_moment": None, "note": ""}
    im = interior_mask(g)
    if im is None:
        bulk["note"] = "patch has no boundary-free subgraph; bulk check vacuous"
    else:
        mx = 0.0
        any_bulk = False
        for S, m in all_moment_cache.items():
            if all(im[i] for i in S):
                any_bulk = True
                mx = max(mx, abs(m))
        bulk = {
            "defined": True,
            "max_abs_bulk_moment": float(mx) if any_bulk else None,
            "n_interior_vertices": int(sum(im)),
            "note": "max |p_hat_0(S)| over subsets with all vertices interior",
        }

    # singleton table + conditioning
    sing = moments.singleton_table(spec)
    cond = moments.conditioning(spec)
    plaq = moments.plaquette_table(spec)

    # F_pi/8 singleton gate
    fpi8_check = None
    if entry["family"] == "fpi8":
        max_err = max(
            abs(row["moment"] - 2.0 ** (-(row["degree"] + 1) / 2)) for row in sing
        )
        fpi8_check = {
            "max_abs_err_vs_2pow": float(max_err),
            "passes_1e-12": bool(max_err < 1e-12),
            "by_degree": {},
        }
        for row in sing:
            d = row["degree"]
            fpi8_check["by_degree"].setdefault(
                d,
                {
                    "degree": d,
                    "predicted": 2.0 ** (-(d + 1) / 2),
                    "observed": row["moment"],
                    "count": 0,
                },
            )
            fpi8_check["by_degree"][d]["count"] += 1
        fpi8_check["by_degree"] = list(fpi8_check["by_degree"].values())

    return {
        "key": entry["key"],
        "note": entry.get("note", ""),
        "family": entry["family"],
        "graph": g.name,
        "spec_hash": spec.spec_hash,
        "n": n,
        "n_edges": len(spec.edges),
        "max_degree": max(degs),
        "degree_histogram": np.bincount(degs).tolist(),
        "all_clifford": is_cz,
        "total_counts": total_counts,
        "nonzero_counts": nonzero_counts,
        "c_min": cond["c_min"],
        "c_max": cond["c_max"],
        "incidence_rank": cond["incidence_rank"],
        "cond_diagonal_scaled": cond["cond_diagonal_scaled"],
        "cond_diagonal_unscaled": cond["cond_diagonal_unscaled"],
        "brute_force": brute,
        "even_cut": even,
        "bulk": bulk,
        "fpi8_check": fpi8_check,
        "singletons": sing,
        "plaquettes": plaq,
        "connected_nonzero_moments": connected_nonzero,
    }


# ---------------------------------------------------------------------------
def fmt_moment(m):
    return f"{m:+.6f}"


# ---------------------------------------------------------------------------
def make_plots(results, cfg, out_root):
    """Produce the E0 figures. Returns a list of (title, relative_path)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"font.size": 9, "axes.spines.top": False, "axes.spines.right": False}
    )
    figdir = os.path.join(out_root, "figures")
    os.makedirs(figdir, exist_ok=True)
    figs = []

    # (1) F_pi/8 singletons: observed vs predicted 2^-((d+1)/2), coloured by degree
    fpi8 = [r for r in results if r["family"] == "fpi8"]
    if fpi8:
        fig, axes = plt.subplots(1, len(fpi8), figsize=(5 * len(fpi8), 3.8), squeeze=False)
        for ax, r in zip(axes[0], fpi8):
            degs = [row["degree"] for row in r["singletons"]]
            obs = [row["moment"] for row in r["singletons"]]
            pred = [2.0 ** (-(d + 1) / 2) for d in degs]
            sc = ax.scatter(degs, obs, c=degs, cmap="viridis", s=40, zorder=3,
                            label="observed c_j")
            dd = sorted(set(degs))
            ax.plot(dd, [2.0 ** (-(d + 1) / 2) for d in dd], "k--", lw=1,
                    label="$2^{-(d+1)/2}$")
            ax.set(xlabel="qubit degree $d_j$", ylabel="singleton moment $c_j$",
                   title=r["key"])
            ax.legend(fontsize=8)
        fig.suptitle("F_pi/8 singletons coincide with the closed form")
        fig.tight_layout()
        p = os.path.join(figdir, "fpi8_singletons.png")
        fig.savefig(p, dpi=150)
        plt.close(fig)
        figs.append(("F_pi/8 singletons vs closed form", "figures/fpi8_singletons.png"))

    # (2) nonzero-moment counts by order, grouped by circuit
    fig, ax = plt.subplots(figsize=(8, 4))
    orders = list(range(1, cfg["max_order"] + 1))
    width = 0.8 / len(results)
    for i, r in enumerate(results):
        vals = [r["nonzero_counts"][k] for k in orders]
        x = np.arange(len(orders)) + i * width
        ax.bar(x, vals, width=width, label=r["key"])
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(orders)) + 0.4)
    ax.set_xticklabels([f"|S|={k}" for k in orders])
    ax.set(ylabel="# nonzero moments (log)", title="Nonzero base moments by order")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    p = os.path.join(figdir, "nonzero_counts.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    figs.append(("Nonzero-moment counts by order", "figures/nonzero_counts.png"))

    # (3) even-cut predicted vs observed (Clifford families)
    cz = [r for r in results if r["all_clifford"]]
    if cz:
        fig, ax = plt.subplots(figsize=(7, 4))
        keys = [r["key"] for r in cz]
        pred = [r["even_cut"]["n_predicted_allowed"] for r in cz]
        obs = [r["even_cut"]["n_observed_nonzero"] for r in cz]
        exc = [r["even_cut"]["n_exceptions"] for r in cz]
        x = np.arange(len(keys))
        ax.bar(x - 0.2, pred, 0.4, label="predicted (even-cut)")
        ax.bar(x + 0.2, obs, 0.4, label="observed nonzero")
        for xi, e in zip(x, exc):
            ax.text(xi, max(pred + obs) * 0.9, f"exc={e}", ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(keys, rotation=15, ha="right", fontsize=8)
        ax.set(ylabel="# subsets |S|<=%d" % cfg["max_order"],
               title="Even-cut lemma: predicted support = observed support")
        ax.legend(fontsize=8)
        fig.tight_layout()
        p = os.path.join(figdir, "even_cut.png")
        fig.savefig(p, dpi=150)
        plt.close(fig)
        figs.append(("Even-cut support: predicted vs observed", "figures/even_cut.png"))

    # (4) Fourier weight profile for brute-forceable circuits
    prof_rows = [r for r in results if r["brute_force"].get("fourier_profile")]
    if prof_rows:
        fig, ax = plt.subplots(figsize=(8, 4))
        for r in prof_rows:
            prof = np.array(r["brute_force"]["fourier_profile"])
            w = np.arange(len(prof))
            ax.plot(w[1:], prof[1:] + 1e-300, marker="o", ms=3,
                    label=f"{r['key']} (n={r['n']})")
        ax.set_yscale("log")
        ax.set(xlabel="Fourier weight |S|", ylabel=r"$\sum_{|S|=w}\hat p_0(S)^2$",
               title="Fourier weight profile of the base distribution")
        ax.legend(fontsize=8)
        fig.tight_layout()
        p = os.path.join(figdir, "fourier_profile.png")
        fig.savefig(p, dpi=150)
        plt.close(fig)
        figs.append(("Fourier weight profile of $p_0$", "figures/fourier_profile.png"))

    # (5) c_min across circuits
    fig, ax = plt.subplots(figsize=(7, 4))
    keys = [r["key"] for r in results]
    cmins = [r["c_min"] for r in results]
    ax.bar(np.arange(len(keys)), cmins, color="#176b88")
    for xi, v in enumerate(cmins):
        ax.text(xi, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(np.arange(len(keys)))
    ax.set_xticklabels(keys, rotation=15, ha="right", fontsize=8)
    ax.set(ylabel="$c_{min}$ (smallest singleton coeff.)",
           title="Singleton coefficient floor $c_{min}$ per circuit")
    fig.tight_layout()
    p = os.path.join(figdir, "cmin.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    figs.append(("$c_{min}$ per circuit", "figures/cmin.png"))

    return figs


def write_report(results, cfg, path, figs=None):
    agree_tol = cfg["agree_tol"]
    lines = []
    L = lines.append
    L("# E0 - Moment gate report")
    L("")
    L(f"_Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')}_")
    L("")
    L(
        "Scope: experiment. "
        "Computes all base Walsh moments `p_hat_0(S)` for `|S| <= "
        f"{cfg['max_order']}` by the cut-term light-cone formula; cross-checks "
        f"against brute-force FWHT for `n <= {cfg['brute_force_max']}`."
    )
    L("")

    # ---- Assumptions ----
    L("## Assumptions / spec interpretations")
    L("")
    L(
        "- **3D/RHG patch.** A simple-cubic 3x3x3 patch has 27 qubits but max degree 6. "
        "We use the canonical **RHG unit cell** "
        "(`rhg3d_patch(L=2)`): 18 qubits, every vertex degree 4, genuinely 3D. "
        "This also keeps `n <= 20`, so the 3D family gets the exact brute-force "
        "FWHT cross-check. A 27-qubit simple-cubic reading is available as "
        "`graphs.cubic3d(3,3,3)` but is degree-6 and not brute-forceable."
    )
    L(
        "- **\"Bulk\" moments.** Defined (boundary-free interior vertices) only for "
        "the open square lattice. The RHG unit cell and heavy-hex patch have no "
        "boundary-free subgraph, so their no-go evidence rests on the even-cut "
        "support check (zero predicate violations) rather than a bulk-magnitude "
        "number."
    )
    L(
        "- **F_gen geometry.** `F_gen` has no geometry of its own; we use a "
        "square `4x5` (20 qubits) so it is brute-force cross-checkable."
    )
    L("")

    # ---- G1 verdict ----
    cz = [r for r in results if r["all_clifford"]]
    fpi8 = [r for r in results if r["family"] == "fpi8"]
    fpi8_ok = all(r["fpi8_check"]["passes_1e-12"] for r in fpi8)
    cz_no_exc = all(r["even_cut"]["n_exceptions"] == 0 for r in cz)
    cz_bulk_ok = all(
        (not r["bulk"]["defined"])
        or (r["bulk"]["max_abs_bulk_moment"] is None)
        or (r["bulk"]["max_abs_bulk_moment"] < cfg["tol"])
        for r in cz
    )
    brute_ok = all(
        (not r["brute_force"]["checked"])
        or (r["brute_force"]["max_abs_err"] < agree_tol)
        for r in results
    )
    g1_pass = fpi8_ok and cz_no_exc and cz_bulk_ok and brute_ok

    L("## Gate G1 verdict")
    L("")
    L(f"**G1 {'PASSES' if g1_pass else 'DOES NOT PASS'}.**")
    L("")
    L(
        f"- F_pi/8 singletons equal `2^-((d+1)/2)` to 1e-12: "
        f"**{'yes' if fpi8_ok else 'NO'}** "
        f"(max err {max((r['fpi8_check']['max_abs_err_vs_2pow'] for r in fpi8), default=float('nan')):.2e})."
    )
    L(
        f"- CZ families: even-cut predicate violated zero times: "
        f"**{'yes' if cz_no_exc else 'NO'}**."
    )
    L(
        f"- CZ families: no nonzero *bulk* (boundary-free) moment of size "
        f"<= {cfg['max_order']}: **{'yes' if cz_bulk_ok else 'NO'}** "
        "(where a bulk region is defined)."
    )
    L(
        f"- Cut-term vs brute-force FWHT agree to {agree_tol:.0e} "
        f"(n <= {cfg['brute_force_max']}): **{'yes' if brute_ok else 'NO'}** "
        f"(max err {max((r['brute_force']['max_abs_err'] or 0.0 for r in results), default=0.0):.2e})."
    )
    L("")

    # ---- Figures ----
    if figs:
        L("## Figures")
        L("")
        for title, rel in figs:
            L(f"### {title}")
            L("")
            L(f"![{title}]({rel})")
            L("")

    # ---- Per-circuit sections ----
    for r in results:
        L(f"## {r['key']}")
        L("")
        L(f"_{r['note']}_")
        L("")
        L(f"- graph `{r['graph']}`, spec hash `{r['spec_hash']}`")
        L(
            f"- n = {r['n']}, edges = {r['n_edges']}, max degree = {r['max_degree']}, "
            f"degree histogram {r['degree_histogram']}"
        )
        L(f"- all-Clifford entanglers: {r['all_clifford']}")
        nz = ", ".join(
            f"|S|={k}: {r['nonzero_counts'][k]}/{r['total_counts'][k]}"
            for k in sorted(r["nonzero_counts"])
        )
        L(f"- nonzero moments ({nz})")
        L(
            f"- c_min = {r['c_min']:.6f}, c_max = {r['c_max']:.6f}, "
            f"incidence rank = {r['incidence_rank']} (of {r['n']}), "
            f"singleton condition number (scaled) = {r['cond_diagonal_scaled']:.3f}, "
            f"(unscaled) = {r['cond_diagonal_unscaled']:.3f}"
        )
        bf = r["brute_force"]
        if bf["checked"]:
            L(f"- brute-force FWHT cross-check (|S| <= {cfg['max_order']}): "
              f"max abs err = {bf['max_abs_err']:.2e}")
        else:
            L(f"- brute-force FWHT cross-check: skipped (n = {bf['n']} > "
              f"{cfg['brute_force_max']})")
        if r["even_cut"] is not None:
            e = r["even_cut"]
            L(
                f"- even-cut support: predicted-allowed = {e['n_predicted_allowed']}, "
                f"observed-nonzero = {e['n_observed_nonzero']}, "
                f"**exceptions = {e['n_exceptions']}**"
            )
        if r["bulk"]["defined"]:
            b = r["bulk"]
            mv = b["max_abs_bulk_moment"]
            L(
                f"- bulk check: {b['n_interior_vertices']} interior vertices, "
                f"max |bulk moment| = "
                f"{('%.2e' % mv) if mv is not None else 'n/a (no bulk subset <= order)'}"
            )
        else:
            L(f"- bulk check: {r['bulk']['note']}")

        if r["fpi8_check"] is not None:
            L("")
            L("  Singleton closed-form `c_j = 2^-((d+1)/2)` by degree:")
            L("")
            L("  | degree | predicted | observed | count |")
            L("  |---|---|---|---|")
            for row in sorted(r["fpi8_check"]["by_degree"], key=lambda x: x["degree"]):
                L(
                    f"  | {row['degree']} | {row['predicted']:.6f} | "
                    f"{row['observed']:.6f} | {row['count']} |"
                )
            L(f"\n  max abs err vs `2^-((d+1)/2)`: {r['fpi8_check']['max_abs_err_vs_2pow']:.2e}")

        # a few example nonzero connected moments by order
        L("")
        L("  Example connected nonzero moments:")
        L("")
        L("  | S | order | p_hat_0(S) |")
        L("  |---|---|---|")
        shown = {k: 0 for k in range(1, cfg["max_order"] + 1)}
        for row in r["connected_nonzero_moments"]:
            k = row["order"]
            if shown[k] < 3:
                L(f"  | {tuple(row['S'])} | {k} | {fmt_moment(row['moment'])} |")
                shown[k] += 1
        L("")

    # ---- surprises ----
    L("## Surprises / anomalies (verbatim)")
    L("")
    surprises = []
    for r in results:
        if r["even_cut"] and r["even_cut"]["n_exceptions"]:
            surprises.append(
                f"- `{r['key']}`: even-cut predicate violated on "
                f"{r['even_cut']['n_exceptions']} subset(s): "
                f"{r['even_cut']['exceptions']}"
            )
        if r["fpi8_check"] and not r["fpi8_check"]["passes_1e-12"]:
            surprises.append(
                f"- `{r['key']}`: F_pi/8 singleton error "
                f"{r['fpi8_check']['max_abs_err_vs_2pow']:.3e} exceeds 1e-12"
            )
        if r["brute_force"]["checked"] and r["brute_force"]["max_abs_err"] >= agree_tol:
            surprises.append(
                f"- `{r['key']}`: cut-term vs FWHT disagreement "
                f"{r['brute_force']['max_abs_err']:.3e} >= {agree_tol:.0e}"
            )
        if (
            r["bulk"]["defined"]
            and r["all_clifford"]
            and r["bulk"]["max_abs_bulk_moment"] is not None
            and r["bulk"]["max_abs_bulk_moment"] >= cfg["tol"]
        ):
            surprises.append(
                f"- `{r['key']}`: CZ family has a nonzero bulk moment, "
                f"max |bulk| = {r['bulk']['max_abs_bulk_moment']:.3e}"
            )
    if surprises:
        lines.extend(surprises)
    else:
        L("None. All numbers matched the analytical predictions "
          "(cut-term == FWHT to 1e-12; even-cut zero exceptions; "
          "F_pi/8 singletons = 2^-((d+1)/2) to 1e-12; no CZ bulk signal).")
    L("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return g1_pass


# ---------------------------------------------------------------------------
def main(config_path):
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out_root = os.path.join(ROOT, "results", "e0")
    os.makedirs(out_root, exist_ok=True)

    results = []
    for entry in cfg["circuits"]:
        print(f"[e0] analysing {entry['key']} ...", flush=True)
        r = analyse(entry, cfg)
        results.append(r)
        cdir = os.path.join(out_root, entry["key"])
        os.makedirs(cdir, exist_ok=True)
        with open(os.path.join(cdir, "moments.json"), "w", encoding="utf-8") as f:
            json.dump(r, f, indent=2)

    # meta
    with open(os.path.join(out_root, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "generated": datetime.now(timezone.utc).isoformat(),
                "config": cfg,
                "python": sys.version.split()[0],
                "numpy": np.__version__,
            },
            f,
            indent=2,
        )

    print("[e0] making plots ...", flush=True)
    figs = make_plots(results, cfg, out_root)

    report_path = os.path.join(out_root, "REPORT.md")
    g1 = write_report(results, cfg, report_path, figs=figs)
    print(f"[e0] wrote {report_path}")
    print(f"[e0] G1 {'PASSES' if g1 else 'DOES NOT PASS'}")
    return 0


if __name__ == "__main__":
    cfgp = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "configs", "e0.yaml")
    raise SystemExit(main(cfgp))
