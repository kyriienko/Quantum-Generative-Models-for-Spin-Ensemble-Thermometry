"""Shared helpers of the figure scripts: ``cached`` stores the numbers behind a figure,
``save`` writes a plain PNG. The plots are for checking numbers, not for presentation."""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def use():
    plt.rcParams.update({"font.size": 8, "figure.dpi": 100, "savefig.bbox": "tight"})


def cached(name, compute, folder=None):
    """Numbers behind one figure, stored in ``data/<name>.npz``.

    ``compute()`` returns a flat dict of arrays, scalars or strings. It runs only if the
    file is missing or the script is called with ``--recompute``; otherwise the stored
    arrays are loaded and the figure is drawn without any calculation.
    """
    import numpy as np
    folder = folder or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name + ".npz")
    if os.path.exists(path) and "--recompute" not in sys.argv:
        with np.load(path, allow_pickle=False) as f:
            print("loaded", path)
            return {k: f[k] for k in f.files}
    data = compute()
    np.savez_compressed(path, **data)
    print("computed and stored", path)
    return {k: np.asarray(v) for k, v in data.items()}


def save(fig, folder, name):
    """Write ``fig`` as ``<folder>/<name>`` (use a .png name) and close it."""
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print("wrote", path)
