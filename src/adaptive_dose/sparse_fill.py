"""Sparse scan + Gaussian-process fill: the "spatial sparsity" arm.

Visit only a spread-out subset of pixels, each at the full per-pixel dose cap (so n = budget / cap visits), denoise
what was measured, then FILL every unvisited pixel with the GP (gp.py) instead of linear interpolation.
Compared at equal total dose with the low-dwell raster (every pixel, short dwell, PCA8):
  carbon-map error  NRMSE of the carbon K-edge map          (as focus_sweep.py)
  spectrum error    relative L2 of the whole cube           (as evaluate.py)

    python src/adaptive_dose/sparse_fill.py [cubes=945,964,1385] [doses=2,5,10] [seeds=5] [arms=random,ucb]
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.interpolate import griddata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import edge_signal      # noqa: E402
import evaluate         # noqa: E402
import focus_sweep      # noqa: E402
import gp               # noqa: E402
import pca8             # noqa: E402
import pca8_full        # noqa: E402
import raster_lowdwell  # noqa: E402
import replay           # noqa: E402

NAME = "sparse_random"
OUT = HERE.parents[1] / "results" / "sparse_fill"


# ---------------------------------------------------------------------------------------------- acquisition
def acquire(rp):
    """One random pixel in each cell of a jittered grid, every visit at the cap."""
    n = max(12, int(rp.budget / rp.cap))
    side = np.sqrt(rp.npix / n)
    picks = []
    for y0 in np.arange(0, rp.ny, side):
        for x0 in np.arange(0, rp.nx, side):
            y = min(rp.ny - 1, int(y0 + rp.rng.random() * side))
            x = min(rp.nx - 1, int(x0 + rp.rng.random() * side))
            picks.append(y * rp.nx + x)
    picks = np.unique(picks)
    if len(picks) > n:
        picks = rp.rng.choice(picks, n, replace=False)
    add = np.zeros(rp.npix)
    add[picks] = rp.cap
    rp.acquire(add)
    return {"adaptive_share": 0.0}


# ---------------------------------------------------------------------------------------------- the fill step
def _linear(xy, idx, values):
    """Linear interpolation, nearest outside the hull: what evaluate.py does."""
    full = griddata(xy[idx], values, xy, method="linear")
    bad = np.isnan(full) if full.ndim == 1 else np.isnan(full[:, 0])
    full[bad] = griddata(xy[idx], values, xy[bad], method="nearest")
    return full


def carbon_map(rp, how):
    """Carbon map over every pixel from the visited ones. how: "linear" or "gp"."""
    idx, rates = rp.sampled()
    clean, _ = pca8.denoise(rates, rp.fraction[idx], rp.energy)
    edge = edge_signal.net_edge(clean, rp.energy)
    xy = gp.grid(rp.ny, rp.nx)
    if how == "gp":
        return gp.fit_predict(xy[idx], edge, xy, want_std=False)[0]
    return _linear(xy, idx, edge)


def spectra(rp, how):
    """Denoised spectra over every pixel from the visited ones. how: "linear" or "gp"."""
    idx, rates = rp.sampled()
    clean = pca8_full.denoise(rates)
    xy = gp.grid(rp.ny, rp.nx)
    if how == "gp":
        return gp.fit_predict_multi(xy[idx], clean, xy)[0]
    return _linear(xy, idx, clean)


def errors(rp, how):
    """-> (carbon-map error, spectrum error) with unvisited pixels filled by `how`."""
    ref = edge_signal.net_edge(rp.reference, rp.energy)
    lo, hi = np.percentile(ref, [1, 99])
    cmap = float(np.sqrt(np.mean((carbon_map(rp, how) - ref) ** 2)) / max(hi - lo, 1e-9))
    spec = float(np.linalg.norm(spectra(rp, how) - rp.reference) / np.linalg.norm(rp.reference))
    return cmap, spec


# ---------------------------------------------------------------------------------------------- experiment
def one(task):
    """All arms for one (cube, dose, read noise, seed)."""
    cube, dose, read, seed, arms = task
    replay.READ_NOISE_E = read
    rows = []
    rp = focus_sweep.make("replay", cube, dose, seed)
    raster_lowdwell.acquire(rp)
    rows.append(("raster low dwell", "every pixel", focus_sweep.carbon_map(rp, True)[0], evaluate.score(rp, True)[0]))
    methods = [("sparse random", sys.modules[__name__])]
    if "ucb" in arms:
        import gp_ucb
        methods.append(("GP-UCB", gp_ucb))
    for label, module in methods:
        rp = focus_sweep.make("replay", cube, dose, seed)
        module.acquire(rp)
        for how in ("linear", "gp"):
            rows.append((label, how + " fill") + errors(rp, how))
    return cube, dose, read, seed, rows


def main():
    opts = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    cubes = opts.get("cubes", "945,964,1385").split(",")
    doses = [float(d) / 100 for d in opts.get("doses", "2,5,10").split(",")]
    seeds = int(opts.get("seeds", 5))
    arms = opts.get("arms", "random").split(",")
    tasks = [(c, d, r, s, arms) for c in cubes for d in doses for r in (0.0, 3.0) for s in range(seeds)]
    OUT.mkdir(parents=True, exist_ok=True)
    t0, results = time.time(), {}
    with ProcessPoolExecutor() as pool:
        for cube, dose, read, seed, rows in pool.map(one, tasks):
            for method, fill, cmap, spec in rows:
                results.setdefault((cube, round(100 * dose, 1), read, method, fill), []).append((cmap, spec))
            if seed == seeds - 1:
                print("%s %.0f%% read %.0f done, %.0f s" % (cube, 100 * dose, read, time.time() - t0), flush=True)
    table = [{"cube": k[0], "dose_pct": k[1], "read": k[2], "method": k[3], "fill": k[4],
              "cmap_runs": [v[0] for v in vals], "spec_runs": [v[1] for v in vals]} for k, vals in results.items()]
    (OUT / "results.json").write_text(json.dumps(table, indent=1))
    summary(table)
    plot(table=table)


def summary(table):
    lines = ["| cube | dose % | read noise | method | fill | carbon-map error % | spectrum error % |", "|---|---|---|---|---|---|---|"]
    for r in sorted(table, key=lambda r: (r["cube"], r["dose_pct"], r["read"], r["method"], r["fill"])):
        lines.append("| %s | %.0f | %s | %s | %s | %.1f | %.1f |" % (
            r["cube"], r["dose_pct"], "3 e-" if r["read"] else "none", r["method"], r["fill"],
            100 * np.mean(r["cmap_runs"]), 100 * np.mean(r["spec_runs"])))
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def plot(cube="945", table=None):
    """What the sparse scan collects and how each fill rebuilds the carbon map (10 % dose, no read noise), and,
    if a results table is given, error against dose."""
    import demo
    import matplotlib.pyplot as plt
    replay.READ_NOISE_E = 0.0
    rp = focus_sweep.make("replay", cube, 0.10, 0)
    acquire(rp)
    ref = edge_signal.net_edge(rp.reference, rp.energy).reshape(rp.ny, rp.nx)
    seen = np.where(rp.fraction.reshape(rp.ny, rp.nx) > 0, np.nan, 1.0)
    demo.images("sparse_fill_" + cube, [("true carbon map", ref), ("visited pixels (blank = visited)", seen),
                                        ("linear fill", carbon_map(rp, "linear").reshape(rp.ny, rp.nx)),
                                        ("GP fill", carbon_map(rp, "gp").reshape(rp.ny, rp.nx))],
                "Sparse scan, cube %s, 10 %% dose" % cube)
    if table:
        out_cubes = sorted({r["cube"] for r in table})
        fig, ax = plt.subplots(2, len(out_cubes), figsize=(5 * len(out_cubes), 7.5), layout="constrained", squeeze=False)
        for col, c in enumerate(out_cubes):
            for row, read in enumerate((0.0, 3.0)):
                a = ax[row][col]
                for method, fill in sorted({(r["method"], r["fill"]) for r in table}):
                    rows = sorted((r for r in table if (r["cube"], r["read"], r["method"], r["fill"]) == (c, read, method, fill)),
                                  key=lambda r: r["dose_pct"])
                    a.plot([r["dose_pct"] for r in rows], [100 * np.mean(r["cmap_runs"]) for r in rows], marker="o",
                           label="%s, %s" % (method, fill))
                a.set_xscale("log")
                a.set_yscale("log")
                a.set_title("cube %s, %s" % (c, "3 e- read noise" if read else "no read noise"), fontsize=10)
                a.set_xlabel("dose, % of recorded dwell")
                a.set_ylabel("carbon-map error, %")
        ax[0][0].legend(frameon=False, fontsize=8)
        demo.save(fig, "sparse_fill_curves", OUT)


if __name__ == "__main__":
    if any("=" in a for a in sys.argv[1:]) or len(sys.argv) == 1:
        main()
    else:
        plot(sys.argv[1])
