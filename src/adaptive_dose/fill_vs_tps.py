"""Our GP fill against Moha's thin-plate-spline fill, on identical sparse scans.

Moha's sparse arm (scripts/compare_non_raster_scans.py, branch moha/pace-sei-final-research) interpolates the visited
spectra with scipy RBFInterpolator(kernel="thin_plate_spline", smoothing=1e-6) on coordinates scaled by the image
width and height, then clips negatives. Reproduced here exactly, on the same visited pixels our sparse_fill.py scans.

Fills compared (every unvisited pixel is filled; visited ones are kept as measured or denoised):
  linear + PCA8   what evaluate.py does              TPS raw      Moha's, raw spectra, width/height scaling
  TPS raw, iso    same, plain pixel coordinates      TPS + PCA8   TPS after PCA8 denoising of the visited spectra
  GP + PCA8       our GP (gp.py), also gives an uncertainty per pixel
plus low-dwell raster + PCA8 at the same dose. Scores: spectrum error (relative L2, whole cube) and carbon-map error
(NRMSE of the carbon K-edge map of the filled spectra). For the GP's uncertainty: does it point at where the fill is
wrong? (Spearman correlation with the per-pixel error, and the share of the worst 10 % of unvisited pixels that fall
in its most uncertain 20 %; chance is 20 %.)

    python src/adaptive_dose/fill_vs_tps.py [cubes=...] [doses=1,2,3,5,7,10] [seeds=10]
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import edge_signal      # noqa: E402
import focus_sweep      # noqa: E402
import gp               # noqa: E402
import pca8_full        # noqa: E402
import raster_lowdwell  # noqa: E402
import replay           # noqa: E402
import sparse_fill      # noqa: E402

OUT = HERE.parents[1] / "results" / "fill_vs_tps"
FILLS = ["linear + PCA8", "TPS raw (Moha)", "TPS raw, pixel coords", "TPS + PCA8", "GP + PCA8 (ours)"]


def tps(xy_known, values, xy_all, shape, scaled):
    """Moha's fill. xy are (row, col); his points are (x / (nx - 1), y / (ny - 1))."""
    ny, nx = shape
    if scaled:
        point = lambda a: np.column_stack([a[:, 1] / max(nx - 1, 1), a[:, 0] / max(ny - 1, 1)])
    else:
        point = lambda a: a[:, ::-1]
    full = RBFInterpolator(point(xy_known), values, kernel="thin_plate_spline", smoothing=1e-6)(point(xy_all))
    return np.clip(full, 0.0, None)


def all_fills(rp):
    """-> {name: (npix, ne) spectra}, GP uncertainty (npix,)."""
    idx, rates = rp.sampled()
    xy = gp.grid(rp.ny, rp.nx)
    clean = pca8_full.denoise(rates)
    shape = (rp.ny, rp.nx)
    gp_mean, gp_std, _ = gp.fit_predict_multi(xy[idx], clean, xy)
    return {"linear + PCA8": sparse_fill._linear(xy, idx, clean),
            "TPS raw (Moha)": tps(xy[idx], rates, xy, shape, True),
            "TPS raw, pixel coords": tps(xy[idx], rates, xy, shape, False),
            "TPS + PCA8": tps(xy[idx], clean, xy, shape, True),
            "GP + PCA8 (ours)": gp_mean}, gp_std


def errors(rp, full):
    ref = edge_signal.net_edge(rp.reference, rp.energy)
    lo, hi = np.percentile(ref, [1, 99])
    cmap = float(np.sqrt(np.mean((edge_signal.net_edge(full, rp.energy) - ref) ** 2)) / max(hi - lo, 1e-9))
    return cmap, float(np.linalg.norm(full - rp.reference) / np.linalg.norm(rp.reference))


def one(task):
    cube, dose, read, seed = task
    replay.READ_NOISE_E = read
    rp = focus_sweep.make("replay", cube, dose, seed)
    raster_lowdwell.acquire(rp)
    rows = {"raster low dwell + PCA8": errors(rp, pca8_full.denoise(rp.sampled()[1]))}
    rp = focus_sweep.make("replay", cube, dose, seed)
    sparse_fill.acquire(rp)
    fills, std = all_fills(rp)
    for name, full in fills.items():
        rows[name] = errors(rp, full)
    hole = rp.fraction == 0
    err = np.linalg.norm(fills["GP + PCA8 (ours)"] - rp.reference, axis=1)[hole]
    s = std[hole]
    worst = err >= np.percentile(err, 90)
    unc = {"spearman": float(spearmanr(s, err)[0]), "top20_catches_worst10": float(np.mean(s[worst] >= np.percentile(s, 80)))}
    return cube, dose, read, seed, rows, unc


def main():
    opts = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    cubes = opts.get("cubes", "936,945,964,1385,1422").split(",")
    doses = [float(d) / 100 for d in opts.get("doses", "1,2,3,5,7,10").split(",")]
    seeds = int(opts.get("seeds", 10))
    tasks = [(c, d, r, s) for c in cubes for d in doses for r in (0.0, 3.0) for s in range(seeds)]
    OUT.mkdir(parents=True, exist_ok=True)
    t0, acc, unc = time.time(), {}, {}
    with ProcessPoolExecutor() as pool:
        for cube, dose, read, seed, rows, u in pool.map(one, tasks):
            for name, (cmap, spec) in rows.items():
                acc.setdefault((cube, round(100 * dose, 1), read, name), []).append((cmap, spec))
            unc.setdefault((cube, round(100 * dose, 1), read), []).append(u)
            if seed == seeds - 1:
                print("%s %.0f%% read %.0f done, %.0f s" % (cube, 100 * dose, read, time.time() - t0), flush=True)
    table = [{"cube": k[0], "dose_pct": k[1], "read": k[2], "fill": k[3], "cmap_runs": [v[0] for v in vals],
              "spec_runs": [v[1] for v in vals]} for k, vals in acc.items()]
    uncertainty = [{"cube": k[0], "dose_pct": k[1], "read": k[2], "spearman": [u["spearman"] for u in v],
                    "top20_catches_worst10": [u["top20_catches_worst10"] for u in v]} for k, v in unc.items()]
    (OUT / "results.json").write_text(json.dumps({"errors": table, "uncertainty": uncertainty}, indent=1))
    summary(table, uncertainty)
    plot(table, uncertainty)


def summary(table, uncertainty):
    names = ["raster low dwell + PCA8"] + FILLS
    lines = []
    for key, label in (("spec_runs", "spectrum error %"), ("cmap_runs", "carbon-map error %")):
        lines += ["", "### " + label + " (mean of seeds)", "", "| cube | dose % | read noise | " + " | ".join(names) + " |",
                  "|---|---|---|" + "---|" * len(names)]
        for cube, dose, read in sorted({(r["cube"], r["dose_pct"], r["read"]) for r in table}):
            vals = {r["fill"]: 100 * np.mean(r[key]) for r in table if (r["cube"], r["dose_pct"], r["read"]) == (cube, dose, read)}
            lines.append("| %s | %.0f | %s | %s |" % (cube, dose, "3 e-" if read else "none", " | ".join("%.1f" % vals[n] for n in names)))
    lines += ["", "### GP uncertainty vs error on unvisited pixels (mean over cubes, doses, seeds)", "",
              "| read noise | Spearman(uncertainty, error) | worst-10% pixels inside most-uncertain 20% (chance 20%) |", "|---|---|---|"]
    for read in (0.0, 3.0):
        rows = [u for u in uncertainty if u["read"] == read]
        lines.append("| %s | %.2f | %.0f%% |" % ("3 e-" if read else "none", np.mean([np.mean(u["spearman"]) for u in rows]),
                                                 100 * np.mean([np.mean(u["top20_catches_worst10"]) for u in rows])))
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def plot(table=None, uncertainty=None):
    """Spectrum error against dose for every fill, one panel per cube, rows = read noise."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import demo
    if table is None:
        data = json.loads((OUT / "results.json").read_text())
        table = data["errors"]
    cubes = sorted({r["cube"] for r in table})
    fig, ax = plt.subplots(2, len(cubes), figsize=(4.2 * len(cubes), 7.5), layout="constrained", squeeze=False, sharex=True)
    style = {"raster low dwell + PCA8": ("#257de0", "o"), "linear + PCA8": ("#999999", "s"), "TPS raw (Moha)": ("#f47230", "^"),
             "TPS raw, pixel coords": ("#f2a600", "v"), "TPS + PCA8": ("#8a5cf5", "D"), "GP + PCA8 (ours)": ("#00b894", "P")}
    for col, c in enumerate(cubes):
        for row, read in enumerate((0.0, 3.0)):
            a = ax[row][col]
            for name, (color, marker) in style.items():
                rows = sorted((r for r in table if (r["cube"], r["read"], r["fill"]) == (c, read, name)), key=lambda r: r["dose_pct"])
                a.plot([r["dose_pct"] for r in rows], [100 * np.mean(r["spec_runs"]) for r in rows], color=color, marker=marker,
                       ms=4, lw=1.5, label=name)
            a.set_xscale("log")
            a.set_yscale("log")
            a.set_title("cube %s, %s" % (c, "3 e- read noise" if read else "no read noise"), fontsize=10)
            a.set_xlabel("dose, % of recorded dwell")
            a.set_ylabel("spectrum error, %")
    ax[0][0].legend(frameon=False, fontsize=7)
    demo.save(fig, "fill_vs_tps_spectrum", OUT)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "plot":
        plot()
    else:
        main()
