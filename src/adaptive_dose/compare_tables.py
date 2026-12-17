"""Per-sample tables and plots: low-dwell raster, scout, multi-pass, and the sparse scan with GP fill (random pixels, GP-UCB).

Raster, scout and multi-pass: the 20-run sweeps (results/repeats20_*: 1 % and 10 %, results/repeats20mid_*: 2-9 %).
Sparse scans: results/sparse_fill/results.json (10 seeds). Replay twin only; the sparse scans were not run on the damage twin.
  Case A  carbon-map error, carbon-map steering        Case B  spectrum error, full-spectrum steering   (both PCA8)

    python src/adaptive_dose/compare_tables.py   -> results/sparse_fill/comparison_tables.md and two figures
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "results"
OUT = ROOT / "sparse_fill"
CUBES = ["936", "945", "964", "1385", "1422"]
DOSES = [1, 2, 3, 5, 7, 10]
METHODS = ["raster", "scout", "multi-pass", "sparse + GP fill", "GP-UCB + GP fill"]
STYLE = [("#257de0", "o"), ("#f47230", "s"), ("#00b894", "^"), ("#8a5cf5", "D"), ("#ee7fac", "v")]
T95 = {20: 2.093, 10: 2.262}          # t value for a 95 % interval with 20 or 10 runs


def sweep(steering):
    rows = {}
    for folder in (sorted(ROOT.glob("repeats20mid_*"))[-1], sorted(ROOT.glob("repeats20_*"))[-1]):
        for f in (folder / steering).glob("replay_*.json"):
            for r in json.loads(f.read_text()):
                rows[int(r["read"]), r["cube"], r["arm"], round(100 * r["dwell"])] = r
    return rows


def collect():
    """{(case, read): (label, {(cube, dose): [runs in % for each method]})}"""
    sparse = {(r["cube"], r["read"], r["method"], int(r["dose_pct"])): r
              for r in json.loads((OUT / "results.json").read_text()) if r["fill"] == "gp fill"}
    out = {}
    for case, steering, key, skey, label in (("A", "carbon", "runs_cmap_pca", "cmap_runs", "carbon-map error, carbon-map steering"),
                                             ("B", "spectrum", "runs_spec_pca", "spec_runs", "spectrum error, full-spectrum steering")):
        data = sweep(steering)
        for read in (0, 3):
            cells = {}
            for cube in CUBES:
                for dose in DOSES:
                    v = [100 * np.array(data[read, cube, arm, dose][key]) for arm in
                         ("raster_lowdwell", "scout_refine", "multipass_halving")]
                    v += [100 * np.array(sparse[cube, float(read), m, dose][skey]) for m in ("sparse random", "GP-UCB")]
                    cells[cube, dose] = v
            out[case, read] = (label, cells)
    return out


def markdown(out, doses):
    lines = []
    for (case, read), (label, cells) in out.items():
        lines += ["", "### Case %s: %s, %s" % (case, label, "3 e- read noise" if read else "no read noise"), "",
                  "| cube | dose % | " + " | ".join(METHODS) + " |", "|---|---|" + "---|" * len(METHODS)]
        for cube in CUBES:
            for dose in doses:
                v = [x.mean() for x in cells[cube, dose]]
                best = int(np.argmin(v))
                lines.append("| %s | %d | %s |" % (cube, dose, " | ".join(("**%.1f**" if i == best else "%.1f") % x for i, x in enumerate(v))))
    return "\n".join(lines) + "\n"


def wins(out):
    lines = ["", "### Cells won (best of 5 methods; 5 cubes x 6 doses = 30 cells per table)", "",
             "| case | read noise | " + " | ".join(METHODS) + " |", "|---|---|" + "---|" * len(METHODS)]
    for (case, read), (_, cells) in out.items():
        count = np.bincount([int(np.argmin([x.mean() for x in v])) for v in cells.values()], minlength=len(METHODS))
        lines.append("| %s | %s | %s |" % (case, "3 e-" if read else "none", " | ".join(str(c) for c in count)))
    return "\n".join(lines) + "\n"


def plot(out=None):
    """One figure per case: error against dose, a panel per cube, top row no read noise, bottom row 3 e-. Points are
    means with 95 % intervals (raster, scout, multi-pass: 20 runs; sparse scans: 10)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter
    out = out or collect()
    for case, name in (("A", "A_carbon_map_vs_sparse"), ("B", "B_spectrum_vs_sparse")):
        label = out[case, 0][0]
        fig, ax = plt.subplots(2, len(CUBES), figsize=(18, 7.5), layout="constrained", sharex=True, sharey="col")
        for row, read in enumerate((0, 3)):
            cells = out[case, read][1]
            for col, cube in enumerate(CUBES):
                a = ax[row][col]
                for m, (method, (color, marker)) in enumerate(zip(METHODS, STYLE)):
                    runs = [cells[cube, d][m] for d in DOSES]
                    a.errorbar(DOSES, [x.mean() for x in runs],
                               yerr=[T95[len(x)] * x.std(ddof=1) / np.sqrt(len(x)) for x in runs], color=color, marker=marker,
                               lw=1.8, ms=4, capsize=2, label=method)
                a.set_title("cube %s, %s" % (cube, "3 e- read noise" if read else "no read noise"), fontsize=10)
                a.set_xscale("log")
                a.set_yscale("log")
                a.set_xticks([1, 2, 3, 5, 10], ["1", "2", "3", "5", "10"])
                a.xaxis.set_minor_formatter(NullFormatter())
                a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v))
                a.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: "%g" % v if ("%e" % v)[0] in "235" else ""))
                a.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax[0][0].legend(frameon=False, fontsize=9)
        fig.supxlabel("dose: mean dwell per pixel, % of the recorded dwell", fontsize=10)
        fig.supylabel("average error, % (lower is better)", fontsize=10)
        fig.suptitle("Sparse scan + GP fill against raster, scout and multi-pass: %s" % label, fontsize=12)
        fig.savefig(OUT / (name + ".png"), dpi=100)
        plt.close(fig)
        print(OUT / (name + ".png"))


def main():
    out = collect()
    text = "# Sparse scan + GP fill against raster, scout and multi-pass (replay twin)\n" + wins(out) + markdown(out, DOSES)
    (OUT / "comparison_tables.md").write_text(text)
    print(wins(out))
    plot(out)


if __name__ == "__main__":
    main()
