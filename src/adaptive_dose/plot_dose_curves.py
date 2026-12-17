"""Average error against dose for each method, one figure per case and data set.
  A: carbon-map error, carbon-map steering      B: spectrum error, full-spectrum steering   (both PCA8)
Every point is the mean of 20 runs with its 95 % interval: 1 % and 10 % from results/repeats20_*, 2-9 % from
results/repeats20mid_*.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, NullFormatter

RESULTS = Path(__file__).resolve().parents[2] / "results"
OUT = RESULTS / "dose_curves"
TWENTY = sorted(RESULTS.glob("repeats20_*"))[-1]
MID = sorted(RESULTS.glob("repeats20mid_*"))[-1]
CASES = [("A_carbon_map", "Carbon-map error, carbon-map steering", "runs_cmap_pca", "carbon"),
         ("B_spectrum", "Spectrum error, full-spectrum steering", "runs_spec_pca", "spectrum")]
CUBES = {"replay": ["936", "945", "964", "1385", "1422"], "damage": ["945", "964", "964-starved", "1385", "1422"]}
ARMS = [("raster_lowdwell", "Raster", "#257de0", "o"), ("scout_refine", "Scout", "#f47230", "s"),
        ("multipass_halving", "Multi-pass", "#00b894", "^")]
MUTED, GRID = "#666666", "#e6e6e6"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False})


def load(folder):
    return {(r["twin"], int(r["read"]), r["cube"], r["arm"], round(100 * r["dwell"], 1)): r
            for f in folder.glob("*.json") for r in json.loads(f.read_text())}


for tag, title, runs_key, steering in CASES:
    data = {**load(MID / steering), **load(TWENTY / steering)}
    for twin in CUBES:
        fig, ax = plt.subplots(2, 5, figsize=(18, 7.5), layout="constrained", sharex=True, sharey="col")
        for row, read in enumerate((0, 3)):
            for col, cube in enumerate(CUBES[twin]):
                a = ax[row][col]
                for arm, label, color, marker in ARMS:
                    doses = list(range(1, 11))
                    runs = [100 * np.array(data[twin, read, cube, arm, d][runs_key]) for d in doses]
                    assert all(len(x) == 20 for x in runs)
                    a.errorbar(doses, [x.mean() for x in runs],
                               yerr=[2.093 * x.std(ddof=1) / np.sqrt(len(x)) for x in runs], color=color,
                               marker=marker, lw=1.8, ms=4, capsize=2, label=label)
                a.set_title("cube %s, %s" % (cube, "3 e- read noise" if read else "no read noise"), fontsize=10)
                a.set_xscale("log")
                a.set_yscale("log")
                a.set_xticks([1, 2, 3, 5, 10], ["1", "2", "3", "5", "10"])
                a.xaxis.set_minor_formatter(NullFormatter())
                a.tick_params(which="minor", axis="x", length=0)
                a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v))
                a.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: "%g" % v if ("%e" % v)[0] in "235" else ""))
                a.grid(axis="y", color=GRID, lw=0.8)
        ax[0][0].legend(frameon=False, fontsize=10)
        fig.supxlabel("dose: mean dwell per pixel, % of the recorded dwell", fontsize=10, color=MUTED)
        fig.supylabel("average error, % (lower is better)", fontsize=10, color=MUTED)
        fig.suptitle("%s%s" % (title, ", damage twin" if twin == "damage" else ""), fontsize=12)
        path = OUT / ("%s_%s.png" % (tag, twin))
        fig.savefig(path, dpi=100)
        plt.close(fig)
        print(path)
