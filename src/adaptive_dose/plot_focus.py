"""Carbon-map error figures from the newest results/focus_* folder (raster, scout, multi-pass)."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

ROOT = Path(__file__).resolve().parents[2]
SPECTRUM = "spectrum" in sys.argv[1:]              # python plot_focus.py [spectrum]
_found = [f for f in sorted((ROOT / "results").glob("focus_*")) if f.name.endswith("_spectrum") == SPECTRUM]
if not _found:
    raise SystemExit("no results/focus_* folder; run focus_sweep.py first")
OUT = _found[-1]
STEERING = "full-spectrum steering" if SPECTRUM else "carbon steering"
CUBES = {"replay": ["936", "945", "964", "1385", "1422"], "damage": ["945", "964", "964-starved", "1385", "1422"]}
ARMS = [("raster_lowdwell", "Raster", "#257de0", "o"), ("scout_refine", "Scout", "#f47230", "s"),
        ("multipass_halving", "Multi-pass", "#00b894", "^")]
MUTED, GRID = "#666666", "#e6e6e6"

data = {}
for f in OUT.glob("*.json"):
    for r in json.loads(f.read_text()):
        data.setdefault((r["twin"], r["read"], r["cube"], r["arm"]), {})[round(100 * r["dwell"], 2)] = r

plt.rcParams.update({"font.size": 9, "text.color": "#191919", "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False})

for twin, twin_label in (("replay", "Carbon-map error"), ("damage", "Damage twin, carbon-map error against the undamaged map")):
    for read, noise in ((0.0, "no read noise"), (3.0, "3 e- read noise")):
        fig, ax = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
        ax = ax.ravel()
        ax[5].axis("off")
        for a, cube in zip(ax, CUBES[twin]):
            for arm, label, color, marker in ARMS:
                d = data[twin, read, cube, arm]
                x = sorted(d)
                a.plot(x, [100 * d[v]["cmap_pca"] for v in x], "-", marker=marker, color=color, lw=2, ms=5,
                       label=label + ", PCA8")
                a.plot(x, [100 * d[v]["cmap_raw"] for v in x], "--", marker=marker, mfc="white", color=color, lw=1.5,
                       ms=5, label=label + ", no PCA8")
            a.set_title("cube %s" % cube, loc="left", fontsize=10)
            a.set_xscale("log")
            a.set_yscale("log")
            a.set_xticks([1, 2, 3, 5, 7.5, 10], ["1", "2", "3", "5", "7.5", "10"])
            a.xaxis.set_minor_formatter(NullFormatter())
            a.tick_params(which="minor", axis="x", length=0)
            a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v))
            a.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: "%g" % v if ("%e" % v)[0] in "25" else ""))
            a.grid(axis="y", color=GRID, lw=0.8)
            a.set_ylabel("carbon-map error, % (lower is better)")
        h, l = ax[0].get_legend_handles_labels()
        ax[5].legend(h, l, frameon=False, fontsize=10, loc="center")
        fig.suptitle("%s against dose budget, %s (%s)" % (twin_label, noise, STEERING), fontsize=11)
        fig.supxlabel("Dose budget: mean dwell per pixel, % of the recorded dwell (log scale)", fontsize=10, color=MUTED)
        name = "carbon_map_%s_%s.png" % (twin, ("read_noise" if read else "no_read_noise") + ("_spectrum_steering" if SPECTRUM else ""))
        fig.savefig(OUT / name, dpi=120)
        plt.close(fig)
        print(OUT / name)

for twin in CUBES:
    for b in (1, 10):
        for read in (0.0, 3.0):
            print("\n%s %g%% read %g: cube | carbon map raw / PCA8 for raster, scout, multi | spectrum PCA8" % (twin, b, read))
            for c in CUBES[twin]:
                r = [data[twin, read, c, a][b] for a, *_ in ARMS]
                print("  %-12s" % c, "  ".join("%.1f/%.1f" % (100 * x["cmap_raw"], 100 * x["cmap_pca"]) for x in r),
                      "| " + " ".join("%.2f" % (100 * x["spec_pca"]) for x in r))
r10 = data["damage", 0.0, "945", "multipass_halving"][10]
print("\nsignal left (mean/worst) 945 at 10%:", [(a, round(100 * data["damage", 0.0, "945", a][10]["survive_mean"]),
      round(100 * data["damage", 0.0, "945", a][10]["survive_worst"])) for a, *_ in ARMS])
