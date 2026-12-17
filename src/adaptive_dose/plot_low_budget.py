"""Figures from the low_budget.py runs (all results/low_budget_* folders; newest wins).

    python src/adaptive_dose/plot_low_budget.py
"""
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

ROOT = Path(__file__).resolve().parents[2]
CUBES = ["936", "945", "964", "1385", "1422"]
ARMS = [("raster_lowdwell", "Raster", "#257de0", "o"), ("scout_refine", "Scout", "#f47230", "s"),
        ("multipass_halving", "Multi-pass", "#00b894", "^"), ("event_dwell", "Event dwell", "#f2a600", "D"),
        ("gp_ucb", "GP-UCB", "#ee7fac", "v")]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

data = {}        # (read noise, steer, cube, arm) -> {budget %: PCA8 spectrum error}
for folder in sorted((ROOT / "results").glob("low_budget_*"), key=lambda p: p.name):
    f = folder / "low_budget.json"
    if not f.exists():
        continue
    m = re.search(r"_read([\d.]+)$", folder.name)
    read = float(m.group(1)) if m else 0.0
    for r in json.loads(f.read_text()):
        data.setdefault((read, r["steer"], r["cube"], r["arm"]), {})[round(100 * r["dwell"], 2)] = r["spec"]

plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False})


def panels(title):
    fig, ax = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
    ax = ax.ravel()
    ax[5].axis("off")
    fig.suptitle(title, fontsize=11)
    fig.supxlabel("Dose budget: mean dwell per pixel, % of the recorded dwell (log scale)", fontsize=10, color=MUTED)
    for a, cube in zip(ax, CUBES):
        a.set_title("cube %s" % cube, loc="left", fontsize=10)
        a.set_xscale("log")
        a.set_xticks([1, 2, 3, 5, 7.5, 10], ["1", "2", "3", "5", "7.5", "10"])
        a.xaxis.set_minor_formatter(NullFormatter())
        a.tick_params(which="minor", length=0)
        a.grid(axis="y", color=GRID, lw=0.8)
    return fig, ax


def save(fig, ax, name):
    handles, labels = ax[0].get_legend_handles_labels()
    ax[5].legend(handles, labels, frameon=False, fontsize=10, loc="center")
    fig.savefig(ROOT / "results" / name, dpi=120)
    plt.close(fig)
    print(ROOT / "results" / name)


for read, label, name in ((0.0, "no detector read noise", "low_budget_error_no_read_noise.png"),
                          (3.0, "3 electrons read noise per channel per readout", "low_budget_error_read_noise.png")):
    fig, ax = panels("Spectrum error against dose budget, %s (PCA8, carbon steering)" % label)
    for a, cube in zip(ax, CUBES):
        for arm, legend, color, marker in ARMS:
            d = data[read, "carbon", cube, arm]
            x = sorted(d)
            a.plot(x, [d[v] for v in x], marker=marker, color=color, lw=2, ms=5, label=legend)
        a.set_yscale("log")
        a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v))
        a.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: "%g" % v if str(v).lstrip("0.")[:1] in "125" else ""))
        a.set_ylabel("spectrum error (lower is better)")
    save(fig, ax, name)

fig, ax = panels("Multi-pass compared with raster at each dose budget (PCA8)")
for a, cube in zip(ax, CUBES):
    for read, color, noise in ((0.0, "#257de0", "no read noise"), (3.0, "#f47230", "read noise")):
        for mode, style, steer in (("carbon", "-", "carbon steering"), ("spectrum", "--", "whole-spectrum steering")):
            multi = data[read, mode, cube, "multipass_halving"]
            raster = data[read, "carbon", cube, "raster_lowdwell"]
            x = sorted(multi)
            a.plot(x, [100 * (multi[v] / raster[v] - 1) for v in x], style, marker="o", ms=4, color=color, lw=2,
                   label="%s, %s" % (noise, steer))
    a.axhline(0, color=MUTED, lw=1)
    a.set_yscale("symlog", linthresh=1)
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v))
    a.set_ylabel("error vs raster, %  (above 0 = worse)")
save(fig, ax, "low_budget_multipass_vs_raster.png")

for read in (0.0, 3.0):
    print("\nread noise %g: spectrum error (carbon steering) at 1 / 2 / 3 / 5 / 7.5 / 10 %%" % read)
    for cube in CUBES:
        for arm, legend, _, _ in ARMS:
            d = data[read, "carbon", cube, arm]
            print("  %-4s %-12s %s" % (cube, legend, "  ".join("%.3f" % d[v] for v in (1, 2, 3, 5, 7.5, 10))))
