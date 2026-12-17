"""Figures from damage_sweep.py (newest results/damage_sweep_* folder).

    python src/adaptive_dose/plot_damage.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

ROOT = Path(__file__).resolve().parents[2]
DONE = [f for f in sorted((ROOT / "results").glob("damage_sweep_*"))      # only runs where every scenario ended
        if len(list(f.glob("log_*.txt"))) == 5 and all("finished" in g.read_text() for g in f.glob("log_*.txt"))]
if not DONE:
    raise SystemExit("no finished results/damage_sweep_* folder; run damage_sweep.py first")
OUT = DONE[-1]
CUBES = ["945", "964", "964-starved", "1385", "1422"]
ARMS = [("raster_lowdwell", "Raster", "#257de0", "o"), ("scout_refine", "Scout", "#f47230", "s"),
        ("multipass_halving", "Multi-pass", "#00b894", "^"), ("event_dwell", "Event dwell", "#f2a600", "D"),
        ("gp_ucb", "GP-UCB", "#ee7fac", "v")]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
XLABEL = "Dose budget: mean dwell per pixel, % of one full dwell (log scale)"

data = {}
for f in OUT.glob("damage_*.json"):
    for r in json.loads(f.read_text()):
        data.setdefault((r["read"], r["steer"], r["cube"], r["arm"]), {})[round(100 * r["dwell"], 2)] = r

plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False})


def figure(title, name, key, ylabel, read, log=True, scale=1.0):
    fig, ax = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
    ax = ax.ravel()
    ax[5].axis("off")
    fig.suptitle(title, fontsize=11)
    fig.supxlabel(XLABEL, fontsize=10, color=MUTED)
    for a, cube in zip(ax, CUBES):
        for arm, legend, color, marker in ARMS:
            d = data[read, "carbon", cube, arm]
            x = sorted(d)
            a.plot(x, [scale * d[v][key] for v in x], marker=marker, color=color, lw=2, ms=5, label=legend)
        a.set_title("cube %s" % cube, loc="left", fontsize=10)
        a.set_xscale("log")
        a.set_xticks([1, 2, 3, 5, 7.5, 10], ["1", "2", "3", "5", "7.5", "10"])
        a.xaxis.set_minor_formatter(NullFormatter())
        a.tick_params(which="minor", length=0)
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_ylabel(ylabel)
        if log:
            a.set_yscale("log")
            a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v))
            a.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: "%g" % v if ("%e" % v)[0] in "25" else ""))
    handles, labels = ax[0].get_legend_handles_labels()
    ax[5].legend(handles, labels, frameon=False, fontsize=10, loc="center")
    fig.savefig(OUT / name, dpi=120)
    plt.close(fig)
    print(OUT / name)


for read, label, tag in ((0.0, "no read noise", "no_read_noise"), (3.0, "3 e- read noise per readout", "read_noise")):
    figure("Damage twin: spectrum error against the undamaged truth, %s (PCA8, carbon steering)" % label,
           "error_%s.png" % tag, "spec", "spectrum error (lower is better)", read)
for key, what, name in (("survive_mean", "average pixel", "signal_left_average.png"),
                        ("survive_worst", "worst-hit pixel", "signal_left_worst.png")):
    figure("Damage twin: organic (carbon) signal left after the scan, %s (no read noise, carbon steering)" % what,
           name, key, "signal left, % (higher is better)", 0.0, log=False, scale=100.0)

print("\nchange in spectrum error vs raster, %% (negative = better) at 1 / 2 / 5 / 10 %% budget")
for read in (0.0, 3.0):
    for mode in ("carbon", "spectrum"):
        for arm, legend, _, _ in ARMS[1:]:
            print("read %g %-8s %-12s " % (read, mode, legend) + " | ".join(
                "%s %s" % (c, " ".join("%+.1f" % (100 * (data[read, mode, c, arm][b]["spec"] /
                                                          data[read, "carbon", c, "raster_lowdwell"][b]["spec"] - 1))
                                        for b in (1, 2, 5, 10))) for c in CUBES))
print("\nabsolute error, raster, 1/2/5/10 %")
for read in (0.0, 3.0):
    print(read, " | ".join("%s %s" % (c, " ".join("%.4f" % data[read, "carbon", c, "raster_lowdwell"][b]["spec"]
                                                  for b in (1, 2, 5, 10))) for c in CUBES))
print("\nsignal left %% (mean / worst) at 10 %%, no read noise")
for c in CUBES:
    print(c, "  ".join("%s %.0f/%.0f" % (l, 100 * data[0.0, "carbon", c, a][10]["survive_mean"],
                                         100 * data[0.0, "carbon", c, a][10]["survive_worst"]) for a, l, _, _ in ARMS))
