"""Carbon vs whole-spectrum steering: spectrum error of each adaptive arm relative to raster (PCA8, budget 0.5).

    python src/adaptive_dose/compare_steering.py        uses the newest finished result of each kind for each cube
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
CUBES = ["936", "945", "964", "1385", "1422"]
SMALL = [("scout_refine", "Scout"), ("multipass_halving", "Multi-pass"), ("event_dwell", "Event dwell")]
BIG = [("gp_ucb", "GP-UCB")]
STYLE = {"carbon": ("#257de0", "o", "carbon steering"), "spectrum": ("#f47230", "D", "whole-spectrum steering")}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

found = {}
for path in sorted((ROOT / "results").glob("adaptive_dose_*/diagnostics.json")):     # oldest first: newest wins
    d = json.loads(path.read_text())
    for r in d["rows"]:
        if "spec" in r and r["budget"] == 0.5 and r["cap_dc"] == 0.5:
            found[d["args"].get("steer", "carbon"), r["cube"], r["arm"]] = r["spec"]
missing = [(s, c) for s in STYLE for c in CUBES if (s, c, "raster_lowdwell") not in found]
if missing:
    raise SystemExit("not finished yet: %s" % missing)


def change(steer, cube, arm):
    return 100.0 * (found[steer, cube, arm] / found[steer, cube, "raster_lowdwell"] - 1.0)


plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False})
XLABEL = ("Change in spectrum error compared with raster (%)\n"
          "negative = less error than raster (better)     0 = same as raster     positive = more error (worse)")


def figure(arms, name, title, height):
    fig, a = plt.subplots(figsize=(9, height), layout="constrained")
    y, ticks = 0.0, []
    for cube in CUBES:
        for arm, label in arms:
            v = {s: change(s, cube, arm) for s in STYLE}
            a.plot([v["carbon"], v["spectrum"]], [y, y], color=GRID, lw=2, zorder=1)
            for s, (color, marker, legend) in STYLE.items():
                a.plot(v[s], y, marker, ms=8, color=color, mec="white", mew=1, label=legend if y == 0 else None, zorder=2)
            ticks.append((y, "cube %s  %s" % (cube, label) if len(arms) > 1 else "cube %s" % cube))
            y += 1
        y += 0.6 if len(arms) > 1 else 0
    a.axvline(0, color=MUTED, lw=1)
    a.set_yticks([t[0] for t in ticks], [t[1] for t in ticks])
    a.tick_params(length=0)
    a.invert_yaxis()
    a.grid(axis="x", color=GRID, lw=0.8)
    a.set_axisbelow(True)
    a.set_xlabel(XLABEL)
    fig.legend(frameon=False, fontsize=9, loc="outside lower center", ncols=2)
    fig.suptitle(title + "\nPCA8, cap 0.5 x critical, budget 0.5", fontsize=11)
    out = ROOT / "results" / name
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(out)


figure(SMALL, "steering_comparison_scout_multipass_event.png",
       "Carbon vs whole-spectrum steering: scout, multi-pass, event dwell", 7)
figure(BIG, "steering_comparison_gp_ucb.png", "Carbon vs whole-spectrum steering: GP-UCB (much larger errors)", 4)
for cube in CUBES:
    print(cube, "  ".join("%s %+.2f%% -> %+.2f%%" % (n, change("carbon", cube, a), change("spectrum", cube, a))
                          for a, n in SMALL + BIG))
