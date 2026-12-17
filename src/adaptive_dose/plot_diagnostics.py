"""One diagnostics figure from a run_compare.py result folder (default: the newest).

    python src/adaptive_dose/plot_diagnostics.py [results/adaptive_dose_<time>]
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
ARMS = [("raster_lowdwell", "Raster"), ("scout_refine", "Scout"), ("multipass_halving", "Multi-pass"),
        ("event_dwell", "Event dwell"), ("gp_ucb", "GP-UCB")]
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
BUDGET = 0.5

found = sorted((ROOT / "results").glob("adaptive_dose_*"))
if len(sys.argv) < 2 and not found:
    raise SystemExit("no results/adaptive_dose_* folder; run run_compare.py first")
out = Path(sys.argv[1]) if len(sys.argv) > 1 else found[-1]
d = json.loads((out / "diagnostics.json").read_text())
rows = {(r["cube"], r["arm"]): r for r in d["rows"] if r["budget"] == BUDGET and r["cap_dc"] == 0.5}
cubes = list(dict.fromkeys(c for c, _ in rows))

plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False})
fig, ax = plt.subplots(3, len(cubes), figsize=(4 * len(cubes), 9.5), layout="constrained")
ys = range(len(ARMS))
for j, cube in enumerate(cubes):
    a = ax[0][j]
    for y, (key, _) in zip(ys, ARMS):
        r = rows[cube, key]
        a.plot([r["spec_raw"], r["spec"]], [y, y], color=GRID, lw=2, zorder=1)
        a.plot(r["spec"], y, "o", ms=8, color=BLUE, label="with PCA8" if y == 0 else None, zorder=2)
        a.plot(r["spec_raw"], y, "o", ms=8, mfc="white", mec=BLUE, mew=2,
               label="without PCA8" if y == 0 else None, zorder=3)
    a.set_xlim(0, max(max(rows[cube, k]["spec"], rows[cube, k]["spec_raw"]) for k, _ in ARMS) * 1.12)
    a.set_title("cube %s: spectrum error (lower is better)" % cube, fontsize=10, loc="left")

    a = ax[1][j]
    steps = [s for s in d["multipass_by_pass"] if s["cube"] == cube]
    x = [100 * s["spent"] for s in steps]
    for key, color, name in (("spec", BLUE, "multi-pass"), ("raster_spec", ORANGE, "raster")):
        a.plot(x, [s[key] for s in steps], "-o", color=color, lw=2, ms=6, label=name)
    a.set_xticks(x, ["%.0f" % v for v in x])
    a.set_xlabel("dose spent, % of budget (one point per pass)")
    a.set_title("cube %s: error after each pass, PCA8" % cube, fontsize=10, loc="left")
    a.grid(axis="y", color=GRID, lw=0.8)

    a = ax[2][j]
    peak = [rows[cube, k]["max_dose_dc"] for k, _ in ARMS]
    a.barh(list(ys), peak, height=0.6, color=BLUE)
    for y, v in zip(ys, peak):
        a.text(v + 0.008, y, "%.2f" % v, va="center", fontsize=8, color=INK)
    a.set_xlim(0, 0.6)
    a.set_title("cube %s: peak pixel dose (x critical)" % cube, fontsize=10, loc="left")

    for r in (0, 2):
        ax[r][j].set_yticks(list(ys), [n for _, n in ARMS] if j == 0 else [""] * len(ARMS))
        ax[r][j].invert_yaxis()
        ax[r][j].tick_params(length=0)

ax[0][0].legend(frameon=False, fontsize=8, loc="lower left")
ax[1][0].legend(frameon=False, fontsize=8)
fig.suptitle("Steering on: %s. " % d["args"].get("steer", "carbon") + "Dose-capped adaptive schemes, per-pixel cap 0.5 x critical, budget 0.5 of cap\n"
             + "".join(" (cube %s's cap is limited to %.2f)" % (c, rows[c, "raster_lowdwell"]["effective_cap_dc"])
                       for c in cubes if rows[c, "raster_lowdwell"]["effective_cap_dc"] < 0.499), fontsize=11)
fig.savefig(out / "diagnostics.png", dpi=130)
print(out / "diagnostics.png")
