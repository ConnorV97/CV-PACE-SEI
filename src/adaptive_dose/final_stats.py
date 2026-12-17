"""Stats from the newest results/repeats20_* folder, one table set per case:
  A: carbon-map error with carbon-map steering      B: spectrum error with full-spectrum steering
Difference = method - raster on the same seed (paired), mean +/- 95 % interval. Writes final_stats.md.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUN = sorted((ROOT / "results").glob("repeats20_*"))[-1]
T95 = 2.093                                             # Student t, 19 degrees of freedom
CASES = [("A. Carbon-map error, carbon-map steering", "carbon", "runs_cmap"),
         ("B. Spectrum error, full-spectrum steering", "spectrum", "runs_spec")]
CUBES = {"replay": ["936", "945", "964", "1385", "1422"], "damage": ["945", "964", "964-starved", "1385", "1422"]}
ARMS = ["raster_lowdwell", "scout_refine", "multipass_halving"]

lines, count = [], {}
for title, steering, key in CASES:
    data = {}
    for f in (RUN / steering).glob("*.json"):
        for r in json.loads(f.read_text()):
            data[r["twin"], int(r["read"]), r["cube"], r["arm"], round(100 * r["dwell"])] = r
    lines.append("\n## " + title)
    suffixes = ["_pca", "_raw"] if key + "_raw" in next(iter(data.values())) else ["_pca"]
    for suffix in suffixes:
        for twin, cubes in CUBES.items():
            for dose in (1, 10):
                for read in (0, 3):
                    lines.append("\n**%s, %s, %d%% dose, %s** (error %%; difference from raster in points)\n" % (
                        twin, "PCA8" if suffix == "_pca" else "no PCA8", dose, "3 e- noise" if read else "no noise"))
                    lines.append("| Cube | Raster | Scout | Multi-pass | Scout - raster | Multi - raster |")
                    lines.append("|---|---|---|---|---|---|")
                    for cube in cubes:
                        x = [100 * np.array(data[twin, read, cube, a, dose][key + suffix]) for a in ARMS]
                        cells = []
                        for other in x[1:]:
                            d = other - x[0]
                            assert len(d) == 20, "T95 is for 20 runs"
                            half = T95 * d.std(ddof=1) / np.sqrt(len(d))
                            verdict = "same" if abs(d.mean()) <= half else ("better" if d.mean() < 0 else "worse")
                            count.setdefault((steering, suffix, twin, dose, read), []).append(verdict)
                            cells.append("%+.1f ± %.1f %s" % (d.mean(), half, verdict))
                        lines.append("| %s | %s | %s |" % (cube, " | ".join("%.1f" % v.mean() for v in x),
                                                          " | ".join(cells)))
(RUN / "final_stats.md").write_text("\n".join(lines), encoding="utf-8")
print(RUN / "final_stats.md")


def plot():
    """How many cube cases each adaptive method is better, the same or worse than raster (PCA8)."""
    import demo
    import matplotlib.pyplot as plt
    keys = [k for k in count if k[1] == "_pca"]
    fig, a = plt.subplots(figsize=(9, 6), layout="constrained")
    left = np.zeros(len(keys))
    for word, color in (("better", "#00b894"), ("same", "#cccccc"), ("worse", "#f47230")):
        n = np.array([count[k].count(word) for k in keys])
        a.barh(range(len(keys)), n, left=left, color=color, label=word)
        left += n
    a.set_yticks(range(len(keys)), ["%s steering, %s, %d%%, %s" % (k[0], k[2], k[3], "noise" if k[4] else "no noise") for k in keys])
    a.invert_yaxis()
    a.set_xlabel("comparisons with raster (cube x method)")
    a.legend(frameon=False)
    demo.save(fig, "final_stats", folder=RUN)


plot()
for k, v in count.items():
    print(k, {w: v.count(w) for w in ("better", "same", "worse")})
