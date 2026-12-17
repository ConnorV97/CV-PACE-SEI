"""One pixel's spectrum, raster vs multi-pass (full-spectrum steering, PCA8, seed 0), at 1 % and 10 % dose, without and
with read noise. A full-range figure and a carbon K-edge close-up per replay cube and damage scenario. The error in
each panel title is the 20-run average for the whole cube, from results/repeats20_*.
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import replay                  # noqa: E402
import evaluate                # noqa: E402
import focus_sweep             # noqa: E402
import multipass               # noqa: E402
import raster_lowdwell         # noqa: E402
import steer                   # noqa: E402

RESULTS = HERE.parent.parent / "results"
OUT = RESULTS / "final_spectra"
RUN = sorted(RESULTS.glob("repeats20_*"))[-1] / "spectrum"
CASES = [(name, arm, color, read) for read in (0.0, 3.0)
         for name, arm, color in (("Raster", raster_lowdwell, "#257de0"), ("Multi-pass", multipass, "#00b894"))]
NOISE = {0.0: "no read noise", 3.0: "3 e- read noise"}
DOSES = (0.01, 0.10)
SETS = [("replay", c) for c in ("936", "945", "964", "1385", "1422")] + \
       [("damage", c) for c in ("945", "964", "964-starved", "1385", "1422")]
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9})
steer.MODE = "spectrum"

for twin, cube in SETS:
    stats = {(int(r["read"]), r["arm"], round(100 * r["dwell"])): r["spec_pca"]
             for r in json.loads((RUN / ("%s_%s.json" % (twin, cube))).read_text())}
    panels = {}
    for dose in DOSES:
        for col, (name, arm, color, read) in enumerate(CASES):
            replay.READ_NOISE_E = read
            rp = focus_sweep.make(twin, cube, dose, 0)
            arm.acquire(rp)
            i = int(np.argsort(rp.reference.sum(1))[int(0.75 * rp.npix)])          # a fairly bright pixel
            mean = 100 * stats[int(read), arm.NAME, round(100 * dose)]
            panels[dose, col] = (rp.energy, rp.reference[i], evaluate.reconstruct(rp, True)[i], color,
                                 "%s, %g%% dose, %s\ncube error %.1f%% (20-run average)" % (name, 100 * dose,
                                                                                          NOISE[read], mean))
    label = ("Damage twin, cube %s" if twin == "damage" else "Cube %s") % cube
    for suffix, window in (("full", None), ("carbon_edge", (270, 320))):
        fig, ax = plt.subplots(2, 4, figsize=(17, 6.5), layout="constrained", sharex=True, sharey="row")
        for row, dose in enumerate(DOSES):
            for col in range(4):
                energy, ref, rec, color, title = panels[dose, col]
                keep = slice(None) if window is None else (energy >= window[0]) & (energy <= window[1])
                a = ax[row][col]
                a.plot(energy[keep], ref[keep], color="#999999", lw=1, label="reference")
                a.plot(energy[keep], rec[keep], color=color, lw=1.1, alpha=0.9, label="reconstructed")
                a.set_title(title)
                a.legend(frameon=False)
        fig.supxlabel("energy loss (eV)")
        fig.supylabel("electrons per channel per full dwell")
        fig.suptitle("%s: one pixel%s, full-spectrum steering, PCA8" % (label, ", carbon K edge" if window else ""),
                     fontsize=12)
        path = OUT / ("%s_%s_%s.png" % (twin, cube, suffix))
        fig.savefig(path, dpi=100)
        plt.close(fig)
        print(path, flush=True)
