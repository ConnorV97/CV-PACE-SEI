"""Carbon-map reconstructions: low-dwell raster vs multi-pass, without and with read noise (seed 0, carbon steering).

    python src/adaptive_dose/show_carbon.py [cube ...]
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import replay                  # noqa: E402
import edge_signal             # noqa: E402
import focus_sweep             # noqa: E402
import multipass               # noqa: E402
import raster_lowdwell         # noqa: E402

OUT = HERE.parent.parent / "results" / "reconstructions"
CASES = [("Raster", raster_lowdwell, 0.0), ("Multi-pass", multipass, 0.0),
         ("Raster", raster_lowdwell, 3.0), ("Multi-pass", multipass, 3.0)]
NOISE = {0.0: "no read noise", 3.0: "3 e- read noise"}
ROWS = [(0.01, True, "1% dose, PCA8"), (0.01, False, "1% dose, no PCA8"), (0.10, True, "10% dose, PCA8"), (0.10, False, "10% dose, no PCA8")]
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9})

for cube in sys.argv[1:] or ["936", "945", "964", "1385", "1422"]:
    fig, ax = plt.subplots(len(ROWS), 5, figsize=(15, 12), layout="constrained")
    for row, (dwell, use_pca, label) in enumerate(ROWS):
        for col, (name, arm, read) in enumerate(CASES, 1):
            replay.READ_NOISE_E = read
            rp = focus_sweep.make("replay", cube, dwell, 0)
            arm.acquire(rp)
            err, rec = focus_sweep.carbon_map(rp, use_pca)
            if col == 1:
                ref = edge_signal.net_edge(rp.reference, rp.energy).reshape(rp.ny, rp.nx)
                lo, hi = np.percentile(ref, [1, 99])
                im = ax[row][0].imshow(ref, vmin=lo, vmax=hi, cmap="viridis")
                ax[row][0].set_title("Reference (held back)")
                ax[row][0].set_ylabel(label, fontsize=11)
            ax[row][col].imshow(rec, vmin=lo, vmax=hi, cmap="viridis")
            ax[row][col].set_title("%s, %s\ncarbon-map error %.1f%%" % (name, NOISE[read], 100 * err))
        for a in ax[row]:
            a.set_xticks([])
            a.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.015, label="carbon K-edge signal (electrons per full dwell, background removed)")
    fig.suptitle("Cube %s: reconstructed carbon maps" % cube, fontsize=12)
    fig.savefig(OUT / ("carbon_map_%s.png" % cube), dpi=110)
    plt.close(fig)
    print(OUT / ("carbon_map_%s.png" % cube))
