"""Reconstructions from the low-dose test: low-dwell raster vs multi-pass, without and with detector read noise.
Same replay, seed 0, carbon steering and PCA8 as low_budget.py.

    python src/adaptive_dose/show_recon.py [cube ...]        default 945 1385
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
import evaluate                # noqa: E402
import multipass               # noqa: E402
import raster_lowdwell         # noqa: E402

OUT = HERE.parent.parent / "results" / "reconstructions"
BUDGETS = (0.01, 0.10)
CASES = [("Raster", raster_lowdwell, 0.0), ("Multi-pass", multipass, 0.0),
         ("Raster", raster_lowdwell, 3.0), ("Multi-pass", multipass, 3.0)]
NOISE = {0.0: "no read noise", 3.0: "3 e- read noise"}
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9})

for cube in sys.argv[1:] or ["945", "1385"]:
    recs = {}
    for dwell in BUDGETS:
        for name, arm, read in CASES:
            replay.READ_NOISE_E = read
            rp = replay.Replay(cube, 0.5, 0.5, seed=0)
            rp = replay.Replay(cube, 0.5, dwell / rp.cap, seed=0)
            arm.acquire(rp)
            recs[dwell, name, read] = (evaluate.reconstruct(rp, True), evaluate.score(rp, True)[0])
    e, ref = rp.energy, rp.reference
    band = (e >= 283) & (e <= 315)
    image = lambda s: s[:, band].sum(1).reshape(rp.ny, rp.nx)
    lo, hi = np.percentile(image(ref), [1, 99])

    fig, ax = plt.subplots(2, 5, figsize=(15, 6.4), layout="constrained")
    for row, dwell in enumerate(BUDGETS):
        im = ax[row][0].imshow(image(ref), vmin=lo, vmax=hi)
        ax[row][0].set_title("Reference (held back)")
        ax[row][0].set_ylabel("%g%% dose budget" % (100 * dwell), fontsize=11)
        for col, (name, _, read) in enumerate(CASES, 1):
            rec, err = recs[dwell, name, read]
            ax[row][col].imshow(image(rec), vmin=lo, vmax=hi)
            ax[row][col].set_title("%s, %s\nspectrum error %.3f" % (name, NOISE[read], err))
        for a in ax[row]:
            a.set_xticks([])
            a.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.015, label="electrons at 283-315 eV per full dwell")
    fig.suptitle("Cube %s: reconstructed intensity at 283-315 eV (PCA8)" % cube, fontsize=12)
    fig.savefig(OUT / ("images_%s.png" % cube), dpi=120)
    plt.close(fig)

    pixel = int(np.argsort(ref[:, band].sum(1))[int(0.75 * rp.npix)])     # a fairly bright, not extreme, pixel
    view = (e >= 250) & (e <= 330)
    fig, ax = plt.subplots(2, 2, figsize=(13, 7.5), layout="constrained", sharex=True, sharey=True)
    for row, dwell in enumerate(BUDGETS):
        for col, read in enumerate((0.0, 3.0)):
            a = ax[row][col]
            a.plot(e[view], ref[pixel, view], color="#999999", lw=1, label="reference (held back)")
            for name, color in (("Raster", "#257de0"), ("Multi-pass", "#f47230")):
                a.plot(e[view], recs[dwell, name, read][0][pixel, view], color=color, lw=1.5, label=name)
            a.set_title("%g%% dose, %s" % (100 * dwell, NOISE[read]), loc="left")
            a.spines[["top", "right"]].set_visible(False)
    ax[0][0].legend(frameon=False)
    fig.supxlabel("Energy loss (eV)")
    fig.supylabel("Electrons per channel per full dwell")
    fig.suptitle("Cube %s: reconstructed spectrum of one pixel around the carbon edge (PCA8)" % cube, fontsize=12)
    fig.savefig(OUT / ("spectra_%s.png" % cube), dpi=120)
    plt.close(fig)
    print(OUT / ("images_%s.png" % cube))
    print(OUT / ("spectra_%s.png" % cube))
