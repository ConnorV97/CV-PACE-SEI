"""Reconstructions for the two final cases, raster vs scout vs multi-pass (seed 0, replay):
  carbon_<cube>.png    carbon maps, scans steered by the carbon map
  spectrum_<cube>.png  283-315 eV intensity of the reconstructed spectra, scans steered by the full spectrum
  pixel_<cube>.png     one pixel's reconstructed spectrum, full-spectrum steering, 1 % and 10 %, with read noise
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
import evaluate                # noqa: E402
import focus_sweep             # noqa: E402
import multipass               # noqa: E402
import raster_lowdwell         # noqa: E402
import scout_refine            # noqa: E402
import steer                   # noqa: E402

OUT = HERE.parent.parent / "results" / "final_reconstructions"
ARMS = [("Raster", raster_lowdwell, "#257de0"), ("Scout", scout_refine, "#f47230"),
        ("Multi-pass", multipass, "#00b894")]
CASES = [(name, arm, color, read) for read in (0.0, 3.0) for name, arm, color in ARMS]
NOISE = {0.0: "no read noise", 3.0: "3 e- noise"}
ROWS = [(0.01, True), (0.01, False), (0.10, True), (0.10, False)]
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9})


def scan(cube, dwell, arm, read):
    replay.READ_NOISE_E = read
    rp = focus_sweep.make("replay", cube, dwell, 0)
    arm.acquire(rp)
    return rp


def figure(cube, kind):
    steer.MODE = kind
    fig, ax = plt.subplots(len(ROWS), 7, figsize=(19, 11), layout="constrained")
    for row, (dwell, use_pca) in enumerate(ROWS):
        for col, (name, arm, _, read) in enumerate(CASES, 1):
            rp = scan(cube, dwell, arm, read)
            if col == 1:
                if kind == "carbon":
                    ref = edge_signal.net_edge(rp.reference, rp.energy)
                else:
                    window = (rp.energy >= 283) & (rp.energy <= 315)
                    ref = rp.reference[:, window].sum(1)
                ref = ref.reshape(rp.ny, rp.nx)
                lo, hi = np.percentile(ref, [1, 99])
                im = ax[row][0].imshow(ref, vmin=lo, vmax=hi)
                ax[row][0].set_title("Reference")
                ax[row][0].set_ylabel("%g%% dose, %s" % (100 * dwell, "PCA8" if use_pca else "no PCA8"), fontsize=11)
            if kind == "carbon":
                err, rec = focus_sweep.carbon_map(rp, use_pca)
            else:
                err = evaluate.score(rp, use_pca)[0]
                rec = evaluate.reconstruct(rp, use_pca)[:, window].sum(1).reshape(rp.ny, rp.nx)
            ax[row][col].imshow(rec, vmin=lo, vmax=hi)
            ax[row][col].set_title("%s, %s\nerror %.1f%%" % (name, NOISE[read], 100 * err))
        for a in ax[row]:
            a.set_xticks([])
            a.set_yticks([])
    if kind == "carbon":
        fig.colorbar(im, ax=ax, fraction=0.012, label="carbon K-edge signal (electrons per full dwell)")
        fig.suptitle("Cube %s: carbon maps, carbon-map steering" % cube, fontsize=12)
    else:
        fig.colorbar(im, ax=ax, fraction=0.012, label="electrons at 283-315 eV per full dwell")
        fig.suptitle("Cube %s: intensity from reconstructed spectra, full-spectrum steering" % cube, fontsize=12)
    path = OUT / ("%s_%s.png" % (kind, cube))
    fig.savefig(path, dpi=100)
    plt.close(fig)
    print(path, flush=True)


def pixel(cube):
    steer.MODE = "spectrum"
    fig, ax = plt.subplots(2, 3, figsize=(14, 6), layout="constrained", sharex=True)
    for row, dwell in enumerate((0.01, 0.10)):
        for col, (name, arm, color) in enumerate(ARMS):
            rp = scan(cube, dwell, arm, 3.0)
            i = int(np.argsort(rp.reference.sum(1))[int(0.75 * rp.npix)])    # a fairly bright pixel
            a = ax[row][col]
            a.plot(rp.energy, rp.reference[i], color="#999999", lw=0.8, label="reference")
            a.plot(rp.energy, evaluate.reconstruct(rp, True)[i], color=color, lw=1.2, label="reconstructed, PCA8")
            a.set_title("%s, %g%% dose" % (name, 100 * dwell))
            a.legend(frameon=False)
    fig.supxlabel("energy loss (eV)")
    fig.supylabel("electrons per channel per full dwell")
    fig.suptitle("Cube %s: one pixel, full-spectrum steering, 3 e- read noise" % cube, fontsize=12)
    path = OUT / ("pixel_%s.png" % cube)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    print(path, flush=True)


for cube in sys.argv[1:] or ["936", "945", "964", "1385", "1422"]:
    figure(cube, "carbon")
    figure(cube, "spectrum")
    pixel(cube)
