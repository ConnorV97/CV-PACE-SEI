"""Reconstruction and scoring, identical for every algorithm: how close the whole spectrum of every pixel is to the
held-back reference half. Relative L2 error, 0 is perfect."""
import numpy as np
from scipy.interpolate import griddata

import gp
import pca8_full


def reconstruct(rp, use_pca):
    """-> spectra for every pixel (npix, ne). Unvisited pixels are interpolated linearly (nearest outside the hull),
    as the team benchmark and the colleague's code do."""
    idx, rates = rp.sampled()
    if use_pca:
        rates = pca8_full.denoise(rates)
    if len(idx) == rp.npix:
        return rates
    xy = gp.grid(rp.ny, rp.nx)
    full = griddata(xy[idx], rates, xy, method="linear")
    holes = np.isnan(full[:, 0])
    full[holes] = griddata(xy[idx], rates, xy[holes], method="nearest")
    return full


def score(rp, use_pca):
    """-> (spectrum error over the whole cube, per-pixel error map)."""
    diff = reconstruct(rp, use_pca) - rp.reference
    err = float(np.linalg.norm(diff) / np.linalg.norm(rp.reference))
    pixel = np.linalg.norm(diff, axis=1) / np.maximum(np.linalg.norm(rp.reference, axis=1), 1e-9)
    return err, pixel.reshape(rp.ny, rp.nx)


def dose(rp):
    """Where the dose went, in units of the organic critical dose."""
    d = rp.fraction * rp.dose_per_fraction / rp.dc
    hit = rp.fraction > 0
    return {"mean_dose_dc": float(d.mean()), "max_dose_dc": float(d.max()),
            "coverage": float(hit.mean()),
            "at_cap": float((rp.fraction >= rp.cap * 0.999).mean()),
            "damage_mean_visited": float((1.0 - np.exp(-d[hit])).mean()),
            "damage_max": float(1.0 - np.exp(-d.max())),
            "budget_used": rp.spent / rp.budget,
            "electrons_per_visited": float(rp.counts[hit].sum(1).mean())}


def plot(cube="945"):
    """Reconstruction and per-pixel spectrum error for a uniform 5 % scan."""
    import demo
    from replay import Replay
    rp = Replay(cube, budget=0.05 / Replay(cube).cap)
    rp.acquire(np.full(rp.npix, 0.05))
    err, pixel = score(rp, True)
    total = lambda s: s.sum(1).reshape(rp.ny, rp.nx)
    demo.images("evaluate_" + cube, [("reference", total(rp.reference)), ("reconstructed", total(reconstruct(rp, True))),
                                     ("spectrum error per pixel", pixel)],
                "cube %s, 5 %% dose: spectrum error %.1f%%" % (cube, 100 * err))


if __name__ == "__main__":
    import sys
    plot(*sys.argv[1:2])
