"""What the adaptive arms look at when they decide where the next dose goes.

MODE "carbon"    the carbon K-edge map (the original arms).
MODE "spectrum"  the whole spectrum: the 8 PCA scores of every visited pixel. The components are orthonormal, so a
                 distance between score vectors equals the distance between the denoised spectra.
"""
import numpy as np
from scipy import ndimage

import pca8_full

MODE = "carbon"
EVENT_QUANTILE = 0.75      # event dwell, spectrum mode: the worst-explained quarter of pixels keep dwelling


def scores(rp):
    """-> (visited indices, (n, 8) PCA scores of their whole spectra)."""
    idx, rates = rp.sampled()
    clean = pca8_full.denoise(rates)
    x = clean - clean.mean(0)
    k = min(pca8_full.RANK, min(x.shape) - 1)
    vals, vecs = np.linalg.eigh(x @ x.T if x.shape[0] <= x.shape[1] else x.T @ x)
    top = vecs[:, -k:]
    if x.shape[0] <= x.shape[1]:
        return idx, top * np.sqrt(np.maximum(vals[-k:], 0.0))
    return idx, x @ top


def gradient(rp, smooth_px):
    """How fast the whole spectrum changes from pixel to pixel (all pixels must have been visited)."""
    idx, s = scores(rp)
    assert len(idx) == rp.npix
    total = sum(ndimage.gaussian_gradient_magnitude(s[:, i].reshape(rp.ny, rp.nx), smooth_px) ** 2
                for i in range(s.shape[1]))
    return np.sqrt(total).ravel()


def unexplained(rp):
    """Reduced chi-square of each pixel's counts against its own PCA8 model: high = something shot noise and the
    common components do not account for."""
    idx, rates = rp.sampled()
    assert len(idx) == rp.npix
    model = pca8_full.denoise(rates) * rp.fraction[:, None]      # expected electrons
    var = np.maximum(model, 0.5) + (rp.reads * rp.read_e ** 2)[:, None]
    return ((rp.measured() - model) ** 2 / var).mean(1)


def plot(cube="945"):
    """Where each steering rule would send dose after a uniform first pass."""
    import demo
    from replay import Replay
    rp = Replay(cube, budget=0.05 / Replay(cube).cap)
    rp.acquire(np.full(rp.npix, 0.05))
    demo.images("steer_" + cube, [("full-spectrum gradient", gradient(rp, 1.0).reshape(rp.ny, rp.nx)),
                                  ("poorly explained pixels", unexplained(rp).reshape(rp.ny, rp.nx))],
                "Steering maps, cube " + cube)


if __name__ == "__main__":
    import sys
    plot(*sys.argv[1:2])
