"""Scout + boundary refine: a uniform low-dose pass, then the rest of the dose where the edge map changes fastest."""
import numpy as np
from scipy import ndimage

import edge_signal
import pca8
import steer

NAME = "scout_refine"
SCOUT_SHARE = 0.5      # of the total budget
SMOOTH_PX = 1.0
FLOOR = 0.1            # every pixel keeps a little weight, relative to the mean gradient


def acquire(rp):
    rp.acquire(np.full(rp.npix, SCOUT_SHARE * rp.budget / rp.npix))
    if steer.MODE == "spectrum":
        grad = steer.gradient(rp, SMOOTH_PX)
    else:
        idx, rates = rp.sampled()
        clean, _ = pca8.denoise(rates, rp.fraction[idx], rp.energy)
        edge = edge_signal.net_edge(clean, rp.energy).reshape(rp.ny, rp.nx)
        grad = ndimage.gaussian_gradient_magnitude(edge, SMOOTH_PX).ravel()
    extra = rp.spread(grad + FLOOR * grad.mean(), rp.remaining)
    return {"adaptive_share": extra / rp.budget}


def plot(cube="945"):
    """Carbon map recovered by this method and where its dose went."""
    import sys
    import demo
    demo.arm(sys.modules[__name__], cube)


if __name__ == "__main__":
    import sys
    plot(*sys.argv[1:2])
