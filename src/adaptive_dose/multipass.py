"""Multi-pass with halving budget: pass 1 spends half the dose evenly, each later pass spends half of what is left
(the last one all of it), re-aimed at the boundaries seen so far. The per-pixel cap holds across all passes."""
import numpy as np
from scipy import ndimage

import edge_signal
import pca8
import steer

NAME = "multipass_halving"
PASSES = 4             # budget shares 1/2, 1/4, 1/8, 1/8
SMOOTH_PX = 1.0
FLOOR = 0.1


def acquire(rp, after_pass=None):
    rp.acquire(np.full(rp.npix, 0.5 * rp.budget / rp.npix))
    if after_pass:
        after_pass(1, rp)
    adaptive = 0.0
    for k in range(2, PASSES + 1):
        if steer.MODE == "spectrum":
            grad = steer.gradient(rp, SMOOTH_PX)
        else:
            idx, rates = rp.sampled()
            clean, _ = pca8.denoise(rates, rp.fraction[idx], rp.energy)
            edge = edge_signal.net_edge(clean, rp.energy).reshape(rp.ny, rp.nx)
            grad = ndimage.gaussian_gradient_magnitude(edge, SMOOTH_PX).ravel()
        amount = rp.remaining if k == PASSES else 0.5 * rp.remaining
        adaptive += rp.spread(grad + FLOOR * grad.mean(), amount)
        if after_pass:
            after_pass(k, rp)
    return {"adaptive_share": adaptive / rp.budget}


def plot(cube="945"):
    """Carbon map recovered by this method and where its dose went."""
    import sys
    import demo
    demo.arm(sys.modules[__name__], cube)


if __name__ == "__main__":
    import sys
    plot(*sys.argv[1:2])
