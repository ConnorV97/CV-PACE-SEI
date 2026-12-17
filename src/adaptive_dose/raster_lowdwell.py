"""Control arm: every pixel gets the same short dwell. No adaptivity."""
import numpy as np

NAME = "raster_lowdwell"


def acquire(rp):
    rp.acquire(np.full(rp.npix, rp.budget / rp.npix))
    return {"adaptive_share": 0.0}


def plot(cube="945"):
    """Carbon map recovered by this method and where its dose went."""
    import sys
    import demo
    demo.arm(sys.modules[__name__], cube)


if __name__ == "__main__":
    import sys
    plot(*sys.argv[1:2])
