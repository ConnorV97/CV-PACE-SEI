"""Variable-dwell event: after a short first pass, keep dwelling only where the edge is still ambiguous.

A pixel stops when the edge is clearly there (SNR >= HIGH), clearly absent (SNR <= LOW) or the cap is reached.
On a real microscope this needs hardware triggering; here each extra dwell step draws more of the pixel's counts."""
import numpy as np

import edge_signal
import steer

NAME = "event_dwell"
FIRST_SHARE = 1.0 / 3.0
LOW, HIGH = 1.0, 5.0
STEPS = 8              # dwell increment = cap / STEPS


def acquire(rp):
    rp.acquire(np.full(rp.npix, FIRST_SHARE * rp.budget / rp.npix))
    triggered = 0.0
    for _ in range(4 * STEPS):
        if rp.remaining <= 1e-9:
            break
        if steer.MODE == "spectrum":
            chi = steer.unexplained(rp)
            open_ = (chi > np.quantile(chi, steer.EVENT_QUANTILE)) & (rp.room() > 1e-12)
        else:
            snr = edge_signal.edge_snr(rp.measured(), rp.energy, rp.reads * rp.read_e ** 2)
            open_ = (snr > LOW) & (snr < HIGH) & (rp.room() > 1e-12)
        if not open_.any():
            break
        triggered += rp.acquire(np.where(open_, rp.cap / STEPS, 0.0))
    # whatever no event asked for is spread evenly, so every arm spends the same total dose
    rp.spread(np.ones(rp.npix), rp.remaining)
    return {"adaptive_share": triggered / rp.budget}


def plot(cube="945"):
    """Carbon map recovered by this method and where its dose went."""
    import sys
    import demo
    demo.arm(sys.modules[__name__], cube)


if __name__ == "__main__":
    import sys
    plot(*sys.argv[1:2])
