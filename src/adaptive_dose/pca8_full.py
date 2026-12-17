"""PCA8 as the colleague (Moha, branch moha/pace-sei-acquisition) does it: mean-centred, unweighted, fitted on the whole
spectrum of the measured (dwell-normalised) pixels, negative values clipped to zero. Used for spectrum scoring and for
full-spectrum steering (steer.py); carbon steering uses pca8.py."""
import numpy as np

RANK = 8


def denoise(rates, rank=RANK):
    mean = rates.mean(0)
    x = rates - mean
    k = min(rank, min(x.shape) - 1)
    small = x.shape[0] <= x.shape[1]
    _, vecs = np.linalg.eigh(x @ x.T if small else x.T @ x)      # same subspace as an SVD, much faster
    top = vecs[:, -k:]
    y = top @ (top.T @ x) if small else (x @ top) @ top.T
    return np.maximum(mean + y, 0.0)


def plot(cube="945"):
    """One pixel around the carbon edge before and after this denoising, at 5 % dose."""
    import demo
    from replay import Replay
    rp = Replay(cube, budget=0.05 / Replay(cube).cap)
    rp.acquire(np.full(rp.npix, 0.05))
    _, rates = rp.sampled()
    clean = denoise(rates)
    i = int(np.argmax(rp.reference.sum(1)))
    v = (rp.energy >= 250) & (rp.energy <= 320)
    demo.lines("pca8_full_" + cube, rp.energy[v], [("collected", rates[i, v]), ("denoised", clean[i, v]),
                                            ("reference", rp.reference[i, v])], "pca8_full, cube " + cube)


if __name__ == "__main__":
    import sys
    plot(*sys.argv[1:2])
