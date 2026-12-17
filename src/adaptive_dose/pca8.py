"""PCA denoising with 8 components, Poisson weighted (Keenan-Kotula) and aware of unequal dwell.
Only the carbon K-edge energy window is fitted, so the components are not spent on the rest of the spectrum."""
import numpy as np


WINDOW = (250.0, 320.0)      # eV


def denoise(rates, fraction, energy, rank=8):
    """Spectra with the carbon window replaced by its rank-limited reconstruction."""
    sel = (energy >= WINDOW[0]) & (energy <= WINDOW[1])
    out = rates.copy()
    out[:, sel], kept = _pca(rates[:, sel], fraction, rank)
    return out, kept


def _pca(rates, fraction, rank):
    """rates (n, ne): electrons per recorded dwell; fraction (n,): dose each pixel got.
    Returns (denoised rates, share of weighted signal kept)."""
    w = np.sqrt(fraction / fraction.mean())[:, None]                 # long-dwell pixels are less noisy
    g = rates.mean(0)
    g = np.sqrt(np.maximum(g, 1e-3 * g.max() + 1e-12))[None, :]      # Poisson weighting per channel
    x = rates * w / g
    k = min(rank, min(x.shape) - 1)
    small = x.shape[0] <= x.shape[1]
    vals, vecs = np.linalg.eigh(x @ x.T if small else x.T @ x)
    top = vecs[:, -k:]
    y = top @ (top.T @ x) if small else (x @ top) @ top.T
    return y / w * g, float(vals[-k:].sum() / max(vals.sum(), 1e-12))


def plot(cube="945"):
    """One pixel around the carbon edge before and after this denoising, at 5 % dose."""
    import demo
    from replay import Replay
    rp = Replay(cube, budget=0.05 / Replay(cube).cap)
    rp.acquire(np.full(rp.npix, 0.05))
    _, rates = rp.sampled()
    clean = denoise(rates, rp.fraction, rp.energy)[0]
    i = int(np.argmax(rp.reference.sum(1)))
    v = (rp.energy >= 250) & (rp.energy <= 320)
    demo.lines("pca8_" + cube, rp.energy[v], [("collected", rates[i, v]), ("denoised", clean[i, v]),
                                            ("reference", rp.reference[i, v])], "pca8, cube " + cube)


if __name__ == "__main__":
    import sys
    plot(*sys.argv[1:2])
