"""Small exact Gaussian process over pixel positions (Matern 5/2), NumPy/SciPy only."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular

LENGTHS = (1.0, 2.0, 3.5, 6.0, 10.0)        # pixels
NOISES = (0.05, 0.2, 0.5, 1.0)              # noise variance relative to the signal variance


def kernel(a, b, length):
    d = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)) / length
    s = np.sqrt(5.0) * d
    return (1.0 + s + s * s / 3.0) * np.exp(-s)


def fit_predict(x, y, x_new, want_std=True):
    """Hyperparameters by marginal likelihood on a small grid. Returns (mean, std, {length, noise})."""
    mu, sd = y.mean(), y.std() + 1e-12
    t = (y - mu) / sd
    best = None
    for length in LENGTHS:
        k = kernel(x, x, length)
        for noise in NOISES:
            c = cho_factor(k + noise * np.eye(len(x)), lower=True)
            alpha = cho_solve(c, t)
            score = -0.5 * t @ alpha - np.log(np.diag(c[0])).sum()
            if best is None or score > best[0]:
                best = (score, length, noise, c, alpha)
    _, length, noise, c, alpha = best
    ks = kernel(x_new, x, length)
    mean = mu + sd * (ks @ alpha)
    std = None
    if want_std:
        v = solve_triangular(c[0], ks.T, lower=True)
        std = sd * np.sqrt(np.maximum(1.0 - (v * v).sum(0), 0.0))
    return mean, std, {"length_px": length, "noise": noise}


def fit_predict_multi(x, y, x_new):
    """Several outputs y (n, m) sharing one kernel. Returns (mean (N, m), std (N,) in units of the signal, hyper)."""
    mu = y.mean(0)
    sd = np.sqrt(y.var(0).mean()) + 1e-12
    t = (y - mu) / sd
    best = None
    for length in LENGTHS:
        k = kernel(x, x, length)
        for noise in NOISES:
            c = cho_factor(k + noise * np.eye(len(x)), lower=True)
            alpha = cho_solve(c, t)
            score = -0.5 * (t * alpha).sum() - t.shape[1] * np.log(np.diag(c[0])).sum()
            if best is None or score > best[0]:
                best = (score, length, noise, c, alpha)
    _, length, noise, c, alpha = best
    ks = kernel(x_new, x, length)
    v = solve_triangular(c[0], ks.T, lower=True)
    std = np.sqrt(np.maximum(1.0 - (v * v).sum(0), 0.0))
    return mu + sd * (ks @ alpha), std, {"length_px": length, "noise": noise}


def grid(ny, nx):
    ii, jj = np.mgrid[0:ny, 0:nx]
    return np.column_stack([ii.ravel(), jj.ravel()]).astype(float)


def plot(cube="945"):
    """GP prediction of the carbon map from 20 % of the pixels."""
    import demo
    import edge_signal
    from replay import Replay
    rp = Replay(cube)
    truth = edge_signal.net_edge(rp.reference, rp.energy)
    xy = grid(rp.ny, rp.nx)
    pick = np.random.default_rng(0).choice(rp.npix, rp.npix // 5, replace=False)
    mean, std, _ = fit_predict(xy[pick], truth[pick], xy)
    demo.images("gp_" + cube, [("carbon map", truth.reshape(rp.ny, rp.nx)),
                               ("GP mean from 20 % of pixels", mean.reshape(rp.ny, rp.nx)),
                               ("GP uncertainty", std.reshape(rp.ny, rp.nx))], "Gaussian process, cube " + cube)


if __name__ == "__main__":
    import sys
    plot(*sys.argv[1:2])
