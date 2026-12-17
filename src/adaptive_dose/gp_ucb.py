"""Dose-capped GP-UCB: sparse pixels, each visited once at the cap; a GP on the edge map picks the next batch."""
import numpy as np

import edge_signal
import gp
import pca8
import steer

NAME = "gp_ucb"
SEED_SHARE = 0.3       # of the visits
ROUNDS = 10
KAPPA = 2.0
SPACING_PX = 1.5       # picks within a batch repel each other on this scale


def acquire(rp):
    n_visits = max(12, int(rp.budget / rp.cap))
    xy = gp.grid(rp.ny, rp.nx)
    n_seed = max(9, int(SEED_SHARE * n_visits))
    # spread-out seed: one random pixel out of each of n_seed equal runs of a row-by-row ordering
    bounds = np.linspace(0, rp.npix, n_seed + 1).astype(int)
    seed = np.array([rp.rng.integers(a, b) for a, b in zip(bounds[:-1], bounds[1:])])
    add = np.zeros(rp.npix)
    add[seed] = rp.cap
    rp.acquire(add)
    batch = max(1, (n_visits - n_seed) // ROUNDS)
    hyper = {}
    while rp.remaining >= 0.5 * rp.cap:
        if steer.MODE == "spectrum":
            # one GP kernel for all 8 scores; value = how unlike the average spectrum a pixel is predicted to be
            idx, y = steer.scores(rp)
            mean, std, hyper = gp.fit_predict_multi(xy[idx], y, xy)
            score = np.sqrt(((mean - y.mean(0)) ** 2).sum(1)) / (np.sqrt(y.var(0).sum()) + 1e-12) + KAPPA * std
        else:
            idx, rates = rp.sampled()
            clean, _ = pca8.denoise(rates, rp.fraction[idx], rp.energy)
            y = edge_signal.net_edge(clean, rp.energy)
            mean, std, hyper = gp.fit_predict(xy[idx], y, xy)
            score = (mean - y.mean()) / (y.std() + 1e-12) + KAPPA * std / (y.std() + 1e-12)
        score = score - score.min() + 1e-9
        score[rp.fraction > 0] = -np.inf
        k = min(batch, int(round(rp.remaining / rp.cap)), int((rp.fraction == 0).sum()))
        if k <= 0:
            break
        add = np.zeros(rp.npix)
        for _ in range(k):
            p = int(np.argmax(score))
            add[p] = rp.cap
            near = np.exp(-((xy - xy[p]) ** 2).sum(1) / (2 * SPACING_PX ** 2))
            score = np.where(np.isfinite(score), score * (1.0 - near), score)
            score[p] = -np.inf
        rp.acquire(add)
    return {"adaptive_share": max(0.0, 1.0 - n_seed * rp.cap / rp.budget), **{"gp_" + k: v for k, v in hyper.items()}}


def plot(cube="945"):
    """Carbon map recovered by this method and where its dose went."""
    import sys
    import demo
    demo.arm(sys.modules[__name__], cube)


if __name__ == "__main__":
    import sys
    plot(*sys.argv[1:2])
