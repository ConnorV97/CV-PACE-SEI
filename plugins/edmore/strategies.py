"""
Pluggable strategies for adaptive_scan.py. A strategy is a pair of functions:

    reconstruct(ij, y, G, state) -> (mean, std)
        ij     (n, 2) int array: grid cell (row, col) of every measurement so far, 0 <= ij < G
        y      (n,) float array: the measured value (grey 0..255) of each
        G      the image is G x G cells
        state  a dict that lives for the whole run: keep warm-start GP hyperparameters, a JAX key, caches ...
        returns the (G, G) reconstruction mean and a (G, G) uncertainty (anything >= 0 where larger = less certain;
                a GP gives the posterior standard deviation)

    choose_next(mean, std, measured, k, state) -> flat cell indices
        measured  (G, G) bool: cells already measured
        k         how many new cells to measure this round
        returns k distinct, not yet measured flat indices (index = row * G + col)

To plug in your own (a GPax model, say): copy my_gp_template.py, edit the two functions, and run
    python adaptive_scan.py --strategy my_gp_template.py ...
Built-in baselines (for comparison, and as examples of the interface): "maximin", "edge", "random".
"""
import importlib.util
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.interpolate import griddata


def reconstruct_linear(ij, y, G, state):
    """Delaunay-linear interpolation; the 'uncertainty' is the distance (in cells) to the nearest measurement."""
    ii, jj = np.mgrid[0:G, 0:G]
    mean = griddata(np.asarray(ij, float), np.asarray(y, float), (ii, jj), method="linear")
    bad = ~np.isfinite(mean)
    if bad.any():
        idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
        mean = mean[tuple(idx)]
    meas = np.zeros((G, G), bool)
    meas[ij[:, 0], ij[:, 1]] = True
    return mean, ndimage.distance_transform_edt(~meas)


def _greedy(score_fn, std, measured, k):
    """Pick k cells one by one: after each pick, the distance map shrinks around it and the score is recomputed."""
    G = std.shape[0]
    ii, jj = np.mgrid[0:G, 0:G]
    dist = np.where(measured, 0.0, std).astype(float)
    picks = []
    for _ in range(k):
        s = np.where(measured, -np.inf, score_fn(dist))
        p = int(np.argmax(s))
        picks.append(p)
        measured = measured.copy()
        measured[p // G, p % G] = True
        dist = np.minimum(dist, np.hypot(ii - p // G, jj - p % G))
        dist[p // G, p % G] = 0.0
    return np.array(picks, int)


def choose_maximin(mean, std, measured, k, state):
    """Farthest-point sampling: always the cell furthest from every measurement (space-filling)."""
    return _greedy(lambda d: d, std, measured, k)


def choose_edge(mean, std, measured, k, state):
    """Space-filling, but weighted towards where the current reconstruction changes fast (edges of particles)."""
    g = ndimage.gaussian_gradient_magnitude(mean, 1.5)
    w = 0.2 + g / max(float(g.max()), 1e-9)
    return _greedy(lambda d: d * w, std, measured, k)


def choose_random(mean, std, measured, k, state):
    rng = state.setdefault("rng", np.random.default_rng(0))
    free = np.flatnonzero(~measured.ravel())
    return rng.choice(free, size=min(k, len(free)), replace=False)


STRATEGIES = {"maximin": (reconstruct_linear, choose_maximin),
              "edge": (reconstruct_linear, choose_edge),
              "random": (reconstruct_linear, choose_random)}


def load_strategy(spec):
    """A built-in name, or the path of a .py file that defines reconstruct() and choose_next()."""
    if spec in STRATEGIES:
        return STRATEGIES[spec]
    p = Path(spec)
    if not p.is_file():
        raise SystemExit("strategy %r is neither one of %s nor a file" % (spec, sorted(STRATEGIES)))
    s = importlib.util.spec_from_file_location("user_strategy_" + p.stem, p)
    mod = importlib.util.module_from_spec(s)
    s.loader.exec_module(mod)
    for fn in ("reconstruct", "choose_next"):
        if not hasattr(mod, fn):
            raise SystemExit("%s must define %s()" % (p, fn))
    return mod.reconstruct, mod.choose_next
