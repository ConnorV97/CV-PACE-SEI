"""Your strategy. Replace the bodies with a GP (e.g. GPax). Run with:
    python adaptive_scan.py --strategy my_gp_template.py ...
It runs as is: both functions fall back to the built-in baselines until you edit them. See strategies.py for the
exact contract. `state` persists between rounds, so keep fitted hyperparameters / a JAX key in it."""
import numpy as np

import strategies


def reconstruct(ij, y, G, state):
    """Fit the GP on the measurements (ij, y) and predict the whole G x G grid.

    Typical GPax-style steps (not wired in here): normalise y, build X from ij (e.g. scaled to [0, 1]), fit or
    update the model (warm start from state['params']), predict on all G*G cells, return
    (posterior mean reshaped to (G, G), posterior std reshaped to (G, G)).
    """
    return strategies.reconstruct_linear(ij, y, G, state)


def choose_next(mean, std, measured, k, state):
    """Pick k unmeasured cells from an acquisition function of (mean, std), e.g. UCB = mean + kappa * std, or
    pure uncertainty, or uncertainty weighted by the local gradient of the mean. Return flat indices."""
    return strategies.choose_maximin(mean, std, measured, k, state)
