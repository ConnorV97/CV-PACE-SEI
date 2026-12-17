"""Production-safe conservative cumulative-dose & spillover guard for PACE-SEI.

Synthesizes Moha's ``GuardedDamage`` / ``Gate`` reserve-invariant upper bound
without global monkeypatching or shared-interpreter state. Bounds direct visit
dose plus worst-case spatial-temporal neighbor spillover against ``cap_dc * dc_limiting``
under the beam-damage kernel of ``beam_damage.DamageParams``.

Model-only engineering margin; not calibrated hardware protection.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.signal import fftconvolve


@dataclass(frozen=True)
class GuardResult:
    """Result of guarding a proposed fractional dwell allocation."""

    allocation: np.ndarray
    adjusted: bool
    blend_alpha: float
    predicted_peak_upper_e_a2: float
    limit_e_a2: float


class CumulativeDoseGuard:
    """Spillover-inclusive cumulative dose guard with reserve-invariant bisection."""

    def __init__(
        self,
        ny: int,
        nx: int,
        full_dwell_dose: float,
        dc_limiting: float,
        cap_dc: float = 0.5,
        eta: float = 0.10,
        sigma_px: float = 1.0,
        beta: float = 1.0,
    ) -> None:
        if ny <= 0 or nx <= 0:
            raise ValueError("Grid dimensions must be positive.")
        params = (full_dwell_dose, dc_limiting, cap_dc, sigma_px)
        if not all(math.isfinite(v) and v > 0.0 for v in params):
            raise ValueError("full_dwell_dose, dc_limiting, cap_dc, and sigma_px must be > 0.")
        if not math.isfinite(eta) or eta < 0.0 or not math.isfinite(beta) or beta < 0.0:
            raise ValueError("eta and beta must be finite and >= 0.")
        if cap_dc > 1.0:
            raise ValueError("cap_dc must be <= 1.0.")

        self.ny = int(ny)
        self.nx = int(nx)
        self.npix = self.ny * self.nx
        self.full_dwell_dose = float(full_dwell_dose)
        self.dc_limiting = float(dc_limiting)
        self.cap_dc = float(cap_dc)
        self.eta = float(eta)
        self.beta = float(beta)
        self.sigma_px = float(sigma_px)
        self.limit_e_a2 = self.cap_dc * self.dc_limiting
        self.direct_cap_frac = min(1.0, self.limit_e_a2 / self.full_dwell_dose)

        yy, xx = np.mgrid[-self.ny + 1 : self.ny, -self.nx + 1 : self.nx]
        self.kernel = self.eta * (1.0 + self.beta) * np.exp(
            -(xx * xx + yy * yy) / (2.0 * self.sigma_px * self.sigma_px)
        )
        self.kernel[self.ny - 1, self.nx - 1] = 1.0

    def _as_grid(self, fraction_map: np.ndarray) -> np.ndarray:
        arr = np.asarray(fraction_map, dtype=np.float64)
        if arr.size != self.npix:
            raise ValueError(f"Expected {self.npix} elements, got {arr.size}.")
        return arr.reshape(self.ny, self.nx)

    def upper_bound_map(self, fraction_map: np.ndarray) -> np.ndarray:
        """Fast FFT upper-bound deposited dose map (e-/A^2) including worst-case spillover."""
        direct = self._as_grid(fraction_map) * self.full_dwell_dose
        return np.maximum(fftconvolve(direct, self.kernel, mode="same"), 0.0)

    def explicit_upper_bound_map(self, fraction_map: np.ndarray) -> np.ndarray:
        """Exact O(N^2) pairwise kernel sum for auditing FFT convolution parity."""
        direct = self._as_grid(fraction_map).ravel() * self.full_dwell_dose
        yy, xx = np.indices((self.ny, self.nx))
        x = xx.ravel()
        y = yy.ravel()
        dx = x[:, None] - x[None, :]
        dy = y[:, None] - y[None, :]
        r2 = dx * dx + dy * dy
        weights = self.eta * (1.0 + self.beta) * np.exp(-r2 / (2.0 * self.sigma_px * self.sigma_px))
        np.fill_diagonal(weights, 1.0)
        return (weights @ direct).reshape(self.ny, self.nx)

    def is_feasible(self, fraction_map: np.ndarray) -> bool:
        """Return True iff direct dose and spillover-inclusive upper bound satisfy the cap."""
        arr = self._as_grid(fraction_map)
        if not np.isfinite(arr).all() or np.any(arr < -1e-12):
            return False
        if float(np.max(arr)) > self.direct_cap_frac + 1e-12:
            return False
        peak = float(self.upper_bound_map(arr).max())
        return peak <= self.limit_e_a2 + 1e-12

    def guard_allocation(
        self,
        current_fraction: np.ndarray,
        proposed_add: np.ndarray,
        remaining_budget: float,
    ) -> GuardResult:
        """Clamp/blend ``proposed_add`` toward uniform completion to preserve feasibility.

        Maintains the invariant that ``current_fraction + accepted_add + uniform_reserve``
        remains feasible under the conservative spillover bound.
        """
        cur = self._as_grid(current_fraction).ravel().copy()
        add = self._as_grid(proposed_add).ravel().copy()
        if not np.isfinite(add).all() or np.any(add < 0.0):
            raise ValueError("proposed_add must be finite and non-negative.")

        room = np.maximum(self.direct_cap_frac - cur, 0.0)
        add = np.minimum(add, room)
        total = min(float(add.sum()), float(remaining_budget))
        if total <= 1e-12:
            peak = float(self.upper_bound_map(cur).max())
            return GuardResult(
                allocation=np.zeros(self.npix, dtype=np.float64),
                adjusted=False,
                blend_alpha=1.0,
                predicted_peak_upper_e_a2=peak,
                limit_e_a2=self.limit_e_a2,
            )

        add = add * (total / float(add.sum()))
        uniform = np.full(self.npix, total / self.npix, dtype=np.float64)
        reserve = max(0.0, float(remaining_budget) - total) / self.npix

        if self.is_feasible(cur + add + reserve):
            peak = float(self.upper_bound_map(cur + add + reserve).max())
            return GuardResult(
                allocation=add,
                adjusted=False,
                blend_alpha=1.0,
                predicted_peak_upper_e_a2=peak,
                limit_e_a2=self.limit_e_a2,
            )

        if not self.is_feasible(cur + uniform + reserve):
            raise RuntimeError("Uniform reserve invariant infeasible under cumulative spillover bound.")

        lo, hi = 0.0, 1.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            cand = cur + uniform + mid * (add - uniform) + reserve
            if self.is_feasible(cand):
                lo = mid
            else:
                hi = mid

        accepted = uniform + lo * (add - uniform)
        peak = float(self.upper_bound_map(cur + accepted + reserve).max())
        return GuardResult(
            allocation=accepted,
            adjusted=True,
            blend_alpha=float(lo),
            predicted_peak_upper_e_a2=peak,
            limit_e_a2=self.limit_e_a2,
        )
