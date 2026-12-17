"""Dose-capped replay of one EELS cube. Every scanning algorithm acquires through this class and nothing else.

The recorded electrons of each pixel are split once into two independent halves:
  reference  scoring only; no algorithm ever sees it
  pool       what the beam can still collect. Each visit draws from what is left (binomial), so no electron is
             counted twice and two short visits equal one long visit.

Dose unit: "fraction" = share of the recorded dwell given to a pixel. The probe is assumed spread to the pixel size,
so a pixel's dose is its electrons / pixel area. The per-pixel cap is on the CUMULATIVE dose.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import scan_coupling  # noqa: E402
import sei_physics    # noqa: E402

POOL = 0.5            # share of the recorded dwell available to the algorithms (the rest is the reference)
E_CHARGE = 1.602176634e-19
READ_NOISE_E = 0.0    # detector read noise, electrons rms per channel per READOUT (each visit of a pixel reads once)


class Replay:
    def __init__(self, cube_id, cap_dc=0.5, budget=0.5, current_pa=10.0, kv=200.0, temp_k=100.0, seed=0):
        """cap_dc: per-pixel cap as a multiple of the organic critical dose. budget: mean dose per pixel as a share
        of the cap (the same total for every algorithm)."""
        d = scan_coupling.load_cube(cube_id)
        self.name, self.energy = d["name"], d["energy"]
        self.ny, self.nx, self.ne = d["cube"].shape
        self.npix = self.ny * self.nx
        self.rng = np.random.default_rng(seed)
        electrons = np.floor(np.maximum(d["cube"], 0.0) / d["gain"]).astype(np.int64).reshape(self.npix, self.ne)
        # the split depends on the seed, so repeats also vary which counts are held back
        ref = self.rng.binomial(electrons, 1.0 - POOL)
        self.reference = ref / (1.0 - POOL)                       # electrons per recorded dwell
        self.left = electrons - ref
        self.counts = np.zeros((self.npix, self.ne), np.int64)
        self.fraction = np.zeros(self.npix)
        self.read_e = float(READ_NOISE_E)
        self.noise_rng = np.random.default_rng([seed, 1])       # separate stream: electron draws do not change
        self.noise = np.zeros((self.npix, self.ne), np.float32) if self.read_e else 0.0
        self.reads = np.zeros(self.npix)

        pixel_a = d["pixel_nm"] * 10.0
        self.dose_per_fraction = current_pa * 1e-12 * d["dwell_s"] / E_CHARGE / pixel_a ** 2      # e-/A^2
        self.dc = sei_physics.critical_dose_by_phase(kv=kv, temp_k=temp_k)["organic"]
        self.requested_cap_dc = cap_dc
        self.cap = min(POOL, cap_dc * self.dc / self.dose_per_fraction)
        self.budget = budget * self.cap * self.npix

    # ------------------------------------------------------------------ acquisition
    @property
    def spent(self):
        return float(self.fraction.sum())

    @property
    def remaining(self):
        return max(self.budget - self.spent, 0.0)

    def room(self):
        return np.maximum(self.cap - self.fraction, 0.0)

    def acquire(self, add):
        """add: (npix,) extra fraction wanted per pixel. Clipped to the per-pixel cap and the remaining budget."""
        add = np.minimum(np.maximum(np.asarray(add, float), 0.0), self.room())
        total = add.sum()
        if total > self.remaining:
            add *= self.remaining / total if total else 0.0
        hit = np.flatnonzero(add > 1e-12)
        if hit.size == 0:
            return 0.0
        p = np.clip(add[hit] / (POOL - self.fraction[hit]), 0.0, 1.0)
        new = self.rng.binomial(self.left[hit], p[:, None])
        self.left[hit] -= new
        self.counts[hit] += new
        self.fraction[hit] += add[hit]
        self.reads[hit] += 1
        if self.read_e:
            self.noise[hit] += self.read_e * self.noise_rng.standard_normal((hit.size, self.ne), dtype=np.float32)
        return float(add[hit].sum())

    def spread(self, weights, amount):
        """Give `amount` of dose out in proportion to weights, never passing the cap (water filling)."""
        weights = np.maximum(np.asarray(weights, float), 0.0)
        plan, room = np.zeros(self.npix), self.room()
        amount = min(amount, self.remaining, float(room[weights > 0].sum()))
        for _ in range(50):
            open_ = (weights > 0) & (room - plan > 1e-12)
            left = amount - plan.sum()
            if left <= 1e-9 or not open_.any():
                break
            step = np.where(open_, weights, 0.0)
            plan = np.minimum(room, plan + left * step / step.sum())
        return self.acquire(plan)

    # ------------------------------------------------------------------ what an algorithm may look at
    def sampled(self):
        """(indices of visited pixels, their spectra as electrons per recorded dwell)."""
        idx = np.flatnonzero(self.fraction > 0)
        return idx, self.measured()[idx] / self.fraction[idx][:, None]

    def measured(self):
        """What the detector reports: electrons plus read noise (not clipped, so it may be negative)."""
        return self.counts + self.noise


def plot(cube="945"):
    """What a replay holds: the held-back reference and what a uniform 10 % scan collects."""
    import demo
    probe = Replay(cube)
    rp = Replay(cube, budget=0.1 / probe.cap)
    rp.acquire(np.full(rp.npix, 0.1))
    idx, rates = rp.sampled()
    demo.images("replay_" + cube, [("reference, total electrons", rp.reference.sum(1).reshape(rp.ny, rp.nx)),
                                   ("collected at 10 % dose", rp.counts.sum(1).reshape(rp.ny, rp.nx))],
                "Replay of cube " + cube)
    i = int(np.argmax(rp.reference.sum(1)))
    demo.lines("replay_pixel_" + cube, rp.energy, [("collected, scaled to full dwell", rates[i]),
                                                   ("reference", rp.reference[i])], "brightest pixel, cube " + cube)


if __name__ == "__main__":
    import sys
    plot(*sys.argv[1:2])
