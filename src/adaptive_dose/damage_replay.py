"""The team's damage twin (src/beam_damage.py) behind the same interface as replay.Replay, so every scanning
algorithm runs on it unchanged.

Differences from the plain replay: the spectra now CHANGE with dose (edge signals decay while a pixel is dwelt on and
with earlier dose, including spill-over from neighbouring visits), each visit draws fresh Poisson counts, and the
scoring reference is the UNDAMAGED truth (rank-3 denoised recording), not a held-back half of the counts.

Scenarios and physics parameters are those of scripts/damage_aware_scan_benchmark.py (its defaults: full dwell
40 e-/A^2, spill-over 0.1, rank-3 truth, a count-starved 964). A budget is mean dwell per pixel as a share of one
full dwell (= the recorded dwell), as in low_budget.py.
"""
import copy
from functools import lru_cache

import numpy as np

import replay
from replay import Replay

import beam_damage      # noqa: E402  (replay puts src/ on the path)
import scan_coupling    # noqa: E402
import sei_physics      # noqa: E402

SCENARIOS = {                     # name -> (cube, C K electrons per full-dwell pixel to starve to, or None)
    "945": ("945", None),
    "964": ("964", None),
    "964-starved": ("964", 400.0),
    "1385": ("1385", None),
    "1422": ("1422", None),
}


@lru_cache(maxsize=None)
def scenario(name):
    cube_id, starve = SCENARIOS[name]
    d = scan_coupling.load_cube(cube_id)
    pristine = beam_damage.pca_denoise(np.clip(d["cube"], 0.0, None), 3)
    ny, nx, ne = pristine.shape
    ck = beam_damage.edge_integrals(pristine.reshape(-1, ne), d["energy"])["C_K"].mean() / d["gain"]
    scale = 1.0 if starve is None else min(1.0, starve / max(ck, 1e-9))
    params = beam_damage.DamageParams(gain=d["gain"], count_scale=scale)
    template = beam_damage.DamageSimulator(pristine, d["energy"], params, rng=None)
    reference = pristine.reshape(-1, ne) * scale / d["gain"]          # electrons per full dwell, undamaged
    return template, reference, d["energy"]


class DamageReplay(Replay):
    def __init__(self, name, cap_dc=0.5, dwell_budget=0.05, seed=0, kv=200.0, temp_k=100.0):
        template, self.reference, self.energy = scenario(name)
        self.name = name
        self.ny, self.nx, self.ne = template.ny, template.nx, template.nch
        self.npix = self.ny * self.nx
        self.rng = np.random.default_rng(seed)
        self.sim = copy.copy(template)                 # shares the decomposed truth, gets its own visit history
        self.sim.rng = self.rng
        self.sim.hx, self.sim.hy, self.sim.hdose, self.sim.hend = [], [], [], []
        self.sim.clock = self.sim.total_electron_units = 0.0

        self.counts = np.zeros((self.npix, self.ne))
        self.fraction = np.zeros(self.npix)
        self.reads = np.zeros(self.npix)
        self.read_e = float(replay.READ_NOISE_E)
        self.noise_rng = np.random.default_rng([seed, 1])
        self.noise = np.zeros((self.npix, self.ne), np.float32) if self.read_e else 0.0

        self.dose_per_fraction = self.sim.p.full_dwell_dose
        self.dc = sei_physics.critical_dose_by_phase(kv=kv, temp_k=temp_k)["organic"]
        self.requested_cap_dc = cap_dc
        self.cap = min(1.0, cap_dc * self.dc / self.dose_per_fraction)      # direct dose; spill-over comes on top
        self.budget = min(dwell_budget, self.cap) * self.npix

    def acquire(self, add):
        add = np.minimum(np.maximum(np.asarray(add, float), 0.0), self.room())
        total = add.sum()
        if total > self.remaining:
            add *= self.remaining / total if total else 0.0
        hit = np.flatnonzero(add > 1e-9)
        if hit.size == 0:
            return 0.0
        ys, xs = np.divmod(hit, self.nx)
        spectra = self.sim.measure(xs, ys, add[hit])                        # row-major order within a pass
        self.counts[hit] += spectra * (add[hit] * self.sim.p.count_scale / self.sim.p.gain)[:, None]
        self.fraction[hit] += add[hit]
        self.reads[hit] += 1
        if self.read_e:
            self.noise[hit] += self.read_e * self.noise_rng.standard_normal((hit.size, self.ne), dtype=np.float32)
        return float(add[hit].sum())

    def damage(self):
        """Organic (C K) signal left at the end, and the deposited dose including spill-over."""
        dose = self.sim.deposited_dose_map()
        left = np.exp(-dose / self.sim.p.dc["C_K"])
        return {"survive_mean": float(left.mean()), "survive_worst": float(left.min()),
                "deposited_peak_dc": float(dose.max() / self.dc)}


def plot(cube="945"):
    """Carbon signal left and dose deposited after a uniform 10 % scan of one damage scenario."""
    import demo
    rp = DamageReplay(cube, dwell_budget=0.10)
    rp.acquire(np.full(rp.npix, rp.budget / rp.npix))
    dose = rp.sim.deposited_dose_map().reshape(rp.ny, rp.nx)
    demo.images("damage_replay_" + cube,
                [("undamaged, total electrons", rp.reference.sum(1).reshape(rp.ny, rp.nx)),
                 ("deposited dose, e-/A^2", dose),
                 ("carbon signal left, %", 100 * np.exp(-dose / rp.sim.p.dc["C_K"]))],
                "Damage twin " + cube + ", uniform 10 % scan")


if __name__ == "__main__":
    import sys
    plot(*sys.argv[1:2])
