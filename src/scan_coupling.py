#!/usr/bin/env python3
"""Dose-capped scan patterns (including adaptive) replayed on STEM-EELS cubes with the SEI radiolysis model.

The coupling scheme of coupled_twin.py, driven by a beam path: empirical replay (a recorded cube, dwell thinned
with a calibrated gain) + forward physics (sei_physics: scan-averaged and local probe dose, damage by phase).
NumPy/SciPy only, so it runs inside the SEM and TEM twins' Python as well as a normal environment.

    python src/scan_coupling.py --cube data/train/id945_*.dm4 --pattern all --dose-cap 10
    python src/scan_coupling.py --cube 945 --pattern adaptive --strategy scripts/my_gp_template.py
    python src/scan_coupling.py --cube 945 --pattern path --path <SEM scan .npz>

What it cannot do: the cubes are recordings, so the spectra do not change as dose accumulates (damage is predicted,
not simulated), and a revisited pixel replays the same data (dose is charged, nothing new is learned).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.interpolate import griddata

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT / "src", ROOT / "scripts", ROOT / "plugins" / "edmore"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import dm4_reader          # noqa: E402
import scanpatterns as sp  # noqa: E402
import sei_physics         # noqa: E402
import strategies          # noqa: E402

PATTERNS = ["raster_lowdwell", "uniform", "random", "spiral", "lissajous", "adaptive"]
EDGES = ["C_K", "O_K", "F_K", "total"]


def find_cube(spec):
    """A path, a wildcard, or a session id ('945') looked up in data/train and data/held_out."""
    hits = glob.glob(str(spec)) or glob.glob(str(ROOT / "data" / "*" / ("id%s_*.dm4" % spec)))
    if not hits:
        raise SystemExit("no cube matches %r" % spec)
    return Path(sorted(hits)[0])


def load_cube(spec):
    path = find_cube(spec)
    if path.suffix.lower() in (".dm3", ".dm4"):
        d = dm4_reader.load_spectrum_image(path)
    else:
        z = np.load(path, allow_pickle=False)
        d = {"cube": z["eels"].astype(np.float32), "energy": z["energy"].astype(float), "pixel_nm": None,
             "dwell_s": None}
    d["path"], d["name"] = path, path.stem.split("_")[0]
    d["gain"] = estimate_gain(d["cube"], d["energy"])
    return d


def estimate_gain(cube, energy):
    """Detector counts per electron from channel-to-channel noise before the C K edge
    (same estimator as dtmicroscope-mcp/server.py)."""
    pre = energy < 280.0
    region = cube[:, :, pre] if pre.sum() >= 16 else cube[:, :, : max(8, cube.shape[-1] // 10)]
    mean = float(region.mean())
    if not np.isfinite(mean) or mean <= 1.0:
        return 1.0
    return float(np.clip(np.var(np.diff(region, axis=-1)) / 2.0 / mean, 0.05, 500.0))


def thin(spec, fraction, gain, rng, read_noise_e=3.0):
    """Shorter dwell on a recorded spectrum: binomial thinning of its electrons (as in server.py)."""
    if fraction >= 1.0 - 1e-12:
        return np.asarray(spec, float)
    n = np.floor(np.maximum(spec, 0.0) / gain).astype(np.int64)
    k = rng.binomial(n, fraction).astype(float) + rng.normal(0.0, read_noise_e * math.sqrt(1.0 - fraction), n.shape)
    return np.maximum(k * gain, 0.0)


def edge_value(spec, energy, edge):
    """One number per spectrum: what maps are made of and what the adaptive strategy sees."""
    if edge == "total":
        return float(np.sum(spec))
    m = sei_physics.measure_k_edges(energy, spec)
    if edge not in m:
        raise SystemExit("the cube's energy range %.0f-%.0f eV does not cover %s" % (energy[0], energy[-1], edge))
    return m[edge]["net_counts"]


class Coupled:
    """One dose-capped acquisition on one cube. visit() charges dose and records what the beam would have read."""

    def __init__(self, data, edge="C_K", dose_cap=10.0, cap_basis="average", current_pa=10.0, dwell_ms=None,
                 dwell_fraction=1.0, probe_a=2.0, pixel_nm=None, seed=0):
        self.d, self.edge, self.cap, self.basis = data, edge, float(dose_cap), cap_basis
        self.cube, self.energy = data["cube"], data["energy"]
        self.ny, self.nx, _ = self.cube.shape
        self.pixel_nm = pixel_nm or data.get("pixel_nm") or 20.0
        dwell_s = (dwell_ms / 1e3 if dwell_ms else data.get("dwell_s")) or 0.01
        self.current_pa, self.dwell_us, self.probe_a = float(current_pa), dwell_s * 1e6, float(probe_a)
        full = self.regimes(1.0, 1.0)                                  # whole-field raster at full dwell
        npix = self.ny * self.nx
        if cap_basis == "local":
            # every visited pixel gets the same spot dose whatever the pattern: only a shorter dwell lowers it
            self.fraction = min(float(dwell_fraction), self.cap / full.local_probe_dose_e_per_a2)
            self.budget = npix
        else:
            self.fraction = float(dwell_fraction)
            self.budget = int(math.floor(self.cap / (full.scan_averaged_dose_e_per_a2 * self.fraction / npix)))
        self.full = full
        self.rng = np.random.default_rng(seed)
        self.visits = np.zeros((self.ny, self.nx), int)
        self.values = {}                                               # (row, col) -> edge value at full-dwell scale

    def regimes(self, sampled, dwell_fraction):
        """sei_physics' two fluences for a square field with the cube's pixel step (area scales with ny * nx)."""
        side = math.sqrt(self.ny * self.nx)
        return sei_physics.compute_dose_regimes(self.current_pa, self.dwell_us, fov_nm=self.pixel_nm * side,
                                                scan_n=side, sampled_fraction=sampled, dwell_fraction=dwell_fraction,
                                                probe_fwhm_a=self.probe_a)

    @property
    def used(self):
        return int(self.visits.sum())

    def visit(self, rows, cols, fraction=None):
        f = self.fraction if fraction is None else fraction
        for r, c in zip(np.asarray(rows, int), np.asarray(cols, int)):
            if self.used >= self.budget:
                return
            self.visits[r, c] += 1
            if (r, c) not in self.values:
                spec = thin(self.cube[r, c], f, self.d["gain"], self.rng)
                self.values[(r, c)] = edge_value(spec, self.energy, self.edge) / f

    def reconstruct(self):
        ij = np.array(list(self.values))
        y = np.array(list(self.values.values()))
        ii, jj = np.mgrid[0:self.ny, 0:self.nx]
        try:
            out = griddata(ij, y, (ii, jj), method="linear")
        except Exception:                                              # fewer than 3 points, or all on one line
            out = np.full((self.ny, self.nx), np.nan)
        bad = ~np.isfinite(out)
        if bad.any():
            out[bad] = griddata(ij, y, (ii[bad], jj[bad]), method="nearest")
        return out


# ------------------------------------------------------------------------------------------------------- patterns
def path_to_pixels(u, v, ny, nx):
    """Normalised beam positions (u right, v down, each -1..1) -> cube pixel (rows, cols)."""
    rows = np.clip(((np.asarray(v) + 1) / 2 * ny).astype(int), 0, ny - 1)
    cols = np.clip(((np.asarray(u) + 1) / 2 * nx).astype(int), 0, nx - 1)
    return rows, cols


def pattern_path(pattern, n, ny, nx, seed=0, path_file=None):
    """(u, v) of n beam positions, in the order visited. The same numbers drive the SEM twin's external scan."""
    rng = np.random.default_rng(seed)
    R = sp.MAX_RADIUS_PX
    if pattern == "raster_lowdwell":
        ii, jj = np.mgrid[0:ny, 0:nx]
        return (jj.ravel() + 0.5) / nx * 2 - 1, (ii.ravel() + 0.5) / ny * 2 - 1
    if pattern == "random":
        f = rng.choice(ny * nx, size=min(n, ny * nx), replace=False)
        return (f % nx + 0.5) / nx * 2 - 1, (f // nx + 0.5) / ny * 2 - 1
    if pattern == "uniform":                                           # n points spread evenly over the field
        rows = max(1, int(round(math.sqrt(n * ny / nx))))
        rows = min(rows, ny)
        cols = min(max(1, n // rows), nx)
        ii, jj = np.meshgrid((np.arange(rows) + 0.5) / rows, (np.arange(cols) + 0.5) / cols, indexing="ij")
        return jj.ravel() * 2 - 1, ii.ravel() * 2 - 1
    if pattern == "spiral":
        r, c = sp.spiral(max(n, 2), R, max(1.0, math.sqrt(n / math.pi)), "clv")
    elif pattern == "lissajous":
        f = max(2, int(round(math.sqrt(n) / 2.2)))
        r, c = sp.lissajous(max(n, 2), R, f, f + 1)
    elif pattern == "path":                                            # a saved SEM scan: same path, n positions
        d = sp.load_scan(path_file)
        keep = np.linspace(0, len(d["row"]) - 1, max(n, 2)).astype(int)
        r, c, R = d["row"][keep], d["col"][keep], d["meta"]["radius_px"]
    else:
        raise SystemExit("unknown pattern %r" % pattern)
    return (c - sp.CENTRE[1]) / R, (r - sp.CENTRE[0]) / R


def run_adaptive(ex, strategy="edge", seed_fraction=0.3, rounds=8):
    """Sparse seed, then the strategy chooses where the rest of the dose goes. Strategy files are unchanged: they
    work on a square G x G grid, and cells outside a non-square cube are reported to them as already measured."""
    reconstruct, choose_next = strategies.load_strategy(strategy)
    G, state = max(ex.ny, ex.nx), {}
    outside = np.ones((G, G), bool)
    outside[: ex.ny, : ex.nx] = False
    budget = min(ex.budget, ex.ny * ex.nx)
    n_seed = max(4, int(round(seed_fraction * budget)))
    ex.visit(*path_to_pixels(*pattern_path("uniform", n_seed, ex.ny, ex.nx), ex.ny, ex.nx))
    scale = 255.0 / max(float(np.percentile(np.abs(list(ex.values.values())), 99)), 1e-9)
    batch = max(1, (budget - ex.used) // rounds)
    while ex.used < budget:
        ij = np.array(list(ex.values))
        y = np.array(list(ex.values.values())) * scale                 # about 0..255, what strategies expect
        mean, std = reconstruct(ij, y, G, state)
        measured = outside.copy()
        measured[ij[:, 0], ij[:, 1]] = True
        k = min(batch, budget - ex.used, int((~measured).sum()))
        if k <= 0:
            break
        picks = np.asarray(choose_next(mean, std, measured, k, state), int)
        ex.visit(picks // G, picks % G)


# -------------------------------------------------------------------------------------------------------- scoring
def reference_map(data, edge):
    c = data["cube"]
    return np.array([[edge_value(c[r, k], data["energy"], edge) for k in range(c.shape[1])]
                     for r in range(c.shape[0])])


def run(data, pattern, ref=None, strategy="edge", path_file=None, seed=0, kv=200.0, temp_k=100.0, **settings):
    """One pattern under the dose cap -> (row of numbers, reconstruction, visit map)."""
    ex = Coupled(data, seed=seed, **settings)
    npix = ex.ny * ex.nx
    if ex.budget < 3:
        raise SystemExit("dose cap %.3g e-/A^2 allows %d samples (one full-dwell raster is %.3g): raise the cap or "
                         "lower --dwell-fraction / --current-pa" % (ex.cap, ex.budget,
                                                                    ex.full.scan_averaged_dose_e_per_a2))
    electrons = ex.full.electrons_per_sampled_pixel * ex.fraction
    if electrons < 100:
        raise SystemExit("this cap leaves %.3g electrons per spectrum, too few to measure an edge. Under a local cap "
                         "a small probe is the limit: widen it (--probe-a, up to the pixel step %.0f A) or raise the "
                         "cap" % (electrons, ex.pixel_nm * 10))
    if pattern == "adaptive":
        run_adaptive(ex, strategy)
    else:
        fraction = ex.fraction
        if pattern == "raster_lowdwell" and ex.basis == "average":     # same dose, spread over every pixel
            fraction = min(1.0, ex.cap / ex.full.scan_averaged_dose_e_per_a2)
            ex.budget = npix
        u, v = pattern_path(pattern, min(ex.budget, npix) if pattern != "path" else ex.budget, ex.ny, ex.nx, seed,
                            path_file)
        ex.visit(*path_to_pixels(u, v, ex.ny, ex.nx), fraction=fraction)
        ex.fraction = fraction
    rec = ex.reconstruct()
    ref = reference_map(data, ex.edge) if ref is None else ref
    d_avg = ex.full.scan_averaged_dose_e_per_a2 * ex.fraction * ex.used / npix
    d_local = ex.full.local_probe_dose_e_per_a2 * ex.fraction
    damage = sei_physics.evaluate_phase_ratios(d_avg, kv=kv, temp_k=temp_k)
    span = float(ref.max() - ref.min()) or 1.0
    row = {"cube": data["name"], "pattern": pattern, "edge": ex.edge, "samples": ex.used,
           "pixels_covered": round(len(ex.values) / npix, 3), "dwell_fraction": round(ex.fraction, 4),
           "dose_avg_e_A2": round(d_avg, 3), "dose_local_e_A2": round(d_local, 1),
           "dose_local_max_e_A2": round(d_local * int(ex.visits.max()), 1),
           "organic_damage_at_avg_dose": damage["damage_fraction_by_phase"]["organic"],
           "nrmse": round(float(np.sqrt(np.mean((rec - ref) ** 2))) / span, 4),
           "pearson_r": round(float(np.corrcoef(rec.ravel(), ref.ravel())[0, 1]), 3) if np.std(rec) > 0 else 0.0}
    return row, rec, ex.visits


def panel(images, scale=8):
    """Side-by-side grey uint8 picture of equally sized maps, for PNG output and the workbench."""
    lo, hi = np.percentile(images[0], [1, 99])
    out = []
    for i, a in enumerate(images):
        a = np.asarray(a, float)
        a = a / max(a.max(), 1) * 255 if i == len(images) - 1 else (a - lo) / max(hi - lo, 1e-9) * 255
        a = np.kron(np.clip(a, 0, 255).astype(np.uint8), np.ones((scale, scale), np.uint8))
        out += [a, np.full((a.shape[0], scale), 255, np.uint8)]
    return np.hstack(out[:-1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cube", nargs="+", default=["945"], help="session id(s), path or wildcard")
    ap.add_argument("--pattern", default="all", help="all | path | " + " | ".join(PATTERNS))
    ap.add_argument("--path", help="--pattern path: a scan .npz saved by the SEM twin scripts")
    ap.add_argument("--strategy", default="edge", help="adaptive: edge | maximin | random | a strategy .py file")
    ap.add_argument("--edge", default="C_K", choices=EDGES)
    ap.add_argument("--dose-cap", type=float, default=10.0, help="e-/A^2")
    ap.add_argument("--cap-basis", default="average", choices=["average", "local"],
                    help="what the cap limits: field-averaged fluence, or the dose under the probe spot")
    ap.add_argument("--current-pa", type=float, default=10.0, help="ASSUMED probe current; not read from the cube")
    ap.add_argument("--probe-a", type=float, default=2.0, help="probe diameter in Angstrom (sets the local dose)")
    ap.add_argument("--dwell-ms", type=float, default=None, help="default: the cube's exposure time")
    ap.add_argument("--dwell-fraction", type=float, default=1.0, help="shorter dwell per point buys more points")
    ap.add_argument("--kv", type=float, default=200.0)
    ap.add_argument("--temp-k", type=float, default=100.0)
    ap.add_argument("--seeds", type=int, default=3, help="repeat and average")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    patterns = PATTERNS if a.pattern == "all" else [a.pattern]
    out = Path(a.out or ROOT / "results" / ("coupled_scan_" + time.strftime("%Y%m%d-%H%M%S")))
    out.mkdir(parents=True, exist_ok=True)
    table = []
    for spec in a.cube:
        data = load_cube(spec)
        if "held_out" in str(data["path"]):
            print("note: %s is a HELD-OUT session; do not tune settings on it (CLAUDE.md)" % data["name"])
        ref = reference_map(data, a.edge)
        for pattern in patterns:
            runs = [run(data, pattern, ref, strategy=a.strategy, path_file=a.path, seed=s, kv=a.kv, temp_k=a.temp_k,
                        edge=a.edge, dose_cap=a.dose_cap, cap_basis=a.cap_basis, current_pa=a.current_pa,
                        dwell_ms=a.dwell_ms, dwell_fraction=a.dwell_fraction,
                        probe_a=a.probe_a) for s in range(a.seeds)]
            row, rec, visits = runs[0]
            for key in ("nrmse", "pearson_r"):
                row[key] = round(float(np.mean([r[0][key] for r in runs])), 4)
            table.append(row)
            np.savez_compressed(out / ("%s_%s.npz" % (data["name"], pattern)), reconstruction=rec, reference=ref,
                                visits=visits)
            try:
                import cv2
                cv2.imwrite(str(out / ("%s_%s.png" % (data["name"], pattern))), panel([ref, rec, visits]))
            except ImportError:
                pass
            print("%-7s %-16s samples %5d  cover %.2f  dwell %.3g  D_avg %6.2f  D_local %.2g  NRMSE %.3f  r %.3f" % (
                row["cube"], pattern, row["samples"], row["pixels_covered"], row["dwell_fraction"],
                row["dose_avg_e_A2"], row["dose_local_e_A2"], row["nrmse"], row["pearson_r"]))
    (out / "summary.json").write_text(json.dumps({"args": vars(a), "rows": table}, indent=2), encoding="utf-8")
    print("saved to %s" % out)


if __name__ == "__main__":
    main()
