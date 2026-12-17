"""
Adaptive sparse scanning scaffold: measure a few points, reconstruct, decide where to measure next, repeat.
The reconstruction and the choice of the next points are pluggable (strategies.py); this file is the loop around them.

Rigs (where measurements come from):
  twin    the SEM twin's emulated NI card (TwinDaqScan), needs the twin running. Run with the twin's venv python:
              <twin venv python> -I adaptive_scan.py --rig twin --strategy maximin
  replay  a saved scan's `reference` image (from run_scan_demo.py / the workbench plugin) plus Gaussian noise.
          No twin needed, fast, good for developing the reconstruction:
              python adaptive_scan.py --rig replay --data results/data/spiral_clv.npz --strategy maximin

Every measurement is taken at the centre of a cell of a G x G grid over the scan square (cell i, j = row, column),
so the reference raster, the seed designs and the adaptive points all live on the same grid.

Dose accounting: the twin has no beam-damage model, so the loop reports proxies (samples, fraction of the full raster,
total dwell, electrons per sample, probe size against cell pitch). The reference raster (needed to score PSNR) is a
FULL-dose scan: it is for evaluation only and is reported separately.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scanpatterns as sp
import strategies

E_CHARGE = 1.602176634e-19


# ----------------------------------------------------------------------------------------------------- rigs
def twin_window_rotation(m, twin_src):
    """Rotation (radians) the twin's external scan needs pre-compensated for small off-centre windows.

    Twin quirk: its full-frame renderer rotates scan positions by the scan calibration (offset_deg, signs), but the
    external-scan path moves a small window by the UNrotated offset, so a window away from the centre lands in the
    wrong place (170.7 deg off on this twin). Asking for the window at the rotated position fixes it."""
    import re
    ymls = sorted((Path(twin_src) / "instruments").glob("*_calibration.yaml"))
    line = next((l for f in ymls for l in f.read_text(encoding="utf-8", errors="replace").splitlines()
                 if re.match(r"\s*scan:\s*\{", l)), None)
    if line is None:
        raise SystemExit("no scan calibration found in %s/instruments; pass --window-rotation-deg" % twin_src)
    g = lambda k: float(re.search(k + r":\s*(-?[0-9.]+)", line).group(1))
    if "mirror: true" in line:
        raise SystemExit("the twin's scan calibration mirrors the image; not supported, pass --window-rotation-deg")
    rot_on = m.Get("DP_SCAN_ROT", 0)[1] == "On"
    scanrot = float(m.Get("AP_SCANROTATION", 0)[1]) if rot_on else 0.0
    stage_r = float(m.Get("AP_STAGE_AT_R", 0)[1])
    phi_cal = -math.radians(g("rotation_sign") * scanrot + g("stage_r_sign") * stage_r + g("offset_deg"))
    phi_ext = -math.radians(scanrot + stage_r)
    return phi_cal - phi_ext


class TwinRig:
    """Point measurements through the twin's emulated NI card, one call per point.

    The twin sizes its render pixel from the number of positions in a call, so scattered points sent together come
    back blurred. The smallest call it renders exactly is a 2 x 2 mini-raster one frame pixel apart (a lone point
    crashes its renderer); the first sample of each is the measurement, the other three are dummies (the twin's
    dose for a point is therefore 4 samples; a real scanner would not need them). See twin_window_rotation()."""

    def __init__(self, m, rate, rotation):
        self.m, self.rate, self.rot = m, rate, rotation

    def measure(self, rows, cols):
        c, s = math.cos(self.rot), math.sin(self.rot)
        off_r, off_c = np.array([0, 0, 1, 1.0]), np.array([0, 1, 0, 1.0])
        m, out = self.m, np.empty(len(rows))
        v = sp.to_volts(rows[:1], cols[:1])
        m.TwinDaqPark(float(v[0, 0]), float(v[1, 0]))
        m.TwinDaqBlanker(False)
        try:
            for k in range(len(rows)):
                u, vv = cols[k] - sp.CENTRE[1] + 0.5, sp.CENTRE[0] - rows[k] - 0.5     # minus the first pixel's offset
                cu, cv = c * u - s * vv, s * u + c * vv                                # window centre, rotated
                volts = sp.to_volts(sp.CENTRE[0] - 0.5 - cv + off_r, sp.CENTRE[1] + cu - 0.5 + off_c)
                out[k] = sp.volts_to_grey(m.TwinDaqScan(volts.astype(np.float32), self.rate, ["ai0"])[0, 0])
        finally:
            m.TwinDaqBlanker(True)
        return out


class ReplayRig:
    """'Measures' a stored G x G reference image at the cell containing each position, adding Gaussian noise."""

    def __init__(self, ref, radius_px, noise, seed=0):
        self.ref, self.R, self.noise = np.asarray(ref, float), radius_px, noise
        self.rng = np.random.default_rng(seed)

    def measure(self, rows, cols):
        G = self.ref.shape[0]
        gi, gj = sp._grid_index(np.asarray(rows), np.asarray(cols), self.R, G)
        i, j = np.clip(np.round(gi).astype(int), 0, G - 1), np.clip(np.round(gj).astype(int), 0, G - 1)
        return self.ref[i, j] + self.rng.normal(0.0, self.noise, len(i))


# ------------------------------------------------------------------------------------------------- helpers
def cell_positions(G, R):
    """Flat (row, col) frame-pixel positions of all G*G cell centres, index = i * G + j."""
    return sp.raster(G, R)


def nn_order(rc, start):
    """Greedy nearest-neighbour visiting order of the points rc (k, 2) starting near `start`: shorter beam travel."""
    k = len(rc)
    left = np.ones(k, bool)
    cur = np.asarray(start, float)
    order = np.empty(k, int)
    for t in range(k):
        d = ((rc - cur) ** 2).sum(1)
        d[~left] = np.inf
        n = int(d.argmin())
        order[t], left[n], cur = n, False, rc[n]
    return order


def seed_cells(design, n, G, R, rng):
    """Flat cell indices of the initial sparse design (about n cells)."""
    if design == "random":
        return rng.choice(G * G, size=n, replace=False)
    if design == "uniform":                                          # regular sub-grid
        s = max(1, int(round(math.sqrt(G * G / n))))
        ii, jj = np.mgrid[s // 2:G:s, s // 2:G:s]
        return (ii * G + jj).ravel()
    if design == "spiral":
        r, c = sp.spiral(n, R, math.sqrt(n / math.pi), "clv")
    elif design == "lissajous":
        f = max(2, int(round(math.sqrt(n) / 2.2)))                   # frequencies scale with the budget
        fx, fy = f, (f + 2 if math.gcd(f, f + 2) == 1 else f + 1)
        r, c = sp.lissajous(n, R, fx, fy)
    else:
        raise ValueError("seed design must be spiral, lissajous, random or uniform")
    gi, gj = sp._grid_index(r, c, R, G)
    i, j = np.clip(np.round(gi).astype(int), 0, G - 1), np.clip(np.round(gj).astype(int), 0, G - 1)
    return np.unique(i * G + j)


class Experiment:
    def __init__(self, rig, G, R, rate, info):
        self.rig, self.G, self.R, self.rate, self.info = rig, G, R, rate, info
        self.rows, self.cols = cell_positions(G, R)
        self.measured = np.zeros((G, G), bool)
        self.flat, self.vals, self.rnd = [], [], []                  # acquisition order
        self.travel_px = 0.0
        self.last = np.array(sp.CENTRE)

    def measure(self, cells, round_no):
        cells = np.asarray(cells, int)
        if len(cells) != len(np.unique(cells)) or self.measured.ravel()[cells].any():
            raise ValueError("strategy returned duplicate or already measured cells")
        rc = np.column_stack([self.rows[cells], self.cols[cells]])
        order = nn_order(rc, self.last)
        cells, rc = cells[order], rc[order]
        vals = self.rig.measure(rc[:, 0], rc[:, 1])
        self.travel_px += float(np.hypot(*(np.diff(np.vstack([self.last, rc]), axis=0)).T).sum())
        self.last = rc[-1]
        self.measured.ravel()[cells] = True
        self.flat += list(cells)
        self.vals += list(np.asarray(vals, float))
        self.rnd += [round_no] * len(cells)

    def ij(self):
        f = np.asarray(self.flat, int)
        return np.column_stack([f // self.G, f % self.G])

    def dose(self):
        n, G = len(self.flat), self.G
        d = {"samples": n, "fraction_of_raster": n / float(G * G), "dwell_total_s": n / self.rate,
             "travel_px": self.travel_px}
        i = self.info
        if i.get("probe_current_A"):
            d["electrons_per_sample"] = i["probe_current_A"] / self.rate / E_CHARGE
            d["electrons_total"] = d["electrons_per_sample"] * n
        if i.get("probe_size_m") and i.get("cell_pitch_m"):
            d["cell_pitch_over_probe"] = i["cell_pitch_m"] / i["probe_size_m"]
        return d


# ----------------------------------------------------------------------------------------------------- main
def label(img, text):
    import cv2
    out = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    cv2.putText(out, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rig", choices=["twin", "replay"], default="twin")
    ap.add_argument("--data", help="replay: a save_scan() .npz that contains a `reference` image")
    ap.add_argument("--noise", type=float, default=7.5, help="replay: noise sigma in grey levels "
                    "(7.5 is about one twin frame at 500 kS/s, 20 kx)")
    ap.add_argument("--strategy", default="maximin", help="maximin | edge | random | path to a .py strategy")
    ap.add_argument("--grid", type=int, default=256)
    ap.add_argument("--radius", type=float, default=None, help="scan half-width in frame pixels. Default: 128 on the "
                    "twin (with --grid 256 one cell = one frame pixel, the size the twin's point measurements resolve), "
                    "the saved file's value for replay")
    ap.add_argument("--window-rotation-deg", type=float, default=None,
                    help="twin: override the automatic off-centre window compensation (see twin_window_rotation)")
    ap.add_argument("--rate", type=float, default=5e5, help="samples/s (twin; also used for dwell accounting)")
    ap.add_argument("--seed-design", default="spiral", choices=["spiral", "lissajous", "random", "uniform"])
    ap.add_argument("--seed-frac", type=float, default=0.03, help="initial sparse scan, fraction of G*G")
    ap.add_argument("--budget-frac", type=float, default=0.15, help="stop at this fraction of G*G samples")
    ap.add_argument("--batch", type=int, default=256, help="cells measured per round")
    ap.add_argument("--reps", type=int, default=4, help="twin: raster frames averaged for the reference (0: none)")
    ap.add_argument("--rng-seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--twin-src", default=None)
    a = ap.parse_args()

    reconstruct, choose_next = strategies.load_strategy(a.strategy)
    rng = np.random.default_rng(a.rng_seed)
    G, R = a.grid, (a.radius or 128.0)
    info, ref, m = {}, None, None

    if a.rig == "replay":
        if not a.data:
            sys.exit("--rig replay needs --data <scan.npz with a reference image>")
        d = sp.load_scan(a.data)
        if "reference" not in d:
            sys.exit("%s has no reference image" % a.data)
        ref, R = d["reference"], float(d["meta"]["radius_px"])
        G = ref.shape[0]
        rig = ReplayRig(ref, R, a.noise, a.rng_seed)
        info = {"cell_pitch_m": (d["meta"].get("frame_pixel_m") or float("nan")) * 2 * R / G}
    else:
        from run_scan_demo import find_twin_src
        twin_src = a.twin_src or find_twin_src()
        sys.path.insert(0, twin_src)
        from sem_twin.client import Dispatch
        m = Dispatch("CZ.EMApiCtrl.1")
        m.InitialiseRemoting()
        fw = float(m.Get("AP_WIDTH", 0)[1])
        info = {"probe_current_A": float(m.Get("AP_IPROBE", 0)[1]), "probe_size_m": float(m.Get("AP_PROBE_SIZE", 0)[1]),
                "field_width_m": fw, "cell_pitch_m": fw / sp.NPX_X * 2 * R / G, "magnification": float(m.Get("AP_MAG", 0)[1])}
        rot = (math.radians(a.window_rotation_deg) if a.window_rotation_deg is not None
               else twin_window_rotation(m, twin_src))
        pitch_px = 2 * R / G
        if abs(pitch_px - 1.0) > 0.05:
            print("note: cell pitch is %.2f frame pixels. The twin's point measurements resolve 1 pixel, while the "
                  "reference raster is averaged over a cell, so PSNR against it is pessimistic. Use --grid 256 "
                  "--radius 128 for a like-for-like comparison." % pitch_px)
        print("twin window compensation: rotate off-centre windows by %.2f deg" % math.degrees(rot))
        rig = TwinRig(m, a.rate, rot)

    out = Path(a.out or HERE / "results" / ("adaptive_%s_%s" % (Path(a.strategy).stem, time.strftime("%Y%m%d-%H%M%S"))))
    out.mkdir(parents=True, exist_ok=True)
    state, history = {}, []
    t0 = time.time()
    try:
        if m is not None:
            sp.begin_external(m)
            if a.reps > 0:                                           # full-dose reference: evaluation only
                rr, rc = sp.raster(G, R)
                ref = np.mean([sp.daq_frame(m, rr, rc, a.rate).reshape(G, G) for _ in range(a.reps)], axis=0)
        ex = Experiment(rig, G, R, a.rate, info)
        n_seed, budget = int(a.seed_frac * G * G), int(a.budget_frac * G * G)
        ex.measure(seed_cells(a.seed_design, n_seed, G, R, rng), 0)
        rnd = 0
        while True:
            ij, y = ex.ij(), np.asarray(ex.vals)
            mean, std = reconstruct(ij, y, G, state)
            rec = dict(ex.dose(), round=rnd)
            if ref is not None:
                rec["psnr_db"] = sp.psnr(mean, ref)
            history.append(rec)
            print("round %2d  samples %6d (%.1f%% of raster)  %s" % (
                rnd, rec["samples"], 100 * rec["fraction_of_raster"],
                "PSNR %.2f dB" % rec["psnr_db"] if "psnr_db" in rec else ""))
            if len(ex.flat) >= budget:
                break
            k = min(a.batch, budget - len(ex.flat))
            rnd += 1
            ex.measure(choose_next(mean, std, ex.measured.copy(), k, state), rnd)
    finally:
        if m is not None:
            sp.end_external(m)                                       # always give the scan back to SmartSEM

    f = np.asarray(ex.flat, int)
    sp.save_scan(out / "measurements.npz", ex.rows[f], ex.cols[f], np.asarray(ex.vals), a.rate, R,
                 "adaptive_" + Path(a.strategy).stem, vars(a), field_width_m=info.get("field_width_m"),
                 magnification=info.get("magnification"), reference=ref, images=False)
    np.save(out / "reconstruction.npy", mean)                        # the strategy's own result, not a re-interpolation
    np.save(out / "uncertainty.npy", std)
    if ref is not None:
        np.save(out / "reference.npy", ref)
    np.savez_compressed(out / "state.npz", flat=f, vals=np.asarray(ex.vals), round=np.asarray(ex.rnd), mean=mean, std=std)
    (out / "history.json").write_text(json.dumps({"args": vars(a), "history": history, "info": info}, indent=2, default=float))
    try:
        import cv2
        pts = np.zeros((G, G), np.uint8)
        pts.ravel()[f] = 255
        sd = 255 * std / max(float(std.max()), 1e-9)
        tiles = [label(ref if ref is not None else np.zeros((G, G)), "reference"), label(mean, "reconstruction"),
                 label(sd, "uncertainty"), label(pts, "measured cells")]
        cv2.imwrite(str(out / "result.png"), np.hstack(tiles))
    except ImportError:
        pass
    print("\n%d samples (%.1f%% of a %dx%d raster) in %.1f s; saved to %s" % (
        len(f), 100.0 * len(f) / (G * G), G, G, time.time() - t0, out))
    if "electrons_total" in history[-1]:
        print("dose proxy: %.3g electrons/sample, %.3g total; cell pitch / probe = %.1f" % (
            history[-1]["electrons_per_sample"], history[-1]["electrons_total"], history[-1].get("cell_pitch_over_probe", float("nan"))))


if __name__ == "__main__":
    main()
