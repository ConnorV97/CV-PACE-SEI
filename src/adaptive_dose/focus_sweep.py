"""Low-dwell raster, multi-pass and scout + boundary refine only, scored on the carbon map AND the spectra, each
with and without PCA8, at 1-10 % dose, without and with 3 e- read noise.

    python src/adaptive_dose/focus_sweep.py <out folder> replay|damage <cube or scenario> ...
        [steer=carbon|spectrum] [seeds=5] [budgets=1,10]

Restarting with the same out folder keeps the doses already finished and computes only the rest.
Carbon map error = NRMSE (RMSE / 1st-99th percentile range of the reference map), PCA8 = pca8.py (carbon window).
Spectrum error = relative L2 of the whole cube, PCA8 = Moha's (pca8_full.py).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import replay                      # noqa: E402
import damage_replay               # noqa: E402
import edge_signal                 # noqa: E402
import evaluate                    # noqa: E402
import multipass                   # noqa: E402
import pca8                        # noqa: E402
import raster_lowdwell             # noqa: E402
import scout_refine                # noqa: E402
import steer                       # noqa: E402

BUDGETS = [d / 100 for d in range(1, 11)]
ARMS = [raster_lowdwell, scout_refine, multipass]
READ, SEEDS = [0.0, 3.0], 5


def make(twin, name, dwell, seed):
    if twin == "damage":
        return damage_replay.DamageReplay(name, 0.5, dwell, seed=seed)
    cap = replay.Replay(name, 0.5, 0.5).cap
    return replay.Replay(name, 0.5, dwell / cap, seed=seed)


def carbon_map(rp, use_pca):
    """-> (NRMSE, map). Every method here visits every pixel."""
    idx, rates = rp.sampled()
    assert len(idx) == rp.npix
    if use_pca:
        rates, _ = pca8.denoise(rates, rp.fraction, rp.energy)
    ref = edge_signal.net_edge(rp.reference, rp.energy)
    rec = edge_signal.net_edge(rates, rp.energy)
    lo, hi = np.percentile(ref, [1, 99])
    return float(np.sqrt(np.mean((rec - ref) ** 2)) / max(hi - lo, 1e-9)), rec.reshape(rp.ny, rp.nx)


def run(twin, name, arm, read, dwell, seed):
    replay.READ_NOISE_E = read
    rp = make(twin, name, dwell, seed)
    arm.acquire(rp)
    assert rp.fraction.max() <= rp.cap + 1e-9 and rp.spent <= rp.budget + 1e-6, "dose limit broken"
    out = {"cmap_pca": carbon_map(rp, True)[0], "cmap_raw": carbon_map(rp, False)[0],
           "spec_pca": evaluate.score(rp, True)[0], "spec_raw": evaluate.score(rp, False)[0],
           "max_dose_dc": evaluate.dose(rp)["max_dose_dc"]}
    if twin == "damage":
        out.update(rp.damage())
    return out


def main():
    out, twin = Path(sys.argv[1]), sys.argv[2]
    out.mkdir(parents=True, exist_ok=True)
    if "steer=spectrum" in sys.argv:                 # default is carbon steering
        steer.MODE = "spectrum"
    opts = dict(a.split("=", 1) for a in sys.argv[3:] if "=" in a)     # seeds=20 budgets=1,10
    seeds = int(opts.get("seeds", SEEDS))
    budgets = [float(v) / 100 for v in opts["budgets"].split(",")] if "budgets" in opts else BUDGETS
    for name in [a for a in sys.argv[3:] if "=" not in a]:
        path = out / ("%s_%s.json" % (twin, name))
        rows, t0 = json.loads(path.read_text()) if path.exists() else [], time.time()
        done = {round(r["dwell"], 4) for r in rows if len(r["runs_cmap_pca"]) == seeds}
        rows = [r for r in rows if round(r["dwell"], 4) in done]
        for dwell in budgets:
            if round(dwell, 4) in done:
                continue
            for read in READ:
                for arm in ARMS:
                    runs = [run(twin, name, arm, read, dwell, s) for s in range(seeds)]
                    rows.append({"twin": twin, "cube": name, "dwell": dwell, "read": read, "arm": arm.NAME,
                                 **{k: float(np.mean([r[k] for r in runs])) for k in runs[0]},
                                 "runs_cmap_raw": [r["cmap_raw"] for r in runs],
                                 "runs_cmap_pca": [r["cmap_pca"] for r in runs],
                                 "runs_spec_pca": [r["spec_pca"] for r in runs]})
            path.write_text(json.dumps(rows, indent=1))
            print("%s %s budget %.1f%% done, %.0f s" % (twin, name, 100 * dwell, time.time() - t0), flush=True)
    plot(out)
    print("finished")


def plot(out):
    """Spectrum error against dose, one figure per cube, written next to the results."""
    import demo
    demo.curves(out, "*.json", "spec_pca")


if __name__ == "__main__":
    main()
