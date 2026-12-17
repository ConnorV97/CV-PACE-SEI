"""The low-dose test on the damage twin: every algorithm, both steering modes, 1-10 % budgets, with and without
detector read noise. One process per scenario, run them side by side:

    python src/adaptive_dose/damage_sweep.py <out folder> <scenario> [<scenario> ...] [seeds=5]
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
import evaluate                    # noqa: E402
import event_dwell                 # noqa: E402
import gp_ucb                      # noqa: E402
import multipass                   # noqa: E402
import raster_lowdwell             # noqa: E402
import scout_refine                # noqa: E402
import steer                       # noqa: E402

BUDGETS = [0.01, 0.02, 0.03, 0.05, 0.06, 0.07, 0.075, 0.08, 0.09, 0.10]
ARMS = [raster_lowdwell, scout_refine, multipass, event_dwell, gp_ucb]
READ = [0.0, 3.0]


def run(name, arm, mode, read, dwell, seed):
    replay.READ_NOISE_E, steer.MODE = read, mode
    rp = damage_replay.DamageReplay(name, 0.5, dwell, seed=seed)
    info = arm.acquire(rp)
    assert rp.fraction.max() <= rp.cap + 1e-9 and rp.spent <= rp.budget + 1e-6, "dose limit broken"
    d = evaluate.dose(rp)
    return {"spec": evaluate.score(rp, True)[0], "spec_raw": evaluate.score(rp, False)[0],
            "max_dose_dc": d["max_dose_dc"], "coverage": d["coverage"], "adaptive_share": info["adaptive_share"],
            "budget_used": d["budget_used"], **rp.damage()}


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    seeds = next((int(a[6:]) for a in sys.argv[2:] if a.startswith("seeds=")), 5)
    for name in [a for a in sys.argv[2:] if not a.startswith("seeds=")]:
        rows, t0 = [], time.time()
        for dwell in BUDGETS:
            for read in READ:
                for mode in ("carbon", "spectrum"):
                    for arm in ARMS:
                        if arm is raster_lowdwell and mode == "spectrum":
                            continue
                        runs = [run(name, arm, mode, read, dwell, s) for s in range(seeds)]
                        row = {"cube": name, "dwell": dwell, "read": read, "steer": mode, "arm": arm.NAME,
                               **{k: float(np.mean([r[k] for r in runs])) for k in runs[0]},
                               "runs_spec": [r["spec"] for r in runs]}
                        rows.append(row)
            (out / ("damage_%s.json" % name)).write_text(json.dumps(rows, indent=1))
            print("%s budget %.1f%% done, %d rows, %.0f s" % (name, 100 * dwell, len(rows), time.time() - t0), flush=True)
    plot(out)
    print("finished")


def plot(out):
    """Error against dose for every method, one figure per scenario."""
    import demo
    demo.curves(out, "damage_*.json")


if __name__ == "__main__":
    main()
