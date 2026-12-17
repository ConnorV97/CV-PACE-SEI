"""Every algorithm, both steering modes, at low total dose.

A budget here is the MEAN dwell per pixel as a share of the recorded dwell (1 % to 10 %), the same definition for
every cube. The per-pixel cap is unchanged (0.5 x organic Dc, or half the recorded dwell if that is smaller).

    python src/adaptive_dose/low_budget.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import evaluate                    # noqa: E402
import event_dwell                 # noqa: E402
import gp_ucb                      # noqa: E402
import multipass                   # noqa: E402
import raster_lowdwell             # noqa: E402
import scout_refine                # noqa: E402
import steer                       # noqa: E402
import replay                      # noqa: E402
from replay import Replay          # noqa: E402

CUBES = ["936", "945", "964", "1385", "1422"]
DEFAULT_BUDGETS = [0.01, 0.02, 0.03, 0.05, 0.075, 0.10]
ARMS = [raster_lowdwell, scout_refine, multipass, event_dwell, gp_ucb]
SEEDS, CAP_DC = 5, 0.5


def main():
    # other budgets can be given in percent, read noise as read=3: python low_budget.py read=3 6 7 8 9
    READ_E = next((float(v[5:]) for v in sys.argv[1:] if v.startswith("read=")), 0.0)
    PICKED = [v for v in sys.argv[1:] if not v.startswith("read=")]
    replay.READ_NOISE_E = READ_E
    BUDGETS = [float(v) / 100 for v in PICKED] or DEFAULT_BUDGETS
    out = HERE.parent.parent / "results" / ("low_budget_" + time.strftime("%Y%m%d-%H%M%S") + ("_extra" if PICKED else "") + ("_read%g" % READ_E if READ_E else ""))
    out.mkdir(parents=True)
    rows = []
    for cube in CUBES:
        cap = Replay(cube, CAP_DC, 0.5).cap                       # in shares of the recorded dwell
        for dwell in BUDGETS:
            for mode in ("carbon", "spectrum"):
                steer.MODE = mode
                for arm in ARMS:
                    if arm is raster_lowdwell and mode == "spectrum":
                        continue                                  # raster makes no decisions: same in both modes
                    runs = []
                    for seed in range(SEEDS):
                        rp = Replay(cube, CAP_DC, dwell / cap, seed=seed)
                        info = arm.acquire(rp)
                        assert rp.fraction.max() <= rp.cap + 1e-9 and rp.spent <= rp.budget + 1e-6, "dose limit broken"
                        assert (rp.left >= 0).all(), "counts reused"
                        d = evaluate.dose(rp)
                        runs.append((evaluate.score(rp, True)[0], evaluate.score(rp, False)[0], d["max_dose_dc"],
                                     d["coverage"], info["adaptive_share"], d["electrons_per_visited"], d["budget_used"]))
                    m = np.mean(runs, axis=0)
                    row = {"cube": cube, "dwell": dwell, "steer": mode, "arm": arm.NAME, "spec": m[0], "spec_raw": m[1],
                           "max_dose_dc": m[2], "coverage": m[3], "adaptive_share": m[4], "electrons": m[5],
                           "budget_used": m[6], "runs_spec": [float(r[0]) for r in runs]}
                    rows.append(row)
                    print("%-4s %4.1f%% %-8s %-18s PCA8 %.4f  none %.4f  peak %.2f Dc  cover %.2f  adaptive %.2f  used %.2f"
                          % (cube, 100 * dwell, mode, arm.NAME, m[0], m[1], m[2], m[3], m[4], m[6]), flush=True)
            (out / "low_budget.json").write_text(json.dumps(rows, indent=1))
    print("saved to %s" % out)
    plot(out)


def plot(out):
    """Error against dose for every method, per cube."""
    import demo
    demo.curves(out, "low_budget.json")


if __name__ == "__main__":
    main()
