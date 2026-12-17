"""Runs every scanning algorithm under the same dose cap and total dose and writes diagnostics.

    python src/adaptive_dose/run_compare.py                       training cubes 945, 936, 964
    python src/adaptive_dose/run_compare.py --cubes 1385 1422 --final      held out: run once, settings frozen
"""
import argparse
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
from replay import POOL, Replay    # noqa: E402

ARMS = [raster_lowdwell, scout_refine, multipass, event_dwell, gp_ucb]
HELD_OUT = {"1385", "1422"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cubes", nargs="+", default=["945", "936", "964"])
    ap.add_argument("--caps", nargs="+", type=float, default=[0.5, 0.25], help="per-pixel cap, x organic Dc")
    ap.add_argument("--budgets", nargs="+", type=float, default=[0.5, 0.25], help="mean dose per pixel / cap")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--current-pa", type=float, default=10.0)
    ap.add_argument("--final", action="store_true", help="required to touch the held-out cubes")
    ap.add_argument("--steer", choices=["carbon", "spectrum"], default="carbon")
    a = ap.parse_args()
    steer.MODE = a.steer
    if HELD_OUT & set(a.cubes) and not a.final:
        sys.exit("1385 and 1422 are held out: add --final once the settings are frozen")

    out = HERE.parent.parent / "results" / ("adaptive_dose_" + time.strftime("%Y%m%d-%H%M%S") + "_" + a.steer)
    out.mkdir(parents=True, exist_ok=True)
    rows, maps, done = [], {}, set()
    for cube in a.cubes:
        for cap in a.caps:
            probe = Replay(cube, cap, 0.5, a.current_pa)
            key = (cube, round(probe.cap, 6))
            if key in done:                                       # two requested caps can both hit the pool limit
                print("%s cap %.2f: same effective cap as before (limited by the recorded dwell), skipped" % (cube, cap))
                continue
            done.add(key)
            eff = probe.cap * probe.dose_per_fraction / probe.dc
            for budget in a.budgets:
                print("== cube %s  cap %.2f Dc (effective %.2f)  budget %.2f of cap" % (cube, cap, eff, budget))
                for arm in ARMS:
                    runs = []
                    for seed in range(a.seeds):
                        t0 = time.time()
                        rp = Replay(cube, cap, budget, a.current_pa, seed=seed)
                        info = arm.acquire(rp)
                        raw, _ = evaluate.score(rp, use_pca=False)
                        pca, err_map = evaluate.score(rp, use_pca=True)
                        assert rp.fraction.max() <= rp.cap + 1e-9 and rp.spent <= rp.budget + 1e-6, "dose limit broken"
                        assert (rp.left >= 0).all() and rp.fraction.max() <= POOL + 1e-9, "counts reused"
                        runs.append({**info, **evaluate.dose(rp), "spec_raw": raw, "spec": pca,
                                     "seconds": time.time() - t0})
                        if seed == 0 and cap == a.caps[0] and budget == a.budgets[0]:
                            maps.setdefault(cube, {})[arm.NAME] = (
                                err_map, (rp.fraction * rp.dose_per_fraction / rp.dc).reshape(rp.ny, rp.nx))
                    row = {"cube": cube, "cap_dc": cap, "effective_cap_dc": round(eff, 3), "budget": budget,
                           "arm": arm.NAME}
                    for k in runs[0]:
                        vals = [r[k] for r in runs if k in r]
                        row[k] = float(np.mean(vals))
                    row["spec_std"] = float(np.std([r["spec"] for r in runs]))
                    row["runs_spec"] = [r["spec"] for r in runs]
                    row["runs_spec_raw"] = [r["spec_raw"] for r in runs]
                    rows.append(row)
                    print("  %-18s spectrum error PCA8 %.4f  none %.4f  max dose %.2f Dc  cover %.2f  adaptive %.2f"
                          % (arm.NAME, row["spec"], row["spec_raw"], row["max_dose_dc"], row["coverage"],
                             row["adaptive_share"]))

    # paired comparison with the control, seed by seed
    print("\n== wins against raster_lowdwell (same cube, cap, budget, seed)")
    wins = {}
    for row in rows:
        if row["arm"] == raster_lowdwell.NAME:
            continue
        base = next(r for r in rows if r["arm"] == raster_lowdwell.NAME and
                    (r["cube"], r["cap_dc"], r["budget"]) == (row["cube"], row["cap_dc"], row["budget"]))
        w = wins.setdefault(row["arm"], {"pca": 0, "raw": 0, "n": 0, "ratio": [], "ratio_raw": []})
        w["pca"] += sum(x < y for x, y in zip(row["runs_spec"], base["runs_spec"]))
        w["raw"] += sum(x < y for x, y in zip(row["runs_spec_raw"], base["runs_spec_raw"]))
        w["n"] += len(row["runs_spec"])
        w["ratio"].append(row["spec"] / base["spec"])
        w["ratio_raw"].append(row["spec_raw"] / base["spec_raw"])
    for arm, w in wins.items():
        for k in ("ratio", "ratio_raw"):
            w[k] = float(np.exp(np.mean(np.log(w[k]))))
        print("  %-18s PCA8 wins %3d/%d ratio %.3f   no PCA wins %3d/%d ratio %.3f   (below 1 beats raster)" % (
            arm, w["pca"], w["n"], w["ratio"], w["raw"], w["n"], w["ratio_raw"]))

    passes = per_pass(a)
    (out / "diagnostics.json").write_text(json.dumps({"args": vars(a), "rows": rows, "wins": wins,
                                                      "multipass_by_pass": passes}, indent=2))
    cols = ["cube", "cap_dc", "effective_cap_dc", "budget", "arm", "spec", "spec_std", "spec_raw",
            "mean_dose_dc", "max_dose_dc", "coverage", "at_cap", "adaptive_share", "budget_used",
            "damage_mean_visited", "damage_max", "electrons_per_visited", "seconds"]
    (out / "diagnostics.csv").write_text("\n".join([",".join(cols)] + [
        ",".join("%.5g" % r[c] if isinstance(r[c], float) else str(r[c]) for c in cols) for r in rows]) + "\n")
    plot(out, maps)
    print("saved to %s" % out)


def per_pass(a):
    """Error after each pass of the multi-pass arm, next to a raster that has spent the same dose so far."""
    print("\n== multipass after each pass (cap %.2f, budget %.2f): spectrum error with PCA8 (without)" % (a.caps[0], a.budgets[0]))
    result = []
    for cube in a.cubes:
        steps = {}

        def record(k, rp):
            raw, pca = evaluate.score(rp, False)[0], evaluate.score(rp, True)[0]
            control = Replay(cube, a.caps[0], a.budgets[0] * rp.spent / rp.budget, a.current_pa, seed=seed)
            raster_lowdwell.acquire(control)
            steps.setdefault(k, []).append((rp.spent / rp.budget, pca, raw,
                                            evaluate.score(control, True)[0],
                                            evaluate.score(control, False)[0],
                                            float((rp.fraction >= rp.cap * 0.999).mean())))

        for seed in range(a.seeds):
            multipass.acquire(Replay(cube, a.caps[0], a.budgets[0], a.current_pa, seed=seed), after_pass=record)
        for k, v in sorted(steps.items()):
            spent, pca, raw, c_pca, c_raw, at_cap = np.mean(v, axis=0)
            print("  %-4s pass %d  dose spent %3.0f%%   multipass %.4f (%.4f)   raster %.4f (%.4f)   pixels at cap %2.0f%%"
                  % (cube, k, 100 * spent, pca, raw, c_pca, c_raw, 100 * at_cap))
            result.append({"cube": cube, "pass": k, "spent": spent, "spec": pca, "spec_raw": raw,
                           "raster_spec": c_pca, "raster_spec_raw": c_raw, "at_cap": at_cap})
    return result


def plot(out, maps):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available: no figures")
        return
    for cube, m in maps.items():
        names = [a.NAME for a in ARMS]
        fig, ax = plt.subplots(2, len(names), figsize=(3 * len(names), 6), squeeze=False)
        top = np.percentile(np.concatenate([m[n][0].ravel() for n in names]), 98)
        dmax = max(m[n][1].max() for n in names)
        for k, name in enumerate(names):
            err, d = m[name]
            e = ax[0][k].imshow(err, vmin=0, vmax=top, cmap="viridis")
            ax[0][k].set_title(name)
            im = ax[1][k].imshow(d, vmin=0, vmax=dmax, cmap="magma")
            ax[1][k].set_title("dose / Dc")
        fig.colorbar(e, ax=ax[0], fraction=0.02)
        fig.colorbar(im, ax=ax[1], fraction=0.02)
        fig.suptitle("cube %s: spectrum error per pixel, PCA8 (top), dose per pixel (bottom)" % cube)
        fig.savefig(out / ("maps_%s.png" % cube), dpi=120, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
