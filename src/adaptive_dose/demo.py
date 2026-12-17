"""Small plotting helpers, so that running any module shows what it produces. Figures go to results/module_plots/.

    python src/adaptive_dose/<module>.py [cube]
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
COLORS = {"raster_lowdwell": "#257de0", "scout_refine": "#f47230", "multipass_halving": "#00b894",
          "event_dwell": "#f2a600", "gp_ucb": "#ee7fac"}


def save(fig, name, folder=None):
    folder = Path(folder) if folder else ROOT / "results" / "module_plots"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (name + ".png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(path)
    return path


def images(name, panels, title):
    """panels: [(title, 2-D array), ...], drawn side by side, each with its own colour bar."""
    fig, ax = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4), layout="constrained", squeeze=False)
    for a, (label, img) in zip(ax[0], panels):
        fig.colorbar(a.imshow(img), ax=a, fraction=0.046)
        a.set_title(label, fontsize=10)
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle(title)
    return save(fig, name)


def lines(name, x, series, title, xlabel="energy loss (eV)", ylabel="electrons per channel per full dwell"):
    """series: [(label, y), ...] against x."""
    fig, a = plt.subplots(figsize=(10, 4), layout="constrained")
    for label, y in series:
        a.plot(x, y, lw=1, label=label)
    a.set_title(title)
    a.set_xlabel(xlabel)
    a.set_ylabel(ylabel)
    a.legend(frameon=False)
    return save(fig, name)


def arm(module, cube="945", dwell=0.05):
    """Run one scanning method on one cube: true carbon map, what the method recovers, and where its dose went."""
    import edge_signal
    import focus_sweep

    rp = focus_sweep.make("replay", cube, dwell, 0)
    module.acquire(rp)
    ref = edge_signal.net_edge(rp.reference, rp.energy).reshape(rp.ny, rp.nx)
    if (rp.fraction > 0).all():
        err, rec = focus_sweep.carbon_map(rp, True)
    else:                                                        # sparse methods: interpolate first
        import evaluate
        rec = edge_signal.net_edge(evaluate.reconstruct(rp, True), rp.energy).reshape(rp.ny, rp.nx)
        lo, hi = np.percentile(ref, [1, 99])
        err = float(np.sqrt(np.mean((rec - ref) ** 2)) / max(hi - lo, 1e-9))
    return images("%s_%s" % (module.NAME, cube),
                  [("carbon map, reference", ref), ("recovered, error %.1f%%" % (100 * err), rec),
                   ("dwell per pixel, % of recorded", 100 * rp.fraction.reshape(rp.ny, rp.nx))],
                  "%s on cube %s at %g%% dose" % (module.NAME, cube, 100 * dwell))


def curves(folder, pattern="*.json", key="spec", ylabel="spectrum error, %"):
    """Error against dose from the rows a sweep saved, one figure per JSON file, written next to it."""
    for f in sorted(Path(folder).glob(pattern)):
        rows = json.loads(f.read_text())
        if not rows:
            continue
        k = key if key in rows[0] else "spec_pca"
        groups = sorted({(r["cube"], r.get("read", 0.0), r.get("steer", "")) for r in rows})
        fig, ax = plt.subplots(1, len(groups), figsize=(4.5 * len(groups), 4), layout="constrained", squeeze=False)
        for a, (cube, read, steer) in zip(ax[0], groups):
            for name, color in COLORS.items():
                pts = sorted((100 * r["dwell"], 100 * r[k]) for r in rows
                             if r["arm"] == name and (r["cube"], r.get("read", 0.0)) == (cube, read)
                             and r.get("steer", "") in (steer, "carbon"))
                if pts:
                    a.plot(*zip(*pts), "-o", color=color, ms=4, label=name)
            a.set_title("cube %s %s %s" % (cube, steer, "read noise %g" % read if read else ""), fontsize=10)
            a.set_yscale("log")
            a.set_xlabel("dose, % of recorded dwell")
        ax[0][0].set_ylabel(ylabel)
        ax[0][0].legend(frameon=False, fontsize=8)
        save(fig, "curves_" + f.stem, folder=f.parent)
