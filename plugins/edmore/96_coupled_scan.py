"""Coupled scan (SEM and TEM workbenches): a dose-capped scan pattern replayed on a PACE-SEI EELS cube.

The same file serves both twins. In the SEM workbench it can also drive the identical beam path on the SEM specimen
through the external scan input. The SEM specimen and the cube are different objects: only the path is shared.
The maths is src/scan_coupling.py in the repository (deploy_coupled.ps1 records where that is)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np

# Both twins share one Python environment, so an import succeeding says nothing: ask which workbench is running.
if "tem_twin3.workbench" in sys.modules:
    from tem_twin3.workbench import function, Param
    HOST = "tem"
else:
    from sem_twin.workbench import function, Param
    HOST = "sem"

_here = Path(__file__).resolve().parent


def _repo():
    note = _here / "_coupled_repo.txt"
    if note.is_file():
        return Path(note.read_text(encoding="utf-8-sig").strip())
    if (_here.parent / "src" / "scan_coupling.py").is_file():
        return _here.parent
    raise ImportError("repository location unknown: run scripts/deploy_coupled.ps1")


def _lib():
    """Load the repository modules fresh, so edits show without restarting the workbench."""
    repo = _repo()
    for name in ("dm4_reader", "scanpatterns", "sei_physics", "strategies"):
        sys.modules.pop(name, None)
    for p in (str(repo / "scripts"), str(repo / "src")):
        if p not in sys.path:
            sys.path.insert(0, p)
    spec = importlib.util.spec_from_file_location("pace_scan_coupling", repo / "src" / "scan_coupling.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, repo


@function("Coupled", "Dose-capped coupled scan",
          cube=Param("945", choices=["945", "936", "964", "1385", "1422"],
                     help="session id; 1385 and 1422 are held out: do not tune on them"),
          pattern=Param("adaptive", choices=["adaptive", "raster_lowdwell", "uniform", "random", "spiral",
                                             "lissajous"]),
          strategy=Param("edge", help="adaptive only: edge, maximin, random or a strategy .py file"),
          edge=Param("C_K", choices=["C_K", "O_K", "F_K", "total"]),
          dose_cap=Param(10.0, 0.01, 1e7, unit="e-/A^2"),
          cap_basis=Param("average", choices=["average", "local"]),
          current_pa=Param(10.0, 0.1, 1000.0, unit="pA", help="assumed probe current"),
          dwell_fraction=Param(1.0, 0.001, 1.0, help="shorter dwell per point buys more points"),
          temp_k=Param(100.0, 4.0, 400.0, unit="K"),
          sem_path=Param(0, 0, 1, help="SEM workbench only: also drive the same path on the SEM specimen"))
def coupled_scan(ctx, cube="945", pattern="adaptive", strategy="edge", edge="C_K", dose_cap=10.0,
                 cap_basis="average", current_pa=10.0, dwell_fraction=1.0, temp_k=100.0, sem_path=0):
    """Run one pattern under the dose cap. Shows reference | reconstruction | where the dose went."""
    sc, repo = _lib()
    kv = 200.0
    if HOST == "tem":                                                  # critical doses follow the column's voltage
        kv = float(ctx.m.source.acceleration_voltage.value) / 1e3 or 200.0
    if strategy.endswith(".py") and not Path(strategy).is_absolute():
        strategy = str(repo / "scripts" / strategy)
    data = sc.load_cube(cube)
    ctx.check()
    row, rec, visits = sc.run(data, pattern, strategy=strategy, edge=edge, dose_cap=dose_cap, cap_basis=cap_basis,
                              current_pa=current_pa, dwell_fraction=dwell_fraction, kv=kv, temp_k=temp_k)
    ref = sc.reference_map(data, edge)
    ctx.image(sc.panel([ref, rec, visits]), "%s: reference | reconstruction | visits (%s)" % (row["cube"], pattern))
    if sem_path and HOST == "sem":
        u, v = sc.pattern_path("raster_lowdwell" if pattern in ("raster_lowdwell", "adaptive") else pattern,
                               4096, data["cube"].shape[0], data["cube"].shape[1])
        R = sc.sp.MAX_RADIUS_PX
        r, c = sc.sp.CENTRE[0] + v * R, sc.sp.CENTRE[1] + u * R
        sc.sp.begin_external(ctx.m)
        try:
            grey = sc.sp.daq_frame(ctx.m, r, c, 5e5)
        finally:
            sc.sp.end_external(ctx.m)
        ctx.image(sc.sp.reconstruct(r, c, grey, R, 256)[0], "SEM specimen along the %s path" % pattern)
    row["kV"] = kv
    return row
