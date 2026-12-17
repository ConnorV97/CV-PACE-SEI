"""External scans (SEM twin): spiral and Lissajous beam paths through the emulated NI card.

The workbench skips files that start with "_", so the maths lives in _hackathon_lib/scanpatterns.py next to this file
(deploy_to_twin.ps1 copies both)."""
import importlib.util
from pathlib import Path

import numpy as np

_here = Path(__file__).resolve().parent


def _load_lib():
    """Load scanpatterns.py from its file on every plugin (re)load. A plain `import` would return the copy the
    long-running workbench process cached earlier, so edits to the library would not show up."""
    for p in (_here / "_hackathon_lib", _here, _here.parent):        # deployed layout, side by side, dev layout
        f = p / "scanpatterns.py"
        if f.is_file():
            spec = importlib.util.spec_from_file_location("hackathon_scanpatterns", f)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise ImportError("scanpatterns.py not found next to the plugin (run deploy_to_twin.ps1)")


sp = _load_lib()

from sem_twin.workbench import function, Param                     # noqa: E402


def _data_dir(ctx):
    """Hackathon/results/data on the Desktop (next to the demo script's files); the workbench's own folder if the
    Hackathon folder is not there."""
    for desktop in (Path.home() / "OneDrive" / "Desktop", Path.home() / "Desktop"):
        if (desktop / "Hackathon").is_dir():
            return desktop / "Hackathon" / "results" / "data"
    d = getattr(ctx, "data_dir", None)
    return Path(d) if d else Path.home() / "sem_twin_data"


def _acquire_pattern(ctx, row, col, rate_khz, grid, radius_px, compare, reps, method, pattern="scan", params=None):
    """Scan the path, reconstruct, optionally score against an averaged raster of the same grid."""
    m = ctx.m
    rate = rate_khz * 1e3
    sp.begin_external(m)
    try:
        ctx.check()
        grey = sp.daq_frame(m, row, col, rate)
        ref = None
        if compare:
            rr, rc = sp.raster(grid, radius_px)
            frames = []
            for _ in range(int(reps)):
                ctx.check()
                frames.append(sp.daq_frame(m, rr, rc, rate).reshape(grid, grid))
            ref = np.mean(frames, axis=0)
    finally:
        sp.end_external(m)                                         # always hand the scan back to SmartSEM
    img, hit = sp.reconstruct(row, col, grey, radius_px, grid, method)
    mask = sp.disc_mask(grid, 0.98)
    field_m = float(m.Get("AP_WIDTH", 0)[1])
    px = field_m / sp.NPX_X * (2.0 * radius_px / grid)
    mean_step, max_step = sp.path_step_px(row, col)
    ctx.image(sp.path_image(row, col, radius_px), "scan path (ring = start, square = end)")
    ctx.image(sp.path_image(row, col, radius_px, zoom=4), "scan path, centre x4")
    ctx.image(img, "reconstruction", pixel_size=px)
    out ={"samples": len(row), "dwell (us)": 1e6 / rate, "frame time (s)": len(row) / rate,
           "coverage (cells hit)": float(hit[mask].mean()), "mean step (px)": mean_step, "max step (px)": max_step,
           "pixel (nm)": px * 1e9}
    import time
    saved = sp.save_scan(_data_dir(ctx) / ("%s_%s.npz" % (time.strftime("%Y%m%d-%H%M%S"), pattern)), row, col, grey,
                         rate, radius_px, pattern, params, field_width_m=field_m,
                         magnification=float(m.Get("AP_MAG", 0)[1]), reference=ref)
    out["saved raw data (.npz + .csv)"] = saved
    if ref is not None:
        ctx.image(ref, "raster reference (%d frames)" % reps, pixel_size=px)
        out["PSNR vs reference (dB)"] = sp.psnr(img, ref, mask)
        out["raster 1 frame PSNR (dB)"] = sp.psnr(frames[0], ref, mask)
    return out


@function("Scan", "Spiral scan (external)",
          n_samples=Param(65536, 1024, 1_000_000, unit="samples", help="beam positions in the frame"),
          turns=Param(128, 1, 1000, help="spiral turns; pitch = radius / turns (grid/2 matches a raster of the grid)"),
          mode=Param("clv", choices=["clv", "cav"], help="clv: constant speed; cav: constant angular rate"),
          rate_khz=Param(500, 10, 1000, unit="kS/s", help="sample rate (the card allows 1 MS/s)"),
          grid=Param(256, 32, 1024, help="reconstruction grid (pixels per side)"),
          radius_px=Param(384, 20, 384, unit="px", help="spiral radius in frame pixels (384 = full height)"),
          method=Param("linear", choices=["linear", "bin"]),
          compare=Param(1, 0, 1, help="1: also scan an averaged raster and report PSNR"),
          reps=Param(4, 1, 16, help="raster frames averaged for the reference"))
def spiral_scan(ctx, n_samples=65536, turns=128, mode="clv", rate_khz=500, grid=256, radius_px=384, method="linear",
                compare=1, reps=4):
    """Archimedean spiral through the external scan input. The twin must be imaging a specimen (try the tin balls
    stub at 20 kx). The scan is handed to the external input for the frame and given back afterwards."""
    row, col = sp.spiral(int(n_samples), float(radius_px), float(turns), mode)
    return _acquire_pattern(ctx, row, col, rate_khz, int(grid), float(radius_px), compare, reps, method,
                            "spiral_" + mode, {"n_samples": n_samples, "turns": turns, "mode": mode})


@function("Scan", "Lissajous scan (external)",
          n_samples=Param(65536, 1024, 1_000_000, unit="samples", help="beam positions in the frame"),
          fx=Param(127, 1, 1000, help="x frequency (cycles per frame), coprime with fy"),
          fy=Param(131, 1, 1000, help="y frequency (cycles per frame), coprime with fx"),
          phase_deg=Param(90, 0, 360, unit="deg"),
          rate_khz=Param(500, 10, 1000, unit="kS/s", help="sample rate (the card allows 1 MS/s)"),
          grid=Param(256, 32, 1024, help="reconstruction grid (pixels per side)"),
          radius_px=Param(384, 20, 384, unit="px", help="half-width of the scanned square in frame pixels"),
          method=Param("linear", choices=["linear", "bin"]),
          compare=Param(1, 0, 1, help="1: also scan an averaged raster and report PSNR"),
          reps=Param(4, 1, 16, help="raster frames averaged for the reference"))
def lissajous_scan(ctx, n_samples=65536, fx=127, fy=131, phase_deg=90, rate_khz=500, grid=256, radius_px=384,
                   method="linear", compare=1, reps=4):
    """Lissajous path x = R sin(2 pi fx t + phase), y = R sin(2 pi fy t) through the external scan input. Higher
    frequencies fill the square more evenly but space the samples further apart along the path."""
    row, col = sp.lissajous(int(n_samples), float(radius_px), int(fx), int(fy), float(phase_deg))
    return _acquire_pattern(ctx, row, col, rate_khz, int(grid), float(radius_px), compare, reps, method,
                            "lissajous_%d-%d" % (fx, fy), {"n_samples": n_samples, "fx": fx, "fy": fy,
                                                           "phase_deg": phase_deg})
