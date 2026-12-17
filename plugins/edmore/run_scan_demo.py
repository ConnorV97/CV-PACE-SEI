"""
Spiral and Lissajous external scans on the SEM twin, compared with a raster of the same sample budget.

    <twin venv python> -I run_scan_demo.py [--n 65536] [--grid 256] [--rate 500000] [--reps 8] [--out results]

Talks to the twin's EM API (127.0.0.1:8300) through sem_twin.client, using the twin's emulated NI card
(TwinDaqScan). Leaves the twin as it found it (internal scan, live, external scan off).
Finds the twin's source folder itself (%APPDATA%/Microscopy Hackathon 3/runtime/*/sem); override with --twin-src.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scanpatterns as sp


def find_twin_src():
    base = Path(os.environ.get("APPDATA", "")) / "Microscopy Hackathon 3" / "runtime"
    cands = sorted(base.glob("*/sem"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not cands:
        sys.exit("twin source not found; pass --twin-src <folder containing sem_twin/>")
    return str(cands[0])


def label(img_u8, text):
    import cv2
    out = cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR)
    cv2.putText(out, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=65536, help="samples per frame (= grid^2 for the raster)")
    ap.add_argument("--grid", type=int, default=256, help="reconstruction / raster grid (grid^2 should equal n)")
    ap.add_argument("--rate", type=float, default=5e5, help="samples per second (card limit 1 MS/s, one input)")
    ap.add_argument("--radius", type=float, default=384.0, help="scan half-width in frame pixels (max 384)")
    ap.add_argument("--reps", type=int, default=8, help="raster frames averaged for the reference")
    ap.add_argument("--turns", type=float, default=None, help="spiral turns (default: radius / (2R/grid) = grid/2)")
    ap.add_argument("--lissajous", default="47:53,89:97,127:131,173:179", help="fx:fy pairs, comma separated")
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--twin-src", default=None)
    a = ap.parse_args()

    sys.path.insert(0, a.twin_src or find_twin_src())
    from sem_twin.client import Dispatch
    import cv2

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    m = Dispatch("CZ.EMApiCtrl.1")
    m.InitialiseRemoting()
    n, g, R = a.n, a.grid, a.radius
    mag = m.Get("AP_MAG", 0)[1]
    fw = float(m.Get("AP_WIDTH", 0)[1])
    print("twin connected: magnification %g, field width %.1f um, %d samples/frame at %.0f kS/s (%.3f s)"
          % (float(mag), float(m.Get("AP_WIDTH", 0)[1]) * 1e6, n, a.rate / 1e3, n / a.rate))
    mask = sp.disc_mask(g, 0.98)
    results = {}
    images = {}
    sp.begin_external(m)
    try:
        # raster of the same grid: the reference (averaged) and the single-frame budget comparison
        rr, rc = sp.raster(g, R)
        frames = [sp.daq_frame(m, rr, rc, a.rate).reshape(g, g) for _ in range(a.reps)]
        ref = np.mean(frames, axis=0)
        one = frames[0]
        (out / "data").mkdir(exist_ok=True)
        np.save(out / "data" / "reference.npy", ref)
        np.save(out / "data" / "raster_1frame.npy", one)
        images["reference"] = ref
        images["raster (1 frame)"] = one
        results["raster (1 frame)"] = {"psnr_db": sp.psnr(one, ref, mask), "coverage": 1.0}

        def run(name, row, col):
            t0 = time.time()
            grey = sp.daq_frame(m, row, col, a.rate)
            img, hit = sp.reconstruct(row, col, grey, R, g, "linear")
            mean_step, max_step = sp.path_step_px(row, col)
            results[name] = {"psnr_db": sp.psnr(img, ref, mask), "coverage": float(hit[mask].mean()),
                             "mean_step_px": mean_step, "max_step_px": max_step, "wall_s": time.time() - t0}
            images[name] = img
            tag = name.replace(" ", "_").replace(":", "-")
            sp.save_scan(out / "data" / ("%s.npz" % tag), row, col, grey, a.rate, R, name, {"n": n, "grid": g},
                         field_width_m=fw, magnification=float(mag), reference=ref)
            cv2.imwrite(str(out / ("path_%s.png" % tag)), sp.path_image(row, col, R))
            cv2.imwrite(str(out / ("path_%s_zoom4.png" % tag)), sp.path_image(row, col, R, zoom=4))

        turns = a.turns or g / 2.0
        run("spiral clv", *sp.spiral(n, R, turns, "clv"))
        run("spiral cav", *sp.spiral(n, R, turns, "cav"))
        for pair in a.lissajous.split(","):
            fx, fy = (int(v) for v in pair.split(":"))
            run("lissajous %d:%d" % (fx, fy), *sp.lissajous(n, R, fx, fy, 90.0))
    finally:
        sp.end_external(m)
        m.ClosingControl() if hasattr(m, "ClosingControl") else None

    print("\n%-20s %9s %9s %12s %12s" % ("scan", "PSNR dB", "coverage", "mean step px", "max step px"))
    for k, v in results.items():
        print("%-20s %9.2f %8.1f%% %12s %12s" % (k, v["psnr_db"], 100 * v["coverage"],
              "%.2f" % v["mean_step_px"] if "mean_step_px" in v else "-",
              "%.2f" % v["max_step_px"] if "max_step_px" in v else "-"))
    (out / "results.json").write_text(json.dumps(results, indent=2))
    tiles = [label(np.clip(v, 0, 255).astype(np.uint8), k) for k, v in images.items()]
    cols = 3
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(out / "montage.png"), np.vstack(rows))
    print("\nsaved %s and %s" % (out / "results.json", out / "montage.png"))


if __name__ == "__main__":
    main()
