"""
Spiral and Lissajous beam trajectories for the SEM twin's external scan (the emulated NI card).

Pure NumPy/SciPy, no twin needed for the maths. The only twin-facing helpers are begin_external / end_external /
daq_frame, which take the SmartSEM client object (sem_twin.client.Dispatch(...) or ctx.m inside a workbench plugin).

Conventions (same as sem_twin/extscan.py):
  * Positions are pixels of the 1024 x 768 SEM frame: (row, col), row down, col right, centre (384, 512).
  * The external scan input takes about +-8 V; px_to_volt / volt_to_px are the twin's calibration.
  * The scan area is a square of half-width radius_px centred on the frame centre. radius_px <= 384.
  * Magnification sets the field: field width = 114 mm / mag, so one frame pixel = field / 1024.
"""
import math

import numpy as np

# calibration of the external scan input (copied from sem_twin/extscan.py; test_offline.py cross-checks it)
NPX_Y, NPX_X = 768, 1024
V_SCALE_Y, V_SCALE_X = 166.0 / 172.0, 495.0 / 506.0
PX_OFFSET_Y, PX_OFFSET_X = 384.0 - 372.0, 512.0 - 501.0
MAXV_Y, MAXV_X = 7.5, 10.0
INTERFACE = 0.8
SCAN_INPUT_LIMIT_V = 8.0
VIDEO_V = (-0.25, 0.75)          # detector video: black / white level in volts
AI_MAX_AGGREGATE = 1.0e6         # samples/s summed over all analog inputs
CENTRE = (NPX_Y / 2.0, NPX_X / 2.0)
MAX_RADIUS_PX = NPX_Y / 2.0


def px_to_volt(row, col):
    y = INTERFACE * V_SCALE_Y * ((np.asarray(row) + PX_OFFSET_Y) * 2 * MAXV_Y / NPX_Y - MAXV_Y)
    x = INTERFACE * V_SCALE_X * ((np.asarray(col) + PX_OFFSET_X) * 2 * MAXV_X / NPX_X - MAXV_X)
    return y, x


def volt_to_px(vy, vx):
    row = (np.asarray(vy) / (INTERFACE * V_SCALE_Y) + MAXV_Y) * NPX_Y / (2 * MAXV_Y) - PX_OFFSET_Y
    col = (np.asarray(vx) / (INTERFACE * V_SCALE_X) + MAXV_X) * NPX_X / (2 * MAXV_X) - PX_OFFSET_X
    return row, col


def to_volts(row, col):
    """(row, col) pixel positions -> (2, N) float array [y; x] volts, checked against the scan input range."""
    vy, vx = px_to_volt(row, col)
    volts = np.vstack([np.ravel(vy), np.ravel(vx)]).astype(np.float64)
    if np.abs(volts).max() > SCAN_INPUT_LIMIT_V:
        raise ValueError("trajectory needs %.2f V, the scan input takes +-%g V (reduce radius_px)"
                         % (np.abs(volts).max(), SCAN_INPUT_LIMIT_V))
    return volts


def _check_radius(radius_px):
    if not 0 < radius_px <= MAX_RADIUS_PX:
        raise ValueError("radius_px must be in (0, %g]" % MAX_RADIUS_PX)


# ----------------------------------------------------------------------------------------------- trajectories
def spiral(n_samples, radius_px, turns, mode="clv", rotation_deg=0.0, inward=False):
    """Archimedean spiral r = b * theta, from the centre out (inward=True: edge to centre).

    mode "clv": constant linear velocity, samples equally spaced along the path (uniform sampling density, but the
                angular rate falls towards the edge: what a velocity-limited scanner does).
    mode "cav": constant angular velocity, theta linear in time (simple to generate, oversamples the centre).
    Turn pitch (distance between neighbouring turns) = radius_px / turns. Returns (row, col) arrays.
    """
    _check_radius(radius_px)
    if n_samples < 2 or turns <= 0:
        raise ValueError("need n_samples >= 2 and turns > 0")
    th_max = 2.0 * math.pi * turns
    if mode == "cav":
        theta = np.linspace(0.0, th_max, n_samples)
    elif mode == "clv":
        th = np.linspace(0.0, th_max, 20001)
        arc = 0.5 * (th * np.sqrt(1.0 + th ** 2) + np.arcsinh(th))      # arc length / b
        theta = np.interp(np.linspace(0.0, arc[-1], n_samples), arc, th)
    else:
        raise ValueError("mode must be 'clv' or 'cav'")
    r = radius_px * theta / th_max
    if inward:
        r, theta = r[::-1], theta[::-1]
    a = theta + math.radians(rotation_deg)
    return CENTRE[0] + r * np.sin(a), CENTRE[1] + r * np.cos(a)


def lissajous(n_samples, radius_px, fx, fy, phase_deg=90.0, periods=1):
    """x = R sin(2 pi fx t + phase), y = R sin(2 pi fy t), t uniform in time over `periods` repeats of the curve.

    fx, fy are positive integers with gcd 1 (otherwise the curve retraces itself). Roughly (fx + fy) line crossings
    fill the square, so coverage grows with the frequencies, but so does the path length per sample: the sampling
    along the path coarsens (see path_step_px). Returns (row, col) arrays.
    """
    _check_radius(radius_px)
    fx, fy = int(fx), int(fy)
    if fx < 1 or fy < 1 or math.gcd(fx, fy) != 1:
        raise ValueError("fx and fy must be coprime positive integers")
    t = np.arange(n_samples) / float(n_samples) * periods
    col = CENTRE[1] + radius_px * np.sin(2 * math.pi * fx * t + math.radians(phase_deg))
    row = CENTRE[0] + radius_px * np.sin(2 * math.pi * fy * t)
    return row, col


def raster(n_grid, radius_px):
    """Row-major raster of n_grid x n_grid pixel centres covering the square. Returns flat (row, col)."""
    _check_radius(radius_px)
    step = 2.0 * radius_px / n_grid
    c = -radius_px + (np.arange(n_grid) + 0.5) * step
    rr, cc = np.meshgrid(c, c, indexing="ij")
    return CENTRE[0] + rr.ravel(), CENTRE[1] + cc.ravel()


def path_step_px(row, col):
    """(mean, max) distance between consecutive samples in frame pixels (a scanner has to cover this per sample)."""
    d = np.hypot(np.diff(row), np.diff(col))
    return float(d.mean()), float(d.max())


def path_image(row, col, radius_px, size=1024, zoom=1.0, n_draw=None):
    """Grey (uint8) picture of the beam path over the scan square: white line, ring marks the start, square the end.
    zoom > 1 shows only the central 1/zoom of the square (to see the turn spacing of a dense spiral);
    n_draw draws only the first n samples (to see the order the beam visits them)."""
    import cv2
    r, c = np.asarray(row)[:n_draw], np.asarray(col)[:n_draw]
    scale = size / (2.0 * radius_px) * zoom
    x = (c - CENTRE[1]) * scale + size / 2.0
    y = (r - CENTRE[0]) * scale + size / 2.0
    img = np.zeros((size, size), np.uint8)
    pts = np.clip(np.round(np.column_stack([x, y]) * 16), -1e8, 1e8).astype(np.int32)
    cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, 255, 1, cv2.LINE_AA, shift=4)
    x0, y0, x1, y1 = (int(round(v)) for v in (x[0], y[0], x[-1], y[-1]))
    cv2.circle(img, (x0, y0), 7, 255, 2, cv2.LINE_AA)
    cv2.rectangle(img, (x1 - 6, y1 - 6), (x1 + 6, y1 + 6), 255, 2, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (size - 1, size - 1), 90, 1)         # the scan square
    return img


# --------------------------------------------------------------------------------------------- reconstruction
def _grid_index(row, col, radius_px, n):
    step = 2.0 * radius_px / n
    return (row - CENTRE[0] + radius_px) / step - 0.5, (col - CENTRE[1] + radius_px) / step - 0.5


def reconstruct(row, col, value, radius_px, n=256, method="linear"):
    """Scattered samples -> n x n image over the scan square (pixel centres as in raster()).

    method "linear": Delaunay-linear interpolation of the samples, nearest neighbour outside their hull.
    method "bin":    mean of the samples falling in each cell, nearest filled cell elsewhere.
    Returns (image, hit) where hit marks the cells that really contain a sample.
    """
    from scipy import ndimage
    from scipy.interpolate import griddata
    gi, gj = _grid_index(np.asarray(row), np.asarray(col), radius_px, n)
    value = np.asarray(value, dtype=np.float64)
    ci, cj = np.floor(gi + 0.5).astype(int), np.floor(gj + 0.5).astype(int)
    ok = (ci >= 0) & (ci < n) & (cj >= 0) & (cj < n)
    total, count = np.zeros((n, n)), np.zeros((n, n))
    np.add.at(total, (ci[ok], cj[ok]), value[ok])
    np.add.at(count, (ci[ok], cj[ok]), 1.0)
    hit = count > 0
    if method == "bin":
        img = np.where(hit, total / np.maximum(count, 1), np.nan)
    elif method == "linear":
        ii, jj = np.mgrid[0:n, 0:n]
        img = griddata(np.column_stack([gi, gj]), value, (ii, jj), method="linear")
    else:
        raise ValueError("method must be 'linear' or 'bin'")
    bad = ~np.isfinite(img)
    if bad.any():
        if bad.all():
            raise ValueError("no samples fall inside the grid")
        idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
        img = img[tuple(idx)]
    return img, hit


def disc_mask(n, frac=1.0):
    """Boolean mask of the inscribed disc of an n x n image (frac of its radius)."""
    yy, xx = np.mgrid[0:n, 0:n]
    return np.hypot(yy - (n - 1) / 2.0, xx - (n - 1) / 2.0) <= frac * n / 2.0


def psnr(img, ref, mask=None, peak=255.0):
    d = (np.asarray(img, float) - np.asarray(ref, float))
    if mask is not None:
        d = d[mask]
    mse = float(np.mean(d ** 2))
    return float("inf") if mse == 0 else 10.0 * math.log10(peak ** 2 / mse)


def volts_to_grey(v):
    lo, hi = VIDEO_V
    return (np.asarray(v, dtype=np.float64) - lo) / (hi - lo) * 255.0


# ----------------------------------------------------------------------------------------------- data export
def save_scan(path, row, col, grey, rate, radius_px, pattern, params=None, field_width_m=None, magnification=None,
              reference=None, csv=True, images=True):
    """Write one scan's raw data to `path` (.npz) and, with csv=True, the same samples to a .csv next to it.

    npz arrays (all length N, in acquisition order, unless noted):
      row, col          beam position, pixels of the 1024 x 768 frame (row down, col right, centre 384, 512)
      u_um, v_um        position on the specimen from the field centre, micrometres (u right, v up); NaN if the
                        field width is unknown
      volts_y, volts_x  what was sent to the scan input
      t_s               time of each sample from the start of the frame (i / rate)
      grey              detector signal, 0..255 (InLens video)
      reference         (grid, grid) averaged raster over the same square, if given: a ground truth to test
                        reconstructions against (the raster samples sit at the pixel centres of raster())
      meta              JSON text: pattern, parameters, rate, radius_px, field width, magnification, conventions
    """
    import json
    row, col, grey = np.asarray(row, float), np.asarray(col, float), np.asarray(grey, float)
    volts = to_volts(row, col)
    px_m = (field_width_m / NPX_X) if field_width_m else float("nan")
    meta = {"pattern": pattern, "params": params or {}, "rate_hz": float(rate), "radius_px": float(radius_px),
            "n_samples": int(len(row)), "field_width_m": field_width_m, "frame_pixel_m": px_m,
            "magnification": magnification, "video_volts_black_white": list(VIDEO_V),
            "frame": "1024 x 768, centre (row 384, col 512); reference grid pixel i covers "
                     "[-R + i*2R/G, -R + (i+1)*2R/G) around the centre"}
    arrays = dict(row=row, col=col, u_um=(col - CENTRE[1]) * px_m * 1e6, v_um=(CENTRE[0] - row) * px_m * 1e6,
                  volts_y=volts[0], volts_x=volts[1], t_s=np.arange(len(row)) / float(rate), grey=grey,
                  meta=np.array(json.dumps(meta)))
    if reference is not None:
        arrays["reference"] = np.asarray(reference, float)
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    if csv:
        cols = ["t_s", "row", "col", "u_um", "v_um", "volts_y", "volts_x", "grey"]
        np.savetxt(path.with_suffix(".csv"), np.column_stack([arrays[k] for k in cols]), delimiter=",",
                   header=",".join(cols), comments="", fmt="%.9g")
    if images:
        export_images(path)
    return str(path)


def export_images(npz_path, grid=256):
    """Write the images of a save_scan() file as separate 2-D .npy arrays next to it (each loads with np.load):
      <name>_recon.npy      linear reconstruction of the samples (float, grey 0..255)
      <name>_reference.npy  the averaged raster, if the file has one
      <name>_path.npy       picture of the beam path (uint8)
    The reconstruction uses the reference's size, else `grid`. Returns the files written."""
    from pathlib import Path
    p = Path(npz_path)
    d = load_scan(p)
    R = d["meta"]["radius_px"]
    n = d["reference"].shape[0] if "reference" in d else grid
    out = {"recon": reconstruct(d["row"], d["col"], d["grey"], R, n)[0]}
    if "reference" in d:
        out["reference"] = d["reference"]
    out["path"] = path_image(d["row"], d["col"], R)
    # not an image: the raw samples, (N, 3) columns [row, col, grey] in acquisition order, nothing interpolated
    out["raw"] = np.column_stack([d["row"], d["col"], d["grey"]])
    files = []
    for tag, img in out.items():
        f = p.with_name("%s_%s.npy" % (p.stem, tag))
        if tag == "raw":                                             # raw samples have their own subfolder
            f = p.parent / "raw" / f.name
            f.parent.mkdir(exist_ok=True)
        np.save(f, img)
        files.append(str(f))
    return files


def load_scan(path):
    """Read a save_scan() .npz into a dict; 'meta' is parsed to a dict, 'reference' is present if it was saved."""
    import json
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(str(d["meta"]))
    return d


# ------------------------------------------------------------------------------------------------ twin helpers
def begin_external(m):
    """Hand the scan over to the external input (what TwinRig.start does). m = SmartSEM client."""
    m.TwinDaqBlanker(True)
    m.Set("DP_EXT_SCAN_CONTROL", "On")
    m.Set("DP_EXT_SCAN_SELECT", "Ext 1")
    m.Execute("CMD_UNFREEZE_ALL")
    m.Set("DP_BEAM_BLANKED", "No")


def end_external(m):
    """Give the scan back to SmartSEM, live, as before begin_external (TwinRig.end(internal=True))."""
    m.TwinDaqBlanker(True)
    m.TwinDaqPark(*[float(v) for v in px_to_volt(*CENTRE)])
    m.Set("DP_EXT_SCAN_CONTROL", "Off")
    m.TwinDaqBlanker(False)
    m.Set("DP_BEAM_BLANKED", "No")
    m.Execute("CMD_UNFREEZE_ALL")


def daq_frame(m, row, col, rate, detector="ai0"):
    """Drive the beam through (row, col) at `rate` samples/s and return the detector signal as grey (0..255).

    The twin's NI card limit is 1 MS/s summed over inputs; one input is read here. begin_external() first."""
    if rate * 1 > AI_MAX_AGGREGATE:
        raise ValueError("rate above the card's 1 MS/s")
    volts = to_volts(row, col)
    m.TwinDaqPark(float(volts[0, 0]), float(volts[1, 0]))
    m.TwinDaqBlanker(False)
    try:
        data = m.TwinDaqScan(volts.astype(np.float32), float(rate), [detector])
    finally:
        m.TwinDaqBlanker(True)
    return volts_to_grey(data[0])
