"""Miro challenge 1.27 "Trust the Fill": inpaint masked pixels of a STEM image and say how sure we are of each one.

Data: Hackathon/stem_masked (19 images, 256 x 256, six mask kinds). The files hold only the masked images and the
masks, no ground truth, so two things are done:
  1. FILL     every official hole is filled by a Gaussian process, with a standard deviation per pixel
              -> results/trust_the_fill/<kernel>/fills.npz
  2. VALIDATE extra synthetic holes of the same kind are cut out of the VISIBLE pixels, where the truth is known,
              refilled, and scored: RMSE (% of the 1-99 percentile range), SSIM, correlation of uncertainty with
              |error|, and calibration (share of true values inside +-1 / +-2 sigma: 68 % / 95 % if honest).
              For the dense official masks (scan lines, dropped pixels) the synthetic holes stack on the official
              ones, so validation is harder than the real task.

Kernels (KERNEL):
  matern     the Matern 5/2 kernel of gp.py (length scale and noise by marginal likelihood)
  empirical  the image's own autocovariance, measured from the visible pixels (missing pixels handled by pair
             counting), tapered and made positive semi-definite: it can carry a repeating lattice into a hole
  auto       per image, whichever explains a dense crop of the visible pixels better (marginal likelihood)

Seams: a slowly varying trend (normalised smoothing of the visible pixels) is removed first and every tile uses the
same image-wide statistics, so neighbouring tiles agree. Each 32 x 32 tile is predicted from the (at most 1000)
nearest visible pixels around it.

    python src/adaptive_dose/trust_the_fill.py [matern|empirical|auto] [folder with stem.npz and stem_manifest.json]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.stats import norm
from skimage import draw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gp  # noqa: E402

DATA = Path.home() / "OneDrive" / "Desktop" / "Hackathon" / "stem_masked"
ROOT = HERE.parents[1] / "results" / "trust_the_fill"
TILE, MARGIN, NEAR = 32, 20, 1000
CROP = 36
TREND_PX = 15.0          # smoothing scale of the removed trend
TAPER_PX = 40.0          # empirical covariance is faded out beyond this many pixels
MIN_PAIRS = 200          # lags measured from fewer pixel pairs than this are set to zero
LEVELS = np.linspace(0.05, 0.99, 20)
KINDS = ["scan_lines", "random_lines", "lakes", "blobs", "dropped_pixels", "cutoff"]


# ---------------------------------------------------------------------------------------------- synthetic masks
# True = hidden. frac = share of the image to hide (taken from the official mask of the same image).
def m_scan_lines(shape, frac, rng):
    m = np.zeros(shape, bool)
    while m.mean() < frac:
        h = rng.integers(1, 6)
        y = rng.integers(0, shape[0] - h)
        m[y:y + h] = True
    return m


def m_random_lines(shape, frac, rng):
    m = np.zeros(shape, bool)
    while m.mean() < frac:
        y0, x0, y1, x1 = rng.integers(0, shape[0], 4)
        if rng.random() < 0.4:                                     # a good share are straight across
            y1, x1 = (y0, shape[1] - 1) if rng.random() < 0.5 else (shape[0] - 1, x0)
        rr, cc = draw.line(y0, x0, y1, x1)
        m[rr, cc] = True
    return m


def m_lakes(shape, frac, rng):
    m = np.zeros(shape, bool)
    while m.mean() < frac:
        rr, cc = draw.ellipse(rng.integers(0, shape[0]), rng.integers(0, shape[1]), rng.integers(4, 14),
                              rng.integers(2, 7), shape=shape, rotation=rng.random() * np.pi)
        m[rr, cc] = True
    return m


def m_blobs(shape, frac, rng):
    m = np.zeros(shape, bool)
    while m.mean() < frac:
        rr, cc = draw.disk((rng.integers(0, shape[0]), rng.integers(0, shape[1])), rng.integers(2, 6), shape=shape)
        m[rr, cc] = True
    return m


def m_dropped_pixels(shape, frac, rng):
    return rng.random(shape) < frac


def m_cutoff(shape, frac, rng):
    m = np.zeros(shape, bool)
    m[:int(round(frac * shape[0]))] = True                          # top band (the official ones are the bottom)
    return m


MAKE = {"scan_lines": m_scan_lines, "random_lines": m_random_lines, "lakes": m_lakes, "blobs": m_blobs,
        "dropped_pixels": m_dropped_pixels, "cutoff": m_cutoff}


# ---------------------------------------------------------------------------------------------- trend and kernels
def trend(img, known):
    """Slowly varying background from the known pixels (normalised smoothing); far from any data it falls back to the
    global mean, so there is no edge-of-data jump."""
    mu = img[known].mean()
    eps = 1e-3
    num = ndimage.gaussian_filter(np.where(known, img, 0.0), TREND_PX, mode="constant")
    den = ndimage.gaussian_filter(known.astype(float), TREND_PX, mode="constant")
    return (num + eps * mu) / (den + eps)


def empirical_cov(res, known):
    """Autocovariance of the residual image measured over the known pixels, as a circular array indexed by lag.
    Lag (0, 0) is the total variance (signal + noise)."""
    ny, nx = res.shape
    pad = (2 * ny, 2 * nx)
    f = np.where(known, res, 0.0)
    num = np.fft.irfft2(np.abs(np.fft.rfft2(f, pad)) ** 2, pad)
    cnt = np.fft.irfft2(np.abs(np.fft.rfft2(known.astype(float), pad)) ** 2, pad)
    cov = np.where(cnt >= MIN_PAIRS, num / np.maximum(cnt, 1.0), 0.0)
    dy = np.minimum(np.arange(pad[0]), pad[0] - np.arange(pad[0]))[:, None]
    dx = np.minimum(np.arange(pad[1]), pad[1] - np.arange(pad[1]))[None, :]
    cov *= np.exp(-0.5 * (dy ** 2 + dx ** 2) / TAPER_PX ** 2)       # a product of two positive definite functions
    spectrum = np.maximum(np.fft.fft2(cov).real, 0.0)                # clip negative power: now positive semi-definite
    return np.fft.ifft2(spectrum).real


class Matern:
    name = "matern"

    def __init__(self, length, noise, var):
        self.length, self.noise, self.var = length, noise, var
        self.total = var * (1.0 + noise)        # variance of a real pixel
        self.noise_var = var * noise            # added to the diagonal of the training matrix

    def cross(self, a, b):
        return self.var * gp.kernel(a, b, self.length)


class Empirical:
    name = "empirical"

    def __init__(self, cov):
        self.cov = cov
        self.total = float(cov[0, 0])
        self.noise_var = 1e-6 * self.total      # lag 0 already holds the noise

    def cross(self, a, b):
        dy = (a[:, None, 0] - b[None, :, 0]).astype(int) % self.cov.shape[0]
        dx = (a[:, None, 1] - b[None, :, 1]).astype(int) % self.cov.shape[1]
        return self.cov[dy, dx]


def log_evidence(kern, x, y):
    """log p(y) of the crop under a kernel (zero mean)."""
    k = kern.cross(x, x) + kern.noise_var * np.eye(len(x))
    try:
        c = cho_factor(k, lower=True)
    except np.linalg.LinAlgError:
        return -np.inf
    return float(-0.5 * y @ cho_solve(c, y) - np.log(np.diag(c[0])).sum())


def choose_kernel(res, known, rng, which):
    """Kernel for this image. `res` is the residual after the trend, scaled to the image."""
    ny, nx = res.shape
    best = None
    for _ in range(6):                       # a dense crop with many known pixels
        y0, x0 = rng.integers(0, ny - CROP), rng.integers(0, nx - CROP)
        k = known[y0:y0 + CROP, x0:x0 + CROP]
        if best is None or k.sum() > best[0].sum():
            best = (k, y0, x0)
    k, y0, x0 = best
    xy = gp.grid(CROP, CROP) + np.array([y0, x0])
    keep = k.ravel()
    y = res[y0:y0 + CROP, x0:x0 + CROP].ravel()[keep]
    x = xy[keep]
    var = res[known].var()
    candidates = []
    if which in ("matern", "auto"):
        if keep.sum() < 100:
            candidates.append((0.0, Matern(3.5, 0.2, var)))
        else:
            grid = [Matern(length, noise, var) for length in gp.LENGTHS for noise in gp.NOISES]
            candidates.append(max(((log_evidence(m, x, y), m) for m in grid), key=lambda t: t[0]))
    if which in ("empirical", "auto"):
        e = Empirical(empirical_cov(res, known))
        candidates.append((log_evidence(e, x, y) if keep.sum() >= 100 else -np.inf, e))
    return max(candidates, key=lambda t: t[0])[1]


# ---------------------------------------------------------------------------------------------- the fill
def fill(img, known, targets, rng, which, kern=None):
    """GP prediction at the `targets` pixels from the `known` ones.
    -> (mean image, std image of a real pixel there, kernel). Outside the targets both are NaN."""
    ny, nx = img.shape
    xy = gp.grid(ny, nx)
    bg = trend(img, known)
    res = np.where(known, img - bg, 0.0)
    kern = kern or choose_kernel(res, known, rng, which)
    mean, std = np.full(ny * nx, np.nan), np.full(ny * nx, np.nan)
    res_flat, known_flat = res.ravel(), known.ravel()
    for y0 in range(0, ny, TILE):
        for x0 in range(0, nx, TILE):
            block = np.zeros((ny, nx), bool)
            block[y0:y0 + TILE, x0:x0 + TILE] = targets[y0:y0 + TILE, x0:x0 + TILE]
            tgt = np.flatnonzero(block.ravel())
            if tgt.size == 0:
                continue
            window = np.zeros((ny, nx), bool)
            window[max(0, y0 - MARGIN):y0 + TILE + MARGIN, max(0, x0 - MARGIN):x0 + TILE + MARGIN] = True
            idx = np.flatnonzero(window.ravel() & known_flat)
            if idx.size < 10:                                     # nothing nearby: fall back to the prior
                mean[tgt], std[tgt] = 0.0, np.sqrt(kern.total)
                continue
            if idx.size > NEAR:
                centre = np.array([y0 + TILE / 2, x0 + TILE / 2])
                idx = idx[np.argsort(((xy[idx] - centre) ** 2).sum(1))[:NEAR]]
            c = cho_factor(kern.cross(xy[idx], xy[idx]) + kern.noise_var * np.eye(idx.size), lower=True)
            ks = kern.cross(xy[tgt], xy[idx])
            mean[tgt] = ks @ cho_solve(c, res_flat[idx])
            v = solve_triangular(c[0], ks.T, lower=True)
            std[tgt] = np.sqrt(np.maximum(kern.total - (v * v).sum(0), 1e-12))
    return (mean.reshape(ny, nx) + bg), std.reshape(ny, nx), kern


# ---------------------------------------------------------------------------------------------- scoring
def score(truth, filled, std, targets):
    from skimage.metrics import structural_similarity
    err = (filled - truth)[targets]
    s = std[targets]
    z = norm.ppf(0.5 + LEVELS / 2)
    curve = [float(np.mean(np.abs(err) <= zi * s)) for zi in z]
    _, ssim_map = structural_similarity(truth, filled, data_range=1.0, full=True)
    return {"rmse_pct": 100 * float(np.sqrt(np.mean(err ** 2))), "ssim": float(ssim_map[targets].mean()),
            "unc_err_corr": float(np.corrcoef(s, np.abs(err))[0, 1]),
            "inside_1sigma": curve[int(np.argmin(np.abs(LEVELS - 0.68)))],
            "inside_2sigma": curve[int(np.argmin(np.abs(LEVELS - 0.95)))], "calibration": curve,
            "validation_hidden_pct": 100 * float(targets.mean())}


def run(folder, which):
    folder = Path(folder)
    d = np.load(folder / "stem.npz")
    manifest = json.loads((folder / "stem_manifest.json").read_text())
    rng = np.random.default_rng(0)
    fills, results, examples = {}, [], {}
    for item in manifest:
        name, kind = item["id"], item["mask_kind"]
        raw, hole = d[name + "__masked"].astype(float), d[name + "__mask"]
        visible = ~hole
        lo, hi = np.percentile(raw[visible], [1, 99])
        img = np.where(visible, (raw - lo) / (hi - lo), 0.0)       # 0..1 over the visible 1-99 percentile range

        mean, std, kern = fill(img, visible, hole, rng, which)      # 1. the real task
        fills[name + "__fill"] = np.where(hole, mean, img) * (hi - lo) + lo
        fills[name + "__std"] = np.where(hole, std, 0.0) * (hi - lo)

        synth = MAKE[kind](img.shape, item["missing_fraction"], rng) & visible      # 2. validation on known truth
        known = visible & ~synth
        v_mean, v_std, _ = fill(img, known, synth, rng, which)     # kernel re-measured without the held-out pixels
        truth = np.where(hole, np.nan_to_num(mean), img)           # official holes: use our own fill on both sides
        filled = np.where(synth, v_mean, truth)
        r = {"id": name, "kind": kind, "kernel": kern.name, "official_hidden_pct": 100 * float(hole.mean()),
             **score(truth, filled, v_std, synth)}
        results.append(r)
        examples[name] = (img, hole, mean, std, synth, truth, v_mean, v_std)
        print("%s %-15s %-9s | validation hidden %4.1f%%  RMSE %5.1f%%  SSIM %.3f  corr %.2f  in 1s %3.0f%%"
              "  in 2s %3.0f%%" % (name, kind, kern.name, r["validation_hidden_pct"], r["rmse_pct"], r["ssim"],
                                   r["unc_err_corr"], 100 * r["inside_1sigma"], 100 * r["inside_2sigma"]), flush=True)
    return fills, results, examples


# ---------------------------------------------------------------------------------------------- outputs
def summarise(results):
    lines = ["| mask kind | images | validation hidden % | RMSE % of range | SSIM | uncertainty-error corr | "
             "inside 1 sigma (68) | inside 2 sigma (95) | kernels used |", "|---|---|---|---|---|---|---|---|---|"]
    for kind in KINDS:
        rows = [r for r in results if r["kind"] == kind]
        mean = lambda k: np.mean([r[k] for r in rows])
        used = ", ".join("%s %d" % (n, sum(r["kernel"] == n for r in rows)) for n in ("matern", "empirical")
                         if any(r["kernel"] == n for r in rows))
        lines.append("| %s | %d | %.1f | %.1f | %.3f | %.2f | %.0f | %.0f | %s |" % (
            kind, len(rows), mean("validation_hidden_pct"), mean("rmse_pct"), mean("ssim"), mean("unc_err_corr"),
            100 * mean("inside_1sigma"), 100 * mean("inside_2sigma"), used))
    return "\n".join(lines)


def figures(results, examples, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    first = {k: next(r["id"] for r in results if r["kind"] == k) for k in KINDS}
    fig, ax = plt.subplots(len(KINDS), 3, figsize=(10, 3.2 * len(KINDS)), layout="constrained")
    for row, kind in enumerate(KINDS):
        img, hole, mean, std, *_ = examples[first[kind]]
        for col, (data, title) in enumerate(((np.where(hole, np.nan, img), "given (white = hole)"),
                                             (np.where(hole, mean, img), "GP fill"),
                                             (np.where(hole, std, np.nan), "uncertainty (1 sigma)"))):
            im = ax[row][col].imshow(data, vmin=None if col == 2 else 0, vmax=None if col == 2 else 1)
            ax[row][col].set_xticks([])
            ax[row][col].set_yticks([])
            ax[row][col].set_title("%s: %s" % (kind, title) if col == 0 else title, fontsize=9)
            if col == 2:
                fig.colorbar(im, ax=ax[row][col], fraction=0.046)
    fig.suptitle("Official holes, filled (%s)" % ", ".join(first.values()))
    fig.savefig(out / "official_fills.png", dpi=100)
    plt.close(fig)

    fig, ax = plt.subplots(len(KINDS), 5, figsize=(16, 3.2 * len(KINDS)), layout="constrained")
    for row, kind in enumerate(KINDS):
        img, hole, mean, std, synth, truth, v_mean, v_std = examples[first[kind]]
        panels = ((np.where(synth | hole, np.nan, img), "input"), (truth, "truth"),
                  (np.where(synth, v_mean, truth), "GP fill"), (np.where(synth, np.abs(v_mean - truth), np.nan), "|error|"),
                  (np.where(synth, v_std, np.nan), "predicted uncertainty"))
        for col, (data, title) in enumerate(panels):
            ax[row][col].imshow(data, vmin=0, vmax=1 if col < 3 else 0.5)
            ax[row][col].set_xticks([])
            ax[row][col].set_yticks([])
            ax[row][col].set_title("%s: %s" % (kind, title) if col == 0 else title, fontsize=9)
    fig.suptitle("Validation: synthetic holes cut from the visible pixels")
    fig.savefig(out / "validation.png", dpi=100)
    plt.close(fig)

    fig, ax = plt.subplots(1, len(KINDS), figsize=(3.2 * len(KINDS), 3.4), layout="constrained", sharey=True)
    for a, kind in zip(ax, KINDS):
        for r in results:
            if r["kind"] == kind:
                a.plot(LEVELS, r["calibration"], lw=1, alpha=0.7)
        a.plot([0, 1], [0, 1], "k--", lw=1)
        a.set_title(kind, fontsize=9)
        a.set_xlabel("claimed confidence")
    ax[0].set_ylabel("fraction actually inside")
    fig.suptitle("Calibration (each line one image; dashed = perfect)")
    fig.savefig(out / "calibration.png", dpi=100)
    plt.close(fig)


def plot(which="auto", folder=DATA):
    out = ROOT / which
    out.mkdir(parents=True, exist_ok=True)
    fills, results, examples = run(folder, which)
    np.savez_compressed(out / "fills.npz", **fills)
    (out / "results.json").write_text(json.dumps(results, indent=1))
    table = summarise(results)
    (out / "summary.md").write_text(table + "\n")
    print(table)
    figures(results, examples, out)
    print(out)


if __name__ == "__main__":
    plot(*sys.argv[1:3])
