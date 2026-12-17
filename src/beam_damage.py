"""Dose-damage forward model for cryo-STEM EELS scanning-scheme benchmarks (PACE-SEI).

Phenomenological, literature-motivated model that makes *scan order*, *local dwell*, and
*cumulative dose* physically consequential when resampling a recorded EELS spectrum image.

Model summary
-------------
1. Pristine truth: the recorded cube is PCA-denoised (rank ``r``) and split per pixel into a
   smooth power-law background plus element-specific *edge-net* signals (C K, N K, O K, F K)
   by sequential pre-edge power-law subtraction.
2. Element-specific radiolysis: each edge-net signal decays as ``exp(-D / Dc_k)`` with the
   cryo (100 K) / 200 kV critical doses from :func:`sei_physics.critical_dose_by_phase`
   (C K, N K -> organic; O K -> Li2CO3; F K -> LiF). The background is treated as undamaged.
3. Damage *during* a visit is integrated over the dwell: the measured edge signal of a visit
   with pre-dose ``D0`` and own dose ``D`` is ``exp(-D0/Dc) * (Dc/D) * (1 - exp(-D/Dc))``.
4. Delocalized damage spill-over (Velazco et al. 2022; Jannis et al. 2022; Moshtaghpour et al.
   2025): every visit deposits a fraction ``eta * exp(-r^2 / 2 sigma^2)`` of its dose on other
   pixels, enhanced by ``(1 + beta * exp(-dt / tau))`` when the neighbour is probed shortly
   afterwards (heat / radical build-up). This is what makes raster, interlaced and sparse
   orders differ under an identical electron budget.
5. Counting statistics: each visit records Poisson electrons ``dwell * s * spectrum / g``
   (``g`` = calibrated detector gain, ``s`` = count-scale for the dose-starved regime).

All parameters are exposed so their influence can be tested (e.g. ``eta = 0`` removes
order dependence entirely).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import RBFInterpolator
from sklearn.utils.extmath import randomized_svd

from sei_physics import critical_dose_by_phase

# Sequential edge definitions for 234-746 eV STEM-Bank-26 cubes:
# (pre-edge background window, net-signal window up to the next edge's pre-window)
EDGE_SEGMENTS: dict[str, dict[str, tuple[float, float]]] = {
    "C_K": {"pre": (250.0, 278.0), "net": (281.0, 369.0), "int": (284.0, 310.0)},
    "N_K": {"pre": (370.0, 397.0), "net": (399.0, 494.0), "int": (401.0, 425.0)},
    "O_K": {"pre": (495.0, 524.0), "net": (527.0, 649.0), "int": (530.0, 560.0)},
    "F_K": {"pre": (650.0, 678.0), "net": (681.0, 746.0), "int": (685.0, 712.0)},
}

EDGE_PHASE: dict[str, str] = {"C_K": "organic", "N_K": "organic", "O_K": "li2co3", "F_K": "lif"}


def edge_critical_doses(kv: float = 200.0, temp_k: float = 100.0) -> dict[str, float]:
    """Critical dose (e-/A^2) assigned to each element edge via its limiting SEI phase."""
    dc = critical_dose_by_phase(kv=kv, temp_k=temp_k)
    return {edge: float(dc[phase]) for edge, phase in EDGE_PHASE.items()}


def _powerlaw_bg(spectra: np.ndarray, energy: np.ndarray, pre: tuple[float, float]) -> np.ndarray:
    """Fit A*E^-r on the pre-window for every spectrum (rows) and evaluate on all channels."""
    m = (energy >= pre[0]) & (energy <= pre[1])
    le = np.log(energy[m])
    ls = np.log(np.clip(spectra[:, m], 1e-3, None))
    le_c = le - le.mean()
    slope = (ls - ls.mean(axis=1, keepdims=True)) @ le_c / float(le_c @ le_c)
    intercept = ls.mean(axis=1) - slope * le.mean()
    return np.exp(intercept[:, None] + slope[:, None] * np.log(energy)[None, :])


def decompose_edges(spectra: np.ndarray, energy: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Split spectra (n, ch) into background + per-edge net spectra (non-negative)."""
    resid = np.asarray(spectra, dtype=np.float64).copy()
    nets: dict[str, np.ndarray] = {}
    for name, seg in EDGE_SEGMENTS.items():
        bg = _powerlaw_bg(resid, energy, seg["pre"])
        win = (energy >= seg["net"][0]) & (energy <= seg["net"][1])
        net = np.zeros_like(resid)
        net[:, win] = np.clip(resid[:, win] - bg[:, win], 0.0, None)
        nets[name] = net
        resid = resid - net
    return resid, nets  # resid == background (everything that is not an edge-net signal)


def edge_net_maps(cube: np.ndarray, energy: np.ndarray) -> dict[str, np.ndarray]:
    """Integrated edge-net maps (ny, nx) over each edge's integration window."""
    ny, nx, nch = cube.shape
    _, nets = decompose_edges(cube.reshape(-1, nch), energy)
    out = {}
    for name, seg in EDGE_SEGMENTS.items():
        w = (energy >= seg["int"][0]) & (energy <= seg["int"][1])
        out[name] = nets[name][:, w].sum(axis=1).reshape(ny, nx)
    return out


def edge_integrals(spectra: np.ndarray, energy: np.ndarray) -> dict[str, np.ndarray]:
    """Noise-robust, near-unbiased edge quantification for (n, ch) spectra.

    Standard two-window EELS method: the power-law background A*E^-r is fitted through the
    *summed* counts of two halves of the pre-edge window (large counts -> stable logs), then
    extrapolated and subtracted from the summed integration window. No clipping is applied, so
    shot noise averages out instead of being rectified into a positive bias.
    """
    s = np.asarray(spectra, dtype=np.float64)
    de = float(np.mean(np.diff(energy)))
    out: dict[str, np.ndarray] = {}
    for name, seg in EDGE_SEGMENTS.items():
        lo, hi = seg["pre"]
        mid = 0.5 * (lo + hi)
        m1 = (energy >= lo) & (energy < mid)
        m2 = (energy >= mid) & (energy <= hi)
        e1, e2 = float(np.mean(energy[m1])), float(np.mean(energy[m2]))
        y1 = np.clip(s[:, m1].mean(axis=1), 1e-6, None)
        y2 = np.clip(s[:, m2].mean(axis=1), 1e-6, None)
        r = np.clip(np.log(y1 / y2) / np.log(e2 / e1), 0.5, 7.0)
        a = y1 * e1**r
        w = (energy >= seg["int"][0]) & (energy <= seg["int"][1])
        ew = energy[w]
        bg = a * ((ew[-1] + 0.5 * de) ** (1 - r) - (ew[0] - 0.5 * de) ** (1 - r)) / ((1 - r) * de)
        out[name] = s[:, w].sum(axis=1) - bg
    return out


def pca_denoise_spectra(spectra: np.ndarray, rank: int = 8) -> np.ndarray:
    """Denoise a 2D spectral matrix ``(n_samples, n_ch)`` via truncated SVD / PCA."""
    x = np.asarray(spectra, dtype=np.float64)
    n_samples, n_ch = x.shape
    if n_samples <= 1 or rank <= 0:
        return np.clip(x, 0.0, None)
    k = min(int(rank), n_samples - 1, n_ch)
    if k <= 0:
        return np.clip(x, 0.0, None)
    mu = x.mean(axis=0)
    xc = x - mu
    if min(n_samples, n_ch) > 256 and k < min(n_samples, n_ch) // 4:
        u, s, vt = randomized_svd(xc, n_components=k, n_oversamples=16, n_iter=7, random_state=0)
    else:
        u, s, vt = np.linalg.svd(xc, full_matrices=False)
    rec = (u[:, :k] * s[:k]) @ vt[:k] + mu
    return np.clip(rec, 0.0, None)


def pca_denoise(cube: np.ndarray, rank: int) -> np.ndarray:
    ny, nx, nch = cube.shape
    return pca_denoise_spectra(cube.reshape(-1, nch), rank=rank).reshape(ny, nx, nch)


def reconstruct_spectral_cube(
    px: np.ndarray,
    py: np.ndarray,
    spectra: np.ndarray,
    nx: int,
    ny: int,
    smoothing: float = 1e-3,
    pca_rank: int | None = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct full ``(ny, nx, n_ch)`` spectral cube and optionally apply ``PCA(rank)`` denoising.

    Signed (unclipped) observations are retained during PCA fitting and clipped to ``>= 0``
    only *after* reconstruction so zero-mean detector read noise does not rectify into a
    positive PCA bias at ultra-low dose.
    """
    px_i = np.asarray(px, dtype=np.int64)
    py_i = np.asarray(py, dtype=np.int64)
    spec = np.asarray(spectra, dtype=np.float64)
    n_ch = spec.shape[1]

    if len(px_i) == nx * ny:
        rec_signed = np.zeros((ny, nx, n_ch), dtype=np.float64)
        rec_signed[py_i, px_i, :] = spec
    else:
        pts = np.column_stack([px_i / max(nx - 1, 1), py_i / max(ny - 1, 1)])
        gx, gy = np.meshgrid(np.arange(nx, dtype=np.float64), np.arange(ny, dtype=np.float64))
        grid = np.column_stack([gx.ravel() / max(nx - 1, 1), gy.ravel() / max(ny - 1, 1)])
        rbf = RBFInterpolator(pts, spec, kernel="thin_plate_spline", smoothing=smoothing)
        rec_signed = rbf(grid).reshape(ny, nx, n_ch)

    rec_raw = np.clip(rec_signed, 0.0, None)
    rec_pca = pca_denoise(rec_signed, rank=int(pca_rank)) if pca_rank and int(pca_rank) > 0 else rec_raw.copy()
    return rec_raw, rec_pca


def spectral_cube_metrics(pristine_cube: np.ndarray, rec_cube: np.ndarray) -> dict[str, float]:
    """Compute full spectral-cube relative L2 error (%) and integrated spatial map NRMSE / Pearson r."""
    gt_cube = np.asarray(pristine_cube, dtype=np.float64)
    pr_cube = np.asarray(rec_cube, dtype=np.float64)
    cube_rel_l2_pct = 100.0 * float(np.linalg.norm(pr_cube - gt_cube) / max(float(np.linalg.norm(gt_cube)), 1e-12))

    gt_m = gt_cube.sum(axis=-1)
    pr_m = pr_cube.sum(axis=-1)
    rng = float(np.ptp(gt_m)) or 1.0
    map_nrmse = float(np.sqrt(np.mean((pr_m - gt_m) ** 2)) / rng)
    map_r = float(np.corrcoef(gt_m.ravel(), pr_m.ravel())[0, 1]) if np.std(pr_m) > 0 and np.std(gt_m) > 0 else 0.0
    return {
        "cube_rel_l2_pct": cube_rel_l2_pct,
        "map_nrmse": map_nrmse,
        "map_r": map_r,
    }


def scan_step_metrics(xs: np.ndarray, ys: np.ndarray) -> dict[str, float]:
    """Compute mean Euclidean step distance and total scan path length in pixels."""
    xa = np.asarray(xs, dtype=np.float64)
    ya = np.asarray(ys, dtype=np.float64)
    if len(xa) < 2:
        return {"mean_step_px": 0.0, "total_path_px": 0.0, "n_visits": int(len(xa))}
    steps = np.hypot(np.diff(xa), np.diff(ya))
    return {
        "mean_step_px": float(np.mean(steps)),
        "total_path_px": float(np.sum(steps)),
        "n_visits": int(len(xa)),
    }


@dataclass
class DamageParams:
    full_dwell_dose: float = 40.0  # e-/A^2 delivered by one full-dwell (dwell = 1.0) visit
    eta: float = 0.10  # spill-over fraction per unit Gaussian weight
    sigma_px: float = 1.0  # spill-over Gaussian radius in pixels
    beta: float = 1.0  # dose-rate enhancement amplitude for quickly-following visits
    tau: float = 3.0  # recovery time constant (units of one full-dwell time)
    overhead: float = 0.02  # per-visit settle/blanking time (full-dwell units)
    count_scale: float = 1.0  # 1.0 = recorded counts; <1 = dose-starved regime
    gain: float = 1.9666  # ADU / e-
    read_noise_e: float = 0.0  # per-channel RMS detector read noise in electrons (0 = Poisson only)
    kv: float = 200.0
    temp_k: float = 100.0
    dc: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.dc:
            self.dc = edge_critical_doses(self.kv, self.temp_k)


class DamageSimulator:
    """Stateful scan simulator: issue visits in time order and receive measured spectra."""

    def __init__(self, pristine_cube: np.ndarray, energy: np.ndarray, params: DamageParams, rng: np.random.Generator):
        self.ny, self.nx, self.nch = pristine_cube.shape
        self.energy = energy
        self.p = params
        self.rng = rng
        flat = pristine_cube.reshape(-1, self.nch)
        self.bg, self.nets = decompose_edges(flat, energy)
        # history of visits
        self.hx: list[np.ndarray] = []
        self.hy: list[np.ndarray] = []
        self.hdose: list[np.ndarray] = []
        self.hend: list[np.ndarray] = []
        self.clock = 0.0
        self.total_electron_units = 0.0  # sum of dwell (full-dwell units)

    # ------------------------------------------------------------------ helpers
    def _history(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if not self.hx:
            z = np.zeros(0)
            return z, z, z, z
        return (np.concatenate(self.hx), np.concatenate(self.hy), np.concatenate(self.hdose), np.concatenate(self.hend))

    def _pre_dose(self, xs: np.ndarray, ys: np.ndarray, starts: np.ndarray, dose: np.ndarray) -> np.ndarray:
        """Pre-dose for new visits from history AND earlier visits within the same batch."""
        p = self.p
        hx, hy, hd, he = self._history()
        n = len(xs)
        ends = starts + dose / p.full_dwell_dose
        ax = np.concatenate([hx, xs]).astype(np.float64)
        ay = np.concatenate([hy, ys]).astype(np.float64)
        ad = np.concatenate([hd, dose])
        ae = np.concatenate([he, ends])
        n_hist = len(hx)
        out = np.zeros(n)
        two_s2 = 2.0 * p.sigma_px**2
        chunk = 256
        for c0 in range(0, n, chunk):
            c1 = min(n, c0 + chunk)
            jx = xs[c0:c1, None].astype(np.float64)
            jy = ys[c0:c1, None].astype(np.float64)
            # sources: all visits strictly earlier than visit j (history + earlier in batch)
            n_src = n_hist + c1
            sx, sy, sd, se = ax[:n_src], ay[:n_src], ad[:n_src], ae[:n_src]
            r2 = (jx - sx[None, :]) ** 2 + (jy - sy[None, :]) ** 2
            idx_j = np.arange(c0, c1)[:, None] + n_hist
            earlier = np.arange(n_src)[None, :] < idx_j
            same = r2 < 0.25
            dt = np.maximum(starts[c0:c1, None] - se[None, :], 0.0)
            spill = p.eta * np.exp(-r2 / two_s2) * (1.0 + p.beta * np.exp(-dt / p.tau))
            w = np.where(same, 1.0, spill) * earlier
            out[c0:c1] = w @ sd
        return out

    # ------------------------------------------------------------------ public API
    def measure(self, xs, ys, dwell) -> np.ndarray:
        """Probe pixels (in the given order) with per-visit dwell in (0, 1]; returns spectra
        in full-dwell-equivalent ADU (unbiased for an undamaged sample)."""
        xs = np.asarray(xs, dtype=np.int64)
        ys = np.asarray(ys, dtype=np.int64)
        dwell = np.broadcast_to(np.asarray(dwell, dtype=np.float64), xs.shape).copy()
        p = self.p
        dose = dwell * p.full_dwell_dose
        starts = self.clock + np.concatenate([[0.0], np.cumsum(dwell + p.overhead)[:-1]])
        pre = self._pre_dose(xs, ys, starts, dose)

        flat_idx = ys * self.nx + xs
        expected = self.bg[flat_idx].copy()
        for name, net in self.nets.items():
            dc = p.dc[name]
            during = (dc / dose) * (1.0 - np.exp(-dose / dc))
            surv = np.exp(-pre / dc) * during
            expected += surv[:, None] * net[flat_idx]
        lam = np.clip(expected, 0.0, None) * (dwell[:, None] * p.count_scale / p.gain)
        counts = self.rng.poisson(lam).astype(np.float64)
        if p.read_noise_e > 0.0:
            counts += self.rng.normal(0.0, p.read_noise_e, size=counts.shape)
        spectra = counts * (p.gain / (dwell[:, None] * p.count_scale))

        self.hx.append(xs)
        self.hy.append(ys)
        self.hdose.append(dose)
        self.hend.append(starts + dwell)
        self.clock = float(starts[-1] + dwell[-1] + p.overhead)
        self.total_electron_units += float(dwell.sum())
        return spectra

    def deposited_dose_map(self) -> np.ndarray:
        """Total deposited dose per pixel (direct + spill-over, without dose-rate term)."""
        hx, hy, hd, _ = self._history()
        gx, gy = np.meshgrid(np.arange(self.nx), np.arange(self.ny))
        out = np.zeros((self.ny, self.nx))
        two_s2 = 2.0 * self.p.sigma_px**2
        for c0 in range(0, len(hx), 512):
            sx, sy, sd = hx[c0 : c0 + 512], hy[c0 : c0 + 512], hd[c0 : c0 + 512]
            r2 = (gx[..., None] - sx) ** 2 + (gy[..., None] - sy) ** 2
            w = np.where(r2 < 0.25, 1.0, self.p.eta * np.exp(-r2 / two_s2))
            out += w @ sd
        return out
