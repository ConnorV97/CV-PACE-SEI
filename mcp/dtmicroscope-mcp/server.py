#!/usr/bin/env python3
"""FastMCP stdio server wrapping DTMicroscope STEM digital twin and STEM-Bank-26 catalog."""

from __future__ import annotations

import contextlib
import csv
import io
import os
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Configure non-interactive Matplotlib backend before importing pyplot,
# and redirect any third-party import stdout noise to stderr so stdio JSON-RPC stays clean.
with contextlib.redirect_stdout(sys.stderr):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from fastmcp import FastMCP
    from scipy.interpolate import griddata

DEFAULT_OUT_DIR = Path(
    os.environ.get(
        "DTMICROSCOPE_OUT",
        str(Path(__file__).resolve().parent.parent / "dtmicroscope-out"),
    )
)
DEFAULT_CATALOG_PATH = Path(
    os.environ.get(
        "STEM_BANK_CATALOG",
        str(
            Path(__file__).resolve().parents[2]
            / "datasets"
            / "STEM-Bank-26"
            / "material_catalog.csv"
        ),
    )
)

mcp = FastMCP("dtmicroscope")


@dataclass
class SessionState:
    """Mutable state for the active virtual STEM acquisition session."""

    mode: str = "uninitialized"
    data_source: str = ""
    pyro_uri: str | None = None
    pyro_proxy: Any = None
    stem_obj: Any = None
    survey_images: dict[str, np.ndarray] = field(default_factory=dict)
    spectrum_cubes: dict[str, np.ndarray] = field(default_factory=dict)
    energy_axes: dict[str, np.ndarray] = field(default_factory=dict)
    energy_units: dict[str, str] = field(default_factory=dict)
    channel_info: dict[str, dict[str, Any]] = field(default_factory=dict)
    dose_budget: float = 100.0
    effective_dose_used: float = 0.0
    sampled_points: list[tuple[int, int]] = field(default_factory=list)
    sampled_spectra: dict[tuple[int, int], np.ndarray] = field(default_factory=dict)
    pixel_dwell_used: dict[tuple[int, int], float] = field(default_factory=dict)
    gain_adu_per_e: dict[str, float] = field(default_factory=dict)
    gain_method: dict[str, str] = field(default_factory=dict)
    rng_seed: int = 42
    active_spectrum_channel: str = "Channel_001"
    active_image_channel: str = "Channel_000"


STATE = SessionState()


def _ensure_out_dir() -> Path:
    DEFAULT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    return DEFAULT_OUT_DIR


def _build_synthetic_demo() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a deterministic 32x32x128 2-phase STEM HAADF + EELS demo cube."""
    ny, nx, n_ch = 32, 32, 128
    energy = np.linspace(250.0, 650.0, n_ch, dtype=np.float64)

    yy, xx = np.mgrid[0:ny, 0:nx]
    # Domain 1: core-shell particle centered at (10, 11)
    r1 = np.sqrt((yy - 10.0) ** 2 + (xx - 11.0) ** 2)
    core1 = np.exp(-0.5 * (r1 / 3.2) ** 2)
    shell1 = np.exp(-0.5 * ((r1 - 5.2) / 1.4) ** 2)

    # Domain 2: interface inclusion centered at (22, 21)
    r2 = np.sqrt((yy - 22.0) ** 2 + (xx - 21.0) ** 2)
    core2 = np.exp(-0.5 * (r2 / 3.8) ** 2)

    # Basis spectra (C K-edge ~285 eV, Ti L2,3 ~456/462 eV, O K-edge ~532 eV)
    bg = 0.25 * np.exp(-(energy - 250.0) / 180.0)
    spec_matrix = bg + 1.2 * np.exp(-0.5 * ((energy - 285.0) / 8.0) ** 2)
    spec_core = (
        bg
        + 2.4 * np.exp(-0.5 * ((energy - 456.0) / 5.5) ** 2)
        + 1.8 * np.exp(-0.5 * ((energy - 462.5) / 5.5) ** 2)
        + 1.5 * np.exp(-0.5 * ((energy - 532.0) / 7.0) ** 2)
    )
    spec_shell = (
        bg
        + 1.9 * np.exp(-0.5 * ((energy - 532.0) / 6.5) ** 2)
        + 1.1 * np.exp(-0.5 * ((energy - 398.0) / 7.0) ** 2)
    )

    w_core = np.clip(core1 + 0.85 * core2, 0.0, 1.0)
    w_shell = np.clip(shell1, 0.0, 1.0)
    w_matrix = np.clip(1.0 - 0.65 * w_core - 0.45 * w_shell, 0.1, 1.0)

    rng = np.random.default_rng(42)
    cube = (
        w_matrix[..., None] * spec_matrix[None, None, :]
        + w_core[..., None] * spec_core[None, None, :]
        + w_shell[..., None] * spec_shell[None, None, :]
    )
    cube += rng.normal(0.0, 0.03, size=cube.shape)
    cube = np.clip(cube, 0.0, None).astype(np.float32)

    haadf = (1.0 + 2.6 * w_core + 1.2 * w_shell + rng.normal(0.0, 0.04, size=(ny, nx))).astype(
        np.float32
    )
    return haadf, cube, energy


def _reset_sampling(dose_budget: float) -> None:
    if dose_budget <= 0:
        raise ValueError("dose_budget must be > 0")
    STATE.dose_budget = float(dose_budget)
    STATE.effective_dose_used = 0.0
    STATE.sampled_points = []
    STATE.sampled_spectra = {}
    STATE.pixel_dwell_used = {}


def _estimate_gain_adu_per_e(cube: np.ndarray, energy: np.ndarray | None = None, units: str = "") -> tuple[float, str]:
    """Estimate effective detector conversion gain g (ADU / e-) from flat pre-edge spectral differences."""
    arr = np.asarray(cube, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[-1] < 8:
        return 1.0, "fallback_unit_gain"

    n_ch = arr.shape[-1]
    pre_mask = None
    if energy is not None and energy.shape[0] == n_ch and units.strip().lower() == "ev":
        e_min, e_max = float(np.min(energy)), float(np.max(energy))
        if e_max > 270.0 and e_min < 270.0:
            candidate = energy < 270.0
            if int(np.sum(candidate)) >= 16:
                pre_mask = candidate

    if pre_mask is not None:
        region = arr[:, :, pre_mask]
        method = "pre_edge_var_over_mean(<270eV)"
    else:
        k = max(8, n_ch // 10)
        region = arr[:, :, :k]
        method = "low_loss_tail_var_over_mean(10%)"

    mean_val = float(np.mean(region))
    if not np.isfinite(mean_val) or mean_val <= 1.0:
        return 1.0, "fallback_low_signal"

    diffs = np.diff(region, axis=-1)
    # High-pass spectral differencing removes smooth power-law slope; Var(diff)/2 estimates shot variance.
    shot_var = float(np.var(diffs)) / 2.0
    if not np.isfinite(shot_var) or shot_var <= 0.0:
        return 1.0, "fallback_zero_variance"

    g_raw = shot_var / mean_val
    g_clipped = float(np.clip(g_raw, 0.05, 500.0))
    return round(g_clipped, 6), method


def _refresh_gain_calibration() -> None:
    STATE.gain_adu_per_e = {}
    STATE.gain_method = {}
    for ch, cube in STATE.spectrum_cubes.items():
        energy = STATE.energy_axes.get(ch)
        units = STATE.energy_units.get(ch, "")
        g, method = _estimate_gain_adu_per_e(cube, energy, units)
        STATE.gain_adu_per_e[ch] = g
        STATE.gain_method[ch] = method


def _thin_spectrum(
    spec: np.ndarray,
    dwell_fraction: float,
    gain: float,
    rng: np.random.Generator,
    read_noise_e: float = 3.0,
) -> np.ndarray:
    """Thin a recorded spectrum to dwell_fraction in [0, 1] using gain-calibrated binomial/Poisson statistics."""
    if dwell_fraction >= 1.0 - 1e-12:
        return np.asarray(spec, dtype=np.float64)
    g = max(float(gain), 1e-6)
    n_e = np.floor(np.maximum(np.asarray(spec, dtype=np.float64), 0.0) / g).astype(np.int64)
    if np.any(n_e > 1_000_000_000):
        k_e = rng.poisson(n_e.astype(np.float64) * dwell_fraction).astype(np.float64)
    else:
        k_e = rng.binomial(n_e, dwell_fraction).astype(np.float64)
    if read_noise_e > 0.0:
        # Preserve effective dark readout floor scaled by sqrt(1 - p) relative to full dwell.
        k_e = k_e + rng.normal(0.0, read_noise_e * float(np.sqrt(max(0.0, 1.0 - dwell_fraction))), size=spec.shape)
    return np.maximum(0.0, k_e * g).astype(np.float64)


def _downsample_spectrum(spec: np.ndarray, energy: np.ndarray, max_bins: int = 128) -> tuple[list[float], list[float], bool]:
    n = spec.shape[0]
    if n <= max_bins:
        return (
            [round(float(v), 6) for v in spec],
            [round(float(e), 4) for e in energy],
            False,
        )
    idx = np.linspace(0, n - 1, max_bins, dtype=int)
    return (
        [round(float(v), 6) for v in spec[idx]],
        [round(float(e), 4) for e in energy[idx]],
        True,
    )


def _load_h5_via_dtmicroscope(path: Path) -> None:
    with contextlib.redirect_stdout(sys.stderr):
        from DTMicroscope.base.stem import STEM

        stem = STEM()
        stem._load_dataset(str(path))
        stem._parse_dataset()
        info = stem.get_dataset_info()

    STATE.stem_obj = stem
    STATE.survey_images = {}
    STATE.spectrum_cubes = {}
    STATE.energy_axes = {}
    STATE.energy_units = {}
    STATE.channel_info = {}

    info_map = dict(info)
    for key in info_map.get("channel_keys", []):
        ds = stem.dataset[key]
        arr = np.asarray(ds)
        STATE.channel_info[key] = {
            "shape": list(arr.shape),
            "quantity": str(getattr(ds, "quantity", "")),
            "units": str(getattr(ds, "units", "")),
            "data_type": str(getattr(ds, "data_type", "")),
        }
        if arr.ndim == 2:
            STATE.survey_images[key] = arr
        elif arr.ndim == 3:
            STATE.spectrum_cubes[key] = arr
            with contextlib.redirect_stdout(sys.stderr):
                e_axis = np.asarray(stem.get_spectrum_image_e_axis(key), dtype=np.float64)
            STATE.energy_axes[key] = e_axis
            STATE.energy_units[key] = str(getattr(ds.dim_2, "units", "channel"))

    if not STATE.survey_images and STATE.spectrum_cubes:
        first_sp = next(iter(STATE.spectrum_cubes))
        STATE.survey_images["Channel_000"] = STATE.spectrum_cubes[first_sp].sum(axis=-1)

    if not STATE.survey_images or not STATE.spectrum_cubes:
        raise ValueError(
            f"NSID HDF5 file {path} must contain at least one 2D image and/or 3D spectrum image; "
            f"found channels: {list(STATE.channel_info.keys())}"
        )

    STATE.active_image_channel = next(iter(STATE.survey_images))
    STATE.active_spectrum_channel = next(iter(STATE.spectrum_cubes))


def _detect_dm_spectral_axis(data_shape: tuple[int, ...], axes: list[dict[str, Any]]) -> int:
    """Identify which axis of a 3D DM signal is the spectral/energy axis."""
    if len(axes) == 3:
        spectral_units = {"ev", "kev", "mev", "cm-1", "cm^-1", "1/cm", "nm^-1"}
        spectral_tokens = ("energy", "eels", "eds", "xray", "x-ray", "spectr", "channel", "shift")
        for idx, ax in enumerate(axes):
            units = str(ax.get("units", "")).strip().lower()
            name = str(ax.get("name", "")).strip().lower()
            if units in spectral_units or any(tok in name for tok in spectral_tokens):
                return idx
        non_nav = [idx for idx, ax in enumerate(axes) if ax.get("navigate") is False]
        if len(non_nav) == 1:
            return non_nav[0]
    if len(data_shape) == 3 and data_shape[0] >= 256 and data_shape[0] >= 4 * max(data_shape[1], data_shape[2]):
        return 0
    return 2


def _load_dm_file(path: Path) -> None:
    with contextlib.redirect_stdout(sys.stderr):
        from rsciio.digitalmicrograph import file_reader

        loaded = file_reader(str(path))
    signals = loaded if isinstance(loaded, list) else [loaded]

    STATE.stem_obj = None
    STATE.survey_images = {}
    STATE.spectrum_cubes = {}
    STATE.energy_axes = {}
    STATE.energy_units = {}
    STATE.channel_info = {}

    for i, sig in enumerate(signals):
        data = np.asarray(sig["data"])
        key = f"Channel_{i:03d}"
        axes = sig.get("axes", [])
        if data.ndim == 2:
            STATE.survey_images[key] = data
            STATE.channel_info[key] = {"shape": list(data.shape), "data_type": "IMAGE"}
        elif data.ndim == 3:
            spec_idx = _detect_dm_spectral_axis(data.shape, axes)
            e_ax_meta = axes[spec_idx] if len(axes) == 3 else {}
            if spec_idx != 2:
                data = np.moveaxis(data, spec_idx, -1)
            if len(axes) == 3:
                spatial_axes = [ax for j, ax in enumerate(axes) if j != spec_idx]
                spatial_names = tuple(str(ax.get("name", "")).strip().lower() for ax in spatial_axes)
                if spatial_names == ("x", "y"):
                    data = np.swapaxes(data, 0, 1)
            n_ch = data.shape[-1]
            scale = float(e_ax_meta.get("scale", 1.0))
            offset = float(e_ax_meta.get("offset", 0.0))
            units = str(e_ax_meta.get("units") or "channel")
            e_axis = offset + scale * np.arange(n_ch, dtype=np.float64)
            STATE.spectrum_cubes[key] = data
            STATE.energy_axes[key] = e_axis
            STATE.energy_units[key] = units
            STATE.channel_info[key] = {"shape": list(data.shape), "data_type": "SPECTRAL_IMAGE", "units": units}

    if not STATE.survey_images and STATE.spectrum_cubes:
        first_sp = next(iter(STATE.spectrum_cubes))
        survey_img = STATE.spectrum_cubes[first_sp].sum(axis=-1)
        survey_key = "Survey_Integrated" if "Channel_000" in STATE.spectrum_cubes else "Channel_000"
        STATE.survey_images[survey_key] = survey_img
        STATE.channel_info[survey_key] = {"shape": list(survey_img.shape), "data_type": "IMAGE", "units": "counts"}
    if not STATE.spectrum_cubes:
        raise ValueError(f"File {path} did not contain a 3D spectrum cube for point sampling.")

    STATE.active_image_channel = next(iter(STATE.survey_images))
    STATE.active_spectrum_channel = next(iter(STATE.spectrum_cubes))


def _load_npz_file(path: Path) -> None:
    npz = np.load(path, allow_pickle=False)
    STATE.stem_obj = None
    STATE.survey_images = {}
    STATE.spectrum_cubes = {}
    STATE.energy_axes = {}
    STATE.energy_units = {}
    STATE.channel_info = {}

    image = None
    cube = None
    energy = None
    for k in npz.files:
        arr = np.asarray(npz[k])
        if arr.ndim == 2 and image is None:
            image = arr
        elif arr.ndim == 3 and cube is None:
            cube = arr
        elif arr.ndim == 1 and energy is None:
            energy = arr

    if cube is None:
        raise ValueError(f"NPZ file {path} must contain at least one 3D array (ny, nx, n_ch).")
    if image is None:
        image = cube.sum(axis=-1)
    if energy is None or energy.shape[0] != cube.shape[-1]:
        energy = np.arange(cube.shape[-1], dtype=np.float64)

    STATE.survey_images["Channel_000"] = image
    STATE.spectrum_cubes["Channel_001"] = cube
    STATE.energy_axes["Channel_001"] = energy
    STATE.energy_units["Channel_001"] = "channel"
    STATE.channel_info["Channel_000"] = {"shape": list(image.shape), "data_type": "IMAGE"}
    STATE.channel_info["Channel_001"] = {"shape": list(cube.shape), "data_type": "SPECTRAL_IMAGE"}
    STATE.active_image_channel = "Channel_000"
    STATE.active_spectrum_channel = "Channel_001"


def _load_pyro_remote(pyro_uri: str, data_source: str | None) -> None:
    with contextlib.redirect_stdout(sys.stderr):
        import Pyro5.api

        proxy = Pyro5.api.Proxy(pyro_uri)
        if data_source and data_source != "synthetic_demo":
            proxy.initialize_microscope("STEM")
            proxy.register_data(data_source)
        img_list, img_shape, img_dtype = proxy.get_overview_image()
        cube_list, cube_shape, cube_dtype = proxy.get_spectrum_image("Channel_001")
        e_list, e_shape, e_dtype = proxy.get_spectrum_image_e_axis("Channel_001")

    img = np.asarray(img_list, dtype=img_dtype).reshape(img_shape)
    cube = np.asarray(cube_list, dtype=cube_dtype).reshape(cube_shape)
    energy = np.asarray(e_list, dtype=e_dtype).reshape(e_shape)

    STATE.pyro_uri = pyro_uri
    STATE.pyro_proxy = proxy
    STATE.stem_obj = None
    STATE.survey_images = {"Channel_000": img}
    STATE.spectrum_cubes = {"Channel_001": cube}
    STATE.energy_axes = {"Channel_001": energy}
    STATE.energy_units = {"Channel_001": "eV"}
    STATE.channel_info = {
        "Channel_000": {"shape": list(img.shape), "data_type": "IMAGE"},
        "Channel_001": {"shape": list(cube.shape), "data_type": "SPECTRAL_IMAGE"},
    }
    STATE.active_image_channel = "Channel_000"
    STATE.active_spectrum_channel = "Channel_001"


def _require_initialized(spectrum_channel: str | None = None) -> str:
    if STATE.mode == "uninitialized":
        load_dataset("synthetic_demo", dose_budget=100)
    ch = spectrum_channel or STATE.active_spectrum_channel
    if ch not in STATE.spectrum_cubes:
        raise ValueError(
            f"Unknown spectrum_channel '{ch}'. Available: {list(STATE.spectrum_cubes.keys())}"
        )
    return ch


def _sample_single_point(
    x: int,
    y: int,
    sp_ch: str,
    dwell_fraction: float = 1.0,
    full_resolution: bool = False,
    energy_window: list[float] | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    cube = STATE.spectrum_cubes[sp_ch]
    energy = STATE.energy_axes[sp_ch]
    ny, nx, _ = cube.shape

    if not (0 <= x < nx and 0 <= y < ny):
        raise ValueError(f"Coordinates (x={x}, y={y}) out of bounds for grid width={nx}, height={ny}.")
    if not (0.0 < dwell_fraction <= 1.0):
        raise ValueError(f"dwell_fraction must be in (0, 1], got {dwell_fraction}.")
    if energy_window is not None:
        if len(energy_window) != 2 or energy_window[0] > energy_window[1]:
            raise ValueError(f"energy_window must be [e_min, e_max] with e_min <= e_max, got {energy_window}.")

    gain = float(STATE.gain_adu_per_e.get(sp_ch, 1.0))
    pt = (int(x), int(y))
    prev_dwell = STATE.pixel_dwell_used.get(pt, 0.0)
    already_sampled = pt in STATE.sampled_spectra and abs(prev_dwell - dwell_fraction) < 1e-9

    if not already_sampled:
        if STATE.effective_dose_used + dwell_fraction > STATE.dose_budget + 1e-9:
            raise ValueError(
                f"Dose budget exhausted ({STATE.effective_dose_used:.4f}/{STATE.dose_budget:.4f} effective dwell units). "
                "Call reset_session() or load_dataset() to allocate a new budget."
            )
        if STATE.mode == "pyro" and STATE.pyro_proxy is not None:
            with contextlib.redirect_stdout(sys.stderr):
                arr_list, arr_shape, arr_dtype = STATE.pyro_proxy.get_point_data(sp_ch, y, x)
            raw_spec = np.asarray(arr_list, dtype=arr_dtype).reshape(arr_shape)
        else:
            raw_spec = np.asarray(cube[y, x, :], dtype=np.float64)

        rng_seed = STATE.rng_seed + len(STATE.sampled_points) * 1009 + pt[1] * 131 + pt[0] if seed is None else int(seed)
        rng = np.random.default_rng(rng_seed)
        spec = _thin_spectrum(raw_spec, dwell_fraction=float(dwell_fraction), gain=gain, rng=rng)

        if pt not in STATE.sampled_spectra:
            STATE.sampled_points.append(pt)
        STATE.sampled_spectra[pt] = spec
        STATE.pixel_dwell_used[pt] = float(dwell_fraction)
        STATE.effective_dose_used += float(dwell_fraction)
    else:
        spec = STATE.sampled_spectra[pt]

    # Slice energy window if requested (always returned at native dispersion, never downsampled).
    view_spec = spec
    view_energy = energy
    applied_window = None
    if energy_window is not None:
        e_min, e_max = float(energy_window[0]), float(energy_window[1])
        mask = (energy >= e_min) & (energy <= e_max)
        if not np.any(mask):
            raise ValueError(
                f"energy_window [{e_min}, {e_max}] contains no channels in [{float(energy[0]):.2f}, {float(energy[-1]):.2f}]."
            )
        view_spec = spec[mask]
        view_energy = energy[mask]
        applied_window = [round(float(view_energy[0]), 4), round(float(view_energy[-1]), 4)]

    peak_idx = int(np.argmax(view_spec))
    if full_resolution or applied_window is not None:
        spec_ds = [round(float(v), 6) for v in view_spec]
        energy_ds = [round(float(e), 4) for e in view_energy]
        was_downsampled = False
    else:
        spec_ds, energy_ds, was_downsampled = _downsample_spectrum(view_spec, view_energy)

    return {
        "x": pt[0],
        "y": pt[1],
        "cached": already_sampled,
        "dwell_fraction": round(float(dwell_fraction), 6),
        "gain_adu_per_e": round(gain, 6),
        "energy_window": applied_window,
        "effective_dose_units": round(float(STATE.effective_dose_used), 6),
        "integrated_intensity": round(float(np.sum(view_spec)), 6),
        "peak_value": round(float(view_spec[peak_idx]), 6),
        "peak_energy": round(float(view_energy[peak_idx]), 4),
        "energy_units": STATE.energy_units.get(sp_ch, "channel"),
        "raw_channels": int(view_spec.shape[0]),
        "downsampled": was_downsampled,
        "energy_axis": energy_ds,
        "spectrum": spec_ds,
    }


@mcp.tool()
def load_dataset(
    data_source: str = "synthetic_demo",
    dose_budget: float = 100.0,
    pyro_uri: str | None = None,
) -> dict[str, Any]:
    """Load a virtual STEM + spectrum dataset into DTMicroscope and reset the dose budget.

    Args:
        data_source: 'synthetic_demo' for the built-in 32x32x128 2-phase demo cube,
            or a local path to an NSID .h5, .dm3, .dm4, or .npz file.
        dose_budget: Maximum effective dwell units permitted (1.0 = one full-dwell pixel).
        pyro_uri: Optional Pyro5 URI (e.g. 'PYRO:microscope.server@localhost:9091')
            to attach to a running DTMicroscope Pyro5 STEM daemon.
    """
    STATE.pyro_uri = None
    STATE.pyro_proxy = None

    if pyro_uri:
        _load_pyro_remote(pyro_uri, data_source)
        STATE.mode = "pyro"
        STATE.data_source = data_source
    elif data_source == "synthetic_demo":
        haadf, cube, energy = _build_synthetic_demo()
        STATE.mode = "synthetic_demo"
        STATE.data_source = "synthetic_demo"
        STATE.stem_obj = None
        STATE.survey_images = {"Channel_000": haadf}
        STATE.spectrum_cubes = {"Channel_001": cube}
        STATE.energy_axes = {"Channel_001": energy}
        STATE.energy_units = {"Channel_001": "eV"}
        STATE.channel_info = {
            "Channel_000": {"shape": list(haadf.shape), "data_type": "IMAGE", "units": "counts"},
            "Channel_001": {"shape": list(cube.shape), "data_type": "SPECTRAL_IMAGE", "units": "eV"},
        }
        STATE.active_image_channel = "Channel_000"
        STATE.active_spectrum_channel = "Channel_001"
    else:
        path = Path(data_source).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        suffix = path.suffix.lower()
        if suffix in {".h5", ".hdf5", ".nsid"}:
            _load_h5_via_dtmicroscope(path)
            STATE.mode = "h5_dtmicroscope"
        elif suffix in {".dm3", ".dm4"}:
            _load_dm_file(path)
            STATE.mode = "dm_rsciio"
        elif suffix == ".npz":
            _load_npz_file(path)
            STATE.mode = "npz"
        else:
            raise ValueError(f"Unsupported file extension '{suffix}'. Expected .h5, .dm3, .dm4, or .npz.")
        STATE.data_source = str(path)

    _refresh_gain_calibration()
    _reset_sampling(dose_budget)
    return get_dataset_info()


@mcp.tool()
def get_dataset_info() -> dict[str, Any]:
    """Return active virtual microscope dataset dimensions, channels, gain calibration, and dose budget status."""
    if STATE.mode == "uninitialized":
        load_dataset("synthetic_demo", dose_budget=100)

    sp_ch = STATE.active_spectrum_channel
    cube = STATE.spectrum_cubes[sp_ch]
    energy = STATE.energy_axes[sp_ch]
    ny, nx, n_ch = cube.shape
    return {
        "mode": STATE.mode,
        "data_source": STATE.data_source,
        "pyro_uri": STATE.pyro_uri,
        "active_image_channel": STATE.active_image_channel,
        "active_spectrum_channel": sp_ch,
        "grid_height_ny": int(ny),
        "grid_width_nx": int(nx),
        "spectral_channels": int(n_ch),
        "total_pixels": int(ny * nx),
        "energy_range": [round(float(energy[0]), 4), round(float(energy[-1]), 4)],
        "energy_units": STATE.energy_units.get(sp_ch, "channel"),
        "channels": STATE.channel_info,
        "gain_adu_per_e": STATE.gain_adu_per_e.get(sp_ch, 1.0),
        "gain_method": STATE.gain_method.get(sp_ch, "uncalibrated"),
        "dose_budget": STATE.dose_budget,
        "samples_used": len(STATE.sampled_points),
        "effective_dose_units": round(float(STATE.effective_dose_used), 6),
        "remaining_budget": round(float(STATE.dose_budget - STATE.effective_dose_used), 6),
    }


@mcp.tool()
def get_survey_image(channel_key: str | None = None, save_png: bool = True) -> dict[str, Any]:
    """Return summary statistics for the survey STEM image and optionally save a PNG preview."""
    if STATE.mode == "uninitialized":
        load_dataset("synthetic_demo", dose_budget=100)

    ch = channel_key or STATE.active_image_channel
    if ch not in STATE.survey_images:
        raise ValueError(f"Unknown image channel '{ch}'. Available: {list(STATE.survey_images.keys())}")

    img = np.asarray(STATE.survey_images[ch], dtype=np.float64)
    png_path = None
    if save_png:
        out_dir = _ensure_out_dir()
        png_file = out_dir / f"survey_{ch}_{uuid.uuid4().hex[:8]}.png"
        fig, ax = plt.subplots(figsize=(5, 5), dpi=140)
        im = ax.imshow(img, cmap="inferno", origin="upper")
        ax.set_title(f"Survey Image ({ch})")
        ax.set_xlabel("x (px)")
        ax.set_ylabel("y (px)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(png_file)
        plt.close(fig)
        png_path = str(png_file)

    return {
        "channel_key": ch,
        "shape": [int(img.shape[0]), int(img.shape[1])],
        "min": round(float(np.min(img)), 6),
        "max": round(float(np.max(img)), 6),
        "mean": round(float(np.mean(img)), 6),
        "std": round(float(np.std(img)), 6),
        "percentiles": {
            "p5": round(float(np.percentile(img, 5)), 6),
            "p50": round(float(np.percentile(img, 50)), 6),
            "p95": round(float(np.percentile(img, 95)), 6),
        },
        "png_path": png_path,
    }


@mcp.tool()
def acquire_spectrum(
    x: int,
    y: int,
    spectrum_channel: str | None = None,
    dwell_fraction: float = 1.0,
    full_resolution: bool = False,
    energy_window: list[float] | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Acquire a spectrum at (x, y) with optional gain-calibrated dwell thinning and full-res edge windowing."""
    sp_ch = _require_initialized(spectrum_channel)
    res = _sample_single_point(
        x,
        y,
        sp_ch,
        dwell_fraction=dwell_fraction,
        full_resolution=full_resolution,
        energy_window=energy_window,
        seed=seed,
    )
    res["dose_budget"] = check_dose_budget()
    return res


@mcp.tool()
def acquire_batch(
    points: list[list[int]],
    spectrum_channel: str | None = None,
    dwell_fraction: float = 1.0,
    seed: int | None = None,
) -> dict[str, Any]:
    """Acquire spectra for a list of [x, y] pixel coordinates while enforcing effective dose budget."""
    sp_ch = _require_initialized(spectrum_channel)
    results = []
    for idx, pt in enumerate(points):
        if len(pt) != 2:
            raise ValueError(f"Each point must be [x, y], got: {pt}")
        pt_seed = None if seed is None else int(seed) + idx
        item = _sample_single_point(
            int(pt[0]),
            int(pt[1]),
            sp_ch,
            dwell_fraction=dwell_fraction,
            seed=pt_seed,
        )
        # Keep batch responses compact by returning summary metrics.
        results.append(
            {
                "x": item["x"],
                "y": item["y"],
                "cached": item["cached"],
                "dwell_fraction": item["dwell_fraction"],
                "integrated_intensity": item["integrated_intensity"],
                "peak_value": item["peak_value"],
                "peak_energy": item["peak_energy"],
            }
        )
    return {
        "acquired_count": len(results),
        "dwell_fraction": round(float(dwell_fraction), 6),
        "points": results,
        "dose_budget": check_dose_budget(),
    }


@mcp.tool()
def check_dose_budget() -> dict[str, Any]:
    """Return current dose consumption, remaining budget, effective dwell units, and gain calibration."""
    if STATE.mode == "uninitialized":
        load_dataset("synthetic_demo", dose_budget=100)
    sp_ch = STATE.active_spectrum_channel
    cube = STATE.spectrum_cubes[sp_ch]
    total_pixels = int(cube.shape[0] * cube.shape[1])
    used = len(STATE.sampled_points)
    eff = float(STATE.effective_dose_used)
    return {
        "samples_used": used,
        "dose_budget": STATE.dose_budget,
        "remaining": round(float(STATE.dose_budget - eff), 6),
        "total_pixels": total_pixels,
        "fraction_sampled": round(used / total_pixels, 6) if total_pixels else 0.0,
        "sampled_points_count": used,
        "effective_dose_units": round(eff, 6),
        "remaining_effective_dose": round(float(STATE.dose_budget - eff), 6),
        "effective_dose_fraction": round(eff / total_pixels, 6) if total_pixels else 0.0,
        "gain_adu_per_e": STATE.gain_adu_per_e.get(sp_ch, 1.0),
        "gain_method": STATE.gain_method.get(sp_ch, "uncalibrated"),
    }


@mcp.tool()
def reset_session(dose_budget: float = 100.0) -> dict[str, Any]:
    """Clear all acquired spectral points and set a new dose budget without reloading the dataset."""
    if STATE.mode == "uninitialized":
        load_dataset("synthetic_demo", dose_budget=dose_budget)
    else:
        _reset_sampling(dose_budget)
    return check_dose_budget()


@mcp.tool()
def evaluate_reconstruction(method: str = "linear") -> dict[str, Any]:
    """Reconstruct the full 2D integrated-intensity map and 3D cube from sampled points and score vs ground truth."""
    sp_ch = _require_initialized()
    if len(STATE.sampled_points) < 3:
        raise ValueError("Need at least 3 sampled points to evaluate spatial reconstruction.")
    if method not in {"linear", "nearest", "cubic"}:
        raise ValueError(f"Unsupported interpolation method '{method}'. Use 'linear', 'nearest', or 'cubic'.")

    gt_cube = np.asarray(STATE.spectrum_cubes[sp_ch], dtype=np.float64)
    ny, nx, _ = gt_cube.shape
    gt_map = gt_cube.sum(axis=-1)

    pts = np.asarray(STATE.sampled_points, dtype=np.float64)  # (N, 2) -> (x, y)
    # Normalize thinned acquisitions back to nominal-dwell count rate for unbiased spatial reconstruction.
    vals_cube = np.asarray(
        [
            STATE.sampled_spectra[(int(x), int(y))] / max(STATE.pixel_dwell_used.get((int(x), int(y)), 1.0), 1e-6)
            for x, y in STATE.sampled_points
        ]
    )
    vals_map = vals_cube.sum(axis=-1)

    grid_x, grid_y = np.meshgrid(np.arange(nx, dtype=np.float64), np.arange(ny, dtype=np.float64))

    recon_map = griddata(pts, vals_map, (grid_x, grid_y), method=method)
    if np.isnan(recon_map).any():
        nearest_map = griddata(pts, vals_map, (grid_x, grid_y), method="nearest")
        recon_map = np.where(np.isnan(recon_map), nearest_map, recon_map)

    recon_cube = griddata(pts, vals_cube, (grid_x, grid_y), method=method)
    if np.isnan(recon_cube).any():
        nearest_cube = griddata(pts, vals_cube, (grid_x, grid_y), method="nearest")
        recon_cube = np.where(np.isnan(recon_cube), nearest_cube, recon_cube)

    diff_map = recon_map - gt_map
    rmse_map = float(np.sqrt(np.mean(diff_map**2)))
    gt_range = float(np.max(gt_map) - np.min(gt_map))
    nrmse_map = float(rmse_map / gt_range) if gt_range > 0 else 0.0
    mae_map = float(np.mean(np.abs(diff_map)))

    if np.std(gt_map) > 0 and np.std(recon_map) > 0:
        pearson_r = float(np.corrcoef(gt_map.ravel(), recon_map.ravel())[0, 1])
    else:
        pearson_r = 0.0

    cube_rmse = float(np.sqrt(np.mean((recon_cube - gt_cube) ** 2)))
    total_pixels = int(ny * nx)
    used = len(STATE.sampled_points)
    eff_used = float(STATE.effective_dose_used) if STATE.effective_dose_used > 0 else float(used)

    out_dir = _ensure_out_dir()
    cmp_file = out_dir / f"recon_{method}_{uuid.uuid4().hex[:8]}.png"
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), dpi=140)
    vmin, vmax = float(np.min(gt_map)), float(np.max(gt_map))
    axes[0].imshow(gt_map, cmap="viridis", vmin=vmin, vmax=vmax)
    axes[0].set_title("Ground Truth Integrated Map")
    axes[1].imshow(recon_map, cmap="viridis", vmin=vmin, vmax=vmax)
    axes[1].scatter(pts[:, 0], pts[:, 1], c="red", s=14, marker="x", label=f"N={used}")
    axes[1].set_title(f"Reconstructed ({method}, N={used})")
    axes[1].legend(loc="lower right", fontsize=8)
    err_im = axes[2].imshow(np.abs(diff_map), cmap="magma")
    axes[2].set_title(f"Abs Error (NRMSE={nrmse_map:.3f})")
    fig.colorbar(err_im, ax=axes[2], fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(cmp_file)
    plt.close(fig)

    return {
        "method": method,
        "samples_used": used,
        "effective_dose_units": round(eff_used, 6),
        "total_pixels": total_pixels,
        "dose_reduction_factor": round(total_pixels / eff_used, 2),
        "map_rmse": round(rmse_map, 6),
        "map_nrmse": round(nrmse_map, 6),
        "map_mae": round(mae_map, 6),
        "map_pearson_r": round(pearson_r, 6),
        "cube_rmse": round(cube_rmse, 6),
        "comparison_png_path": str(cmp_file),
    }


@mcp.tool()
def query_stem_bank_catalog(
    sample: str = "",
    elements: list[str] | None = None,
    has_eds: bool = False,
    has_eels: bool = False,
    has_coupled: bool = False,
    min_images: int = 0,
    limit: int = 15,
) -> dict[str, Any]:
    """Search the local STEM-Bank-26 material_catalog.csv index by sample keyword, elements, and modalities."""
    if not DEFAULT_CATALOG_PATH.exists():
        raise FileNotFoundError(f"STEM-Bank-26 catalog CSV not found at {DEFAULT_CATALOG_PATH}")

    sample_q = sample.strip().lower()
    req_elems = {e.strip().lower() for e in (elements or []) if e.strip()}
    matches: list[dict[str, Any]] = []

    with DEFAULT_CATALOG_PATH.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if sample_q:
                haystack = f"{row.get('refined_sample', '')} {row.get('refined_session_key', '')}".lower()
                if sample_q not in haystack:
                    continue
            row_elems = {
                tok.strip().lower()
                for tok in row.get("elements", "").replace(";", ",").split(",")
                if tok.strip()
            }
            if req_elems and not req_elems.issubset(row_elems):
                continue
            if has_eds and int(row.get("has_eds", 0) or 0) != 1:
                continue
            if has_eels and int(row.get("has_eels", 0) or 0) != 1:
                continue
            if has_coupled and int(row.get("has_eds_plus_eels", 0) or 0) != 1:
                continue
            img_count = int(row.get("standalone_image_count", 0) or 0)
            if img_count < min_images:
                continue

            matches.append(
                {
                    "refined_session_id": int(row["refined_session_id"]),
                    "refined_session_key": row["refined_session_key"],
                    "refined_sample": row["refined_sample"],
                    "elements": row["elements"],
                    "file_count": int(row.get("file_count", 0) or 0),
                    "standalone_image_count": img_count,
                    "si_count": int(row.get("si_count", 0) or 0),
                    "eds_only_si_count": int(row.get("eds_only_si_count", 0) or 0),
                    "eels_only_si_count": int(row.get("eels_only_si_count", 0) or 0),
                    "eds_plus_eels_si_count": int(row.get("eds_plus_eels_si_count", 0) or 0),
                    "hf_bucket_url": row.get("hf_bucket_url", ""),
                }
            )

    matches.sort(key=lambda r: (r["eds_plus_eels_si_count"], r["si_count"], r["standalone_image_count"]), reverse=True)
    capped = matches[: max(1, min(limit, 100))]
    return {
        "catalog_path": str(DEFAULT_CATALOG_PATH),
        "total_matches": len(matches),
        "returned": len(capped),
        "sessions": capped,
    }


if __name__ == "__main__":
    mcp.run()
