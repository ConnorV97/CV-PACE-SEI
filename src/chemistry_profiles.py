"""Pluggable chemistry calibration profiles for PACE-SEI (Layer 1).

Separates specimen-specific radiolysis thresholds and optional EELS edge windows from the
chemistry-agnostic active scanning policy. Profiles live as JSON files in ``profiles/``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sei_physics import DEFAULT_CRYO_PROTECT, beta_squared, radiolysis_factor

PROFILES_DIR = Path(__file__).resolve().parent.parent / "profiles"


@dataclass(frozen=True)
class ChemistryProfile:
    """Specimen radiolysis calibration and optional spectral ROI windows."""

    name: str
    description: str
    limiting_phase: str
    cryo_protect: float
    phase_dc300_e_a2: dict[str, float]
    roi_energy_windows: dict[str, dict[str, Any]] | None = None

    def critical_doses(self, kv: float = 200.0, temp_k: float = 100.0) -> dict[str, float]:
        """Scale 300 kV RT critical doses to (kv, temp_k) via Bethe beta^2 and cryo factor."""
        rel_beta = beta_squared(kv) / beta_squared(300.0)
        cryo = radiolysis_factor(temp_k, cp=self.cryo_protect)
        return {
            phase: round(float(dc300) * rel_beta * cryo, 4)
            for phase, dc300 in self.phase_dc300_e_a2.items()
        }

    def limiting_critical_dose(self, kv: float = 200.0, temp_k: float = 100.0) -> float:
        """Return limiting critical dose Dc_limiting(kv, temp_k) in e-/A^2."""
        doses = self.critical_doses(kv=kv, temp_k=temp_k)
        if self.limiting_phase in doses:
            return float(doses[self.limiting_phase])
        return float(min(doses.values()))

    def compute_dwell_cap(
        self,
        nominal_pixel_dose_e_a2: float,
        kv: float = 200.0,
        temp_k: float = 100.0,
        safety_factor: float = 0.5,
        min_dwell: float = 0.05,
    ) -> dict[str, float]:
        """Compute sub-critical per-visit dwell_cap from nominal full-dwell dose and limiting Dc."""
        dc_lim = self.limiting_critical_dose(kv=kv, temp_k=temp_k)
        max_safe = float(safety_factor) * dc_lim
        nom = max(float(nominal_pixel_dose_e_a2), 1e-9)
        dwell_cap = float(np.clip(max_safe / nom, float(min_dwell), 1.0))
        eff_dose = dwell_cap * float(nominal_pixel_dose_e_a2)
        d_over_dc = eff_dose / max(dc_lim, 1e-9)
        return {
            "dc_limiting_e_a2": round(dc_lim, 4),
            "safety_factor": round(float(safety_factor), 4),
            "max_safe_dose_e_a2": round(max_safe, 4),
            "nominal_pixel_dose_e_a2": round(float(nominal_pixel_dose_e_a2), 4),
            "dwell_cap": round(dwell_cap, 6),
            "effective_dose_at_cap_e_a2": round(eff_dose, 4),
            "d_over_dc_at_cap": round(d_over_dc, 4),
            "subcritical": bool(d_over_dc < 1.0),
        }

    def _valid_windows(self, energy: np.ndarray) -> list[tuple[str, tuple[float, float], tuple[float, float]]]:
        """Filter configured ROI energy windows to those well-covered by ``energy``."""
        if not self.roi_energy_windows or energy.size < 8:
            return []
        e_min, e_max = float(np.min(energy)), float(np.max(energy))
        valid: list[tuple[str, tuple[float, float], tuple[float, float]]] = []
        for name, cfg in self.roi_energy_windows.items():
            pre = (float(cfg["pre"][0]), float(cfg["pre"][1]))
            iw = (float(cfg["int"][0]), float(cfg["int"][1]))
            if pre[0] < e_min or iw[1] > e_max:
                continue
            mid = 0.5 * (pre[0] + pre[1])
            n1 = int(np.sum((energy >= pre[0]) & (energy < mid)))
            n2 = int(np.sum((energy >= mid) & (energy <= pre[1])))
            n_int = int(np.sum((energy >= iw[0]) & (energy <= iw[1])))
            if n1 >= 4 and n2 >= 4 and n_int >= 2:
                valid.append((name, pre, iw))
        return valid

    def extract_features(
        self,
        energy: np.ndarray,
        spectra: np.ndarray,
        n_pca: int = 3,
    ) -> tuple[np.ndarray, list[str], str]:
        """Extract spectral feature matrix (N, F) from acquired spectra only.

        Uses configured two-window power-law background-subtracted edge integrals when valid
        for the instrument energy axis; otherwise falls back to unsupervised log-PCA.
        """
        e = np.asarray(energy, dtype=np.float64)
        s = np.asarray(spectra, dtype=np.float64)
        if s.ndim == 1:
            s = s[None, :]
        n_samples, n_ch = s.shape

        valid = self._valid_windows(e)
        if valid:
            de = float(np.mean(np.diff(e)))
            cols: list[np.ndarray] = []
            names: list[str] = []
            for name, (lo, hi), (i_lo, i_hi) in valid:
                mid = 0.5 * (lo + hi)
                m1 = (e >= lo) & (e < mid)
                m2 = (e >= mid) & (e <= hi)
                e1, e2 = float(np.mean(e[m1])), float(np.mean(e[m2]))
                y1 = np.clip(s[:, m1].mean(axis=1), 1e-6, None)
                y2 = np.clip(s[:, m2].mean(axis=1), 1e-6, None)
                r = np.clip(np.log(y1 / y2) / np.log(e2 / e1), 0.5, 7.0)
                a = y1 * e1**r
                w = (e >= i_lo) & (e <= i_hi)
                ew = e[w]
                bg = a * ((ew[-1] + 0.5 * de) ** (1.0 - r) - (ew[0] - 0.5 * de) ** (1.0 - r)) / ((1.0 - r) * de)
                cols.append(s[:, w].sum(axis=1) - bg)
                names.append(name)
            return np.column_stack(cols), names, "profile_edge_windows"

        # Unsupervised PCA fallback on acquired spectra only (no ground-truth leakage)
        if n_samples < 3:
            tot = np.sum(np.clip(s, 0.0, None), axis=1, keepdims=True)
            return tot, ["total_intensity"], "unsupervised_pca"

        x = np.log1p(np.clip(s, 0.0, None))
        xc = x - x.mean(axis=0, keepdims=True)
        k = max(1, min(int(n_pca), n_samples - 1, n_ch))
        u, sv, _ = np.linalg.svd(xc, full_matrices=False)
        feats = u[:, :k] * sv[:k]
        names = [f"pc{i + 1}" for i in range(k)]
        return feats, names, "unsupervised_pca"


def load_profile(name_or_path: str | Path) -> ChemistryProfile:
    """Load a ChemistryProfile from an explicit JSON path or ``profiles/<name>.json``."""
    candidate = Path(name_or_path)
    if not candidate.exists():
        stem = str(name_or_path)
        if not stem.endswith(".json"):
            stem = f"{stem}.json"
        candidate = PROFILES_DIR / stem
    if not candidate.exists():
        raise FileNotFoundError(f"Chemistry profile not found: {name_or_path}")

    raw = json.loads(candidate.read_text(encoding="utf-8"))
    return ChemistryProfile(
        name=str(raw["name"]),
        description=str(raw.get("description", "")),
        limiting_phase=str(raw["limiting_phase"]),
        cryo_protect=float(raw.get("cryo_protect", DEFAULT_CRYO_PROTECT)),
        phase_dc300_e_a2={str(k): float(v) for k, v in raw["phase_dc300_e_a2"].items()},
        roi_energy_windows=raw.get("roi_energy_windows"),
    )
