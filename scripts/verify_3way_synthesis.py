"""End-to-end 3-way verification runner for PACE-SEI_final_synthesis.

Exercises:
  1. Pillar 1 (Prém): pre-flight local-fluence gate, pluggable chemistry profiles,
     and element-specific radiolysis + signed-input PCA8 reconstruction.
  2. Pillar 2 (Connor): pure-Python dm4_reader, binomial electron-pool Replay
     conservation, and DamageReplay + full-spectrum PCA-gradient multipass steering.
  3. Pillar 3 (Moha + Synthesized Guard): CumulativeDoseGuard FFT-vs-explicit kernel
     parity, reserve-invariant bisection under concentrated boundary allocations,
     and 1% + 3 e- read-noise crossed regime check (id964 bright vs. id1385 dim).
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "src" / "adaptive_dose", ROOT / "plugins" / "edmore", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import beam_damage  # noqa: E402
import chemistry_profiles  # noqa: E402
import cumulative_dose_guard as cdg  # noqa: E402
import damage_replay  # noqa: E402
import dm4_reader  # noqa: E402
import multipass  # noqa: E402
import replay  # noqa: E402
import scan_coupling  # noqa: E402
import sei_physics  # noqa: E402
import steer  # noqa: E402


def _blue_noise_indices(ny: int, nx: int, k: int, seed: int) -> np.ndarray:
    """Greedy Mitchell-style blue-noise point selection (corners anchored first)."""
    yy, xx = np.indices((ny, nx))
    xy = np.column_stack((xx.ravel(), yy.ravel())).astype(np.float64)
    chosen = list(dict.fromkeys([0, nx - 1, (ny - 1) * nx, ny * nx - 1]))
    pool = [i for i in range(ny * nx) if i not in chosen]
    rng = np.random.default_rng(seed + 101)
    dist = np.min(np.sum((xy[:, None] - xy[chosen][None, :]) ** 2, axis=2), axis=1)
    while len(chosen) < k and pool:
        cand = rng.choice(len(pool), size=min(40, len(pool)), replace=False)
        best_j = int(cand[np.argmax(dist[np.asarray(pool)[cand]])])
        idx = pool.pop(best_j)
        chosen.append(idx)
        dist = np.minimum(dist, np.sum((xy - xy[idx]) ** 2, axis=1))
    return np.asarray(chosen[:k], dtype=np.int64)


def check_pillar_1_prem() -> dict:
    rejected = sei_physics.validate_acquisition_plan(
        "sparse_full_dwell_10pct",
        current_pA=1.0,
        dwell_us=200.0,
        fov_nm=100.0,
        scan_n=32,
        sampled_fraction=0.10,
        dwell_fraction=1.0,
        probe_fwhm_a=2.0,
        kv=200.0,
        temp_k=96.3,
    )
    approved = sei_physics.validate_acquisition_plan(
        "pace_dose_capped_10pct",
        current_pA=1.0,
        dwell_us=200.0,
        fov_nm=100.0,
        scan_n=32,
        sampled_fraction=0.33,
        dwell_fraction=0.03,
        probe_fwhm_a=2.0,
        kv=200.0,
        temp_k=96.3,
    )
    assert rejected["status"] == "REJECTED"
    assert approved["status"] == "APPROVED"

    li_prof = chemistry_profiles.load_profile("li_cryo_sei")
    ag_prof = chemistry_profiles.load_profile("agnostic_unsupervised")
    assert li_prof.roi_energy_windows is not None and len(li_prof.roi_energy_windows) >= 3
    assert ag_prof.roi_energy_windows is None

    return {
        "status": "PASS",
        "gate_rejected_local_dose_e_a2": round(rejected["local_probe_dose_e_per_a2"], 4),
        "gate_approved_local_dose_e_a2": round(approved["local_probe_dose_e_per_a2"], 4),
        "gate_limit_e_a2": round(approved["safety_limit_e_per_a2"], 4),
        "profiles_loaded": [li_prof.name, ag_prof.name],
    }


def check_pillar_2_connor() -> dict:
    id945_path = sorted((ROOT / "data" / "train").glob("id945_*.dm4"))[0]
    dm = dm4_reader.load_spectrum_image(id945_path)
    ny, nx, nch = dm["cube"].shape
    assert (ny, nx, nch) == (24, 32, 2048)

    # Check binomial electron-pool Replay conservation
    rp = replay.Replay("945", cap_dc=0.5, budget=0.2, seed=7)
    init_left = int(rp.left.sum())
    spent1 = rp.acquire(np.full(rp.npix, 0.02))
    spent2 = rp.acquire(np.full(rp.npix, 0.03))
    assert np.isclose(spent1 + spent2, rp.spent, atol=1e-9)
    assert int(rp.counts.sum() + rp.left.sum()) == init_left

    # Check DamageReplay + full-spectrum PCA-gradient multipass steering
    old_mode = steer.MODE
    try:
        steer.MODE = "spectrum"
        dr = damage_replay.DamageReplay("945", cap_dc=0.5, dwell_budget=0.05, seed=7)
        res = multipass.acquire(dr)
        dmg = dr.damage()
        assert np.isclose(dr.spent, dr.budget, atol=1e-6)
        assert dmg["survive_mean"] > 0.85
    finally:
        steer.MODE = old_mode

    return {
        "status": "PASS",
        "dm4_reader_shape": [ny, nx, nch],
        "replay_pool_conserved_electrons": int(rp.counts.sum() + rp.left.sum()) == init_left,
        "multipass_spectrum_adaptive_share": round(float(res["adaptive_share"]), 4),
        "multipass_survive_mean": round(float(dmg["survive_mean"]), 4),
        "multipass_direct_only_peak_dc": round(float(dmg["deposited_peak_dc"]), 4),
    }


def _eval_damage_cube_1pct_3e(cube_id: str, path: Path, seed: int = 30) -> dict:
    dm = dm4_reader.load_spectrum_image(path)
    gain = scan_coupling.estimate_gain(dm["cube"], dm["energy"])
    pristine = beam_damage.pca_denoise(np.clip(dm["cube"], 0.0, None), rank=3)
    ny, nx, nch = pristine.shape
    npix = ny * nx
    dc_org = sei_physics.critical_dose_by_phase(kv=200.0, temp_k=96.3)["organic"]
    guard = cdg.CumulativeDoseGuard(ny, nx, full_dwell_dose=40.0, dc_limiting=dc_org, cap_dc=0.5)

    budget_units = 0.01 * npix  # 1% nominal exposure
    params = beam_damage.DamageParams(gain=gain, read_noise_e=3.0, full_dwell_dose=40.0)

    results = {}
    for arm in ("low_dwell_raster", "dose_capped_poisson"):
        sim = beam_damage.DamageSimulator(pristine, dm["energy"], params, rng=np.random.default_rng(seed))
        if arm == "low_dwell_raster":
            idx = np.arange(npix, dtype=np.int64)
            dwell = np.full(npix, budget_units / npix, dtype=np.float64)
        else:
            # Find minimum blue-noise point count feasible under CumulativeDoseGuard
            m = max(6, int(np.ceil(budget_units / guard.direct_cap_frac)))
            while m < npix:
                cand_idx = _blue_noise_indices(ny, nx, m, seed=seed)
                cand_frac = np.zeros(npix, dtype=np.float64)
                cand_frac[cand_idx] = budget_units / m
                if guard.is_feasible(cand_frac):
                    idx = cand_idx
                    dwell = np.full(m, budget_units / m, dtype=np.float64)
                    break
                m = min(npix, max(m + 1, int(np.ceil(m * 1.1))))
            else:
                idx = np.arange(npix, dtype=np.int64)
                dwell = np.full(npix, budget_units / npix, dtype=np.float64)

        frac_map = np.zeros(npix, dtype=np.float64)
        frac_map[idx] = dwell
        assert guard.is_feasible(frac_map), f"{arm} violated CumulativeDoseGuard"

        ys, xs = np.divmod(idx, nx)
        obs = sim.measure(xs, ys, dwell)
        rec_raw, rec_pca = beam_damage.reconstruct_spectral_cube(
            xs, ys, obs, ny=ny, nx=nx, smoothing=1e-6, pca_rank=8
        )
        m_raw = beam_damage.spectral_cube_metrics(pristine, rec_raw)
        m_pca = beam_damage.spectral_cube_metrics(pristine, rec_pca)
        peak_upper = float(guard.upper_bound_map(frac_map).max())
        actual_peak = float(sim.deposited_dose_map().max())
        assert actual_peak <= peak_upper + 1e-8
        results[arm] = {
            "samples": int(len(idx)),
            "coverage_pct": round(100.0 * len(idx) / npix, 2),
            "raw_cube_err_pct": round(m_raw["cube_rel_l2_pct"], 2),
            "pca8_cube_err_pct": round(m_pca["cube_rel_l2_pct"], 2),
            "guard_upper_e_a2": round(peak_upper, 4),
            "actual_deposited_max_e_a2": round(actual_peak, 4),
            "limit_e_a2": round(guard.limit_e_a2, 4),
        }
    return results


def check_pillar_3_moha_and_guard() -> dict:
    dc_org = sei_physics.critical_dose_by_phase(kv=200.0, temp_k=96.3)["organic"]
    guard = cdg.CumulativeDoseGuard(24, 32, full_dwell_dose=40.0, dc_limiting=dc_org, cap_dc=0.5)

    # 1. FFT vs explicit O(N^2) kernel parity
    rng = np.random.default_rng(42)
    test_frac = rng.uniform(0.0, 0.25, size=(24, 32))
    fft_map = guard.upper_bound_map(test_frac)
    exp_map = guard.explicit_upper_bound_map(test_frac)
    max_kernel_diff = float(np.max(np.abs(fft_map - exp_map)))
    assert max_kernel_diff < 1e-12

    # 2. Concentrated boundary allocation stress check
    cur = np.full(guard.npix, 0.02, dtype=np.float64)
    remaining = 0.08 * guard.npix
    concentrated = np.zeros(guard.npix, dtype=np.float64)
    concentrated[100:130] = 0.35
    res = guard.guard_allocation(cur, concentrated, remaining)
    assert res.adjusted is True
    assert res.predicted_peak_upper_e_a2 <= guard.limit_e_a2 + 1e-9

    # 3. Crossed SNR regime check (bright id964 vs dim id1385 at 1% + 3 e- read noise)
    p964 = sorted((ROOT / "data" / "train").glob("id964_*.dm4"))[0]
    p1385 = sorted((ROOT / "data" / "held_out").glob("id1385_*.dm4"))[0]
    c964 = _eval_damage_cube_1pct_3e("964", p964, seed=30)
    c1385 = _eval_damage_cube_1pct_3e("1385", p1385, seed=30)

    # Confirm regime crossover: raster wins on bright 964, sparse Poisson wins on dim 1385
    assert c964["low_dwell_raster"]["pca8_cube_err_pct"] < c964["dose_capped_poisson"]["pca8_cube_err_pct"]
    assert c1385["dose_capped_poisson"]["pca8_cube_err_pct"] < c1385["low_dwell_raster"]["pca8_cube_err_pct"]

    return {
        "status": "PASS",
        "fft_vs_explicit_max_diff_e_a2": max_kernel_diff,
        "guard_stress_adjusted": res.adjusted,
        "guard_stress_blend_alpha": round(res.blend_alpha, 4),
        "guard_stress_peak_upper_e_a2": round(res.predicted_peak_upper_e_a2, 4),
        "guard_limit_e_a2": round(guard.limit_e_a2, 4),
        "crossed_1pct_3e_regime": {
            "id964_bright": c964,
            "id1385_dim": c1385,
        },
    }


def main() -> int:
    t0 = time.time()
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "pillar_1_prem": check_pillar_1_prem(),
        "pillar_2_connor": check_pillar_2_connor(),
        "pillar_3_moha_and_guard": check_pillar_3_moha_and_guard(),
    }
    report["elapsed_s"] = round(time.time() - t0, 2)
    out_path = ROOT / "results" / "synthesis_verification" / "verification_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
