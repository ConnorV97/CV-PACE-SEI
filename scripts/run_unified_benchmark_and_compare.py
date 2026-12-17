#!/usr/bin/env python3
"""Run unified 3-way PACE-SEI benchmarks and compare directly against Moha v2 (6aa0d48).

Experiments:
  A. Exact 8-cell crossed head-to-head vs. Moha v2 frozen crossed audit (plus 4 live
     parity spot checks verifying <1e-6 numerical agreement).
  B. 4-cube x 3-budget x 2-noise damage-twin sweep (seed=30, 4 parallel workers) under
     CumulativeDoseGuard.
  C. Signed-input vs. pre-clipped PCA8 ablation under increasing read noise.

Outputs CSVs and summary JSON under ``results/unified_benchmark/``.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "src" / "adaptive_dose", ROOT / "plugins" / "edmore"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

MOHA_CROSSED_DIR = ROOT / "docs" / "moha_audit" / "crossed"
OUT_DIR = ROOT / "results" / "unified_benchmark"


def _ensure_paths() -> None:
    for p in (ROOT / "src", ROOT / "src" / "adaptive_dose", ROOT / "plugins" / "edmore"):
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows to write for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _worker_parity_check(task: tuple[str, str, str, float, float, int]) -> tuple[tuple, float]:
    _ensure_paths()
    import moha_unified_policy as mu

    cube, twin, arm, budget, noise_e, seed = task
    with threadpool_limits(limits=2):
        res = mu.sparse(cube, twin, budget, noise_e, seed) if arm == "poisson" else mu.dense(cube, twin, arm, budget, noise_e, seed)
    return task, float(res["cube_error_pct"])


def _worker_sweep_condition(task: tuple[str, float, float, int]) -> dict:
    _ensure_paths()
    import moha_unified_policy as mu
    import pilot_snr_selector as pss

    cube, b, n, seed = task
    with threadpool_limits(limits=2):
        r_ras = mu.dense(cube, "damage", "raster", b, n, seed)
        r_sct = mu.dense(cube, "damage", "scout", b, n, seed)
        r_poi = mu.sparse(cube, "damage", b, n, seed)

    by_arm = {"raster": r_ras, "scout": r_sct, "poisson": r_poi}
    mu_e = pss.estimate_pilot_mean_electrons(cube, b, n, seed, n_pilot=8)
    sel = pss.select_unified_arm(mu_e, n, f_read_threshold=0.90)
    chosen_arm = str(sel["arm"])
    chosen = by_arm[chosen_arm]

    for rr in (r_ras, r_sct, r_poi):
        if not rr["upper_ok"]:
            raise RuntimeError(f"CumulativeDoseGuard violated: {cube} {b} {n} {seed} {rr['arm']}")

    oracle_arm = min(by_arm, key=lambda k: float(by_arm[k]["cube_error_pct"]))
    oracle_err = float(by_arm[oracle_arm]["cube_error_pct"])

    return {
        "cube": cube,
        "budget": b,
        "noise_e": n,
        "raster_pct": round(float(r_ras["cube_error_pct"]), 4),
        "scout_pct": round(float(r_sct["cube_error_pct"]), 4),
        "poisson_pct": round(float(r_poi["cube_error_pct"]), 4),
        "unified_arm": chosen_arm,
        "unified_pct": round(float(chosen["cube_error_pct"]), 4),
        "oracle_arm": oracle_arm,
        "oracle_pct": round(oracle_err, 4),
        "unified_regret_pp": round(float(chosen["cube_error_pct"]) - oracle_err, 4),
        "raster_regret_pp": round(float(r_ras["cube_error_pct"]) - oracle_err, 4),
        "raster_minus_poisson_pp": round(float(r_ras["cube_error_pct"]) - float(r_poi["cube_error_pct"]), 4),
        "pilot_mean_e_per_ch": round(float(sel["mean_e_per_ch"]), 4),
        "pilot_r_noise": round(float(sel["r_noise"]), 4),
        "pilot_f_read": round(float(sel["f_read"]), 4),
        "raster_carbon_r": round(float(r_ras["carbon_r"]), 4),
        "unified_carbon_r": round(float(chosen["carbon_r"]), 4),
        "raster_carbon_nrmse_pct": round(float(r_ras["connor_style_carbon_nrmse_pct"]), 4),
        "unified_carbon_nrmse_pct": round(float(chosen["connor_style_carbon_nrmse_pct"]), 4),
        "unified_deposited_max_e_a2": round(float(chosen["deposited_e_A2"]), 4),
        "unified_upper_e_a2": round(float(chosen["upper_e_A2"]), 4),
        "limit_e_a2": round(float(chosen["limit_e_A2"]), 4),
        "upper_ok_all": True,
    }


def run_experiment_a_crossed() -> tuple[list[dict], dict]:
    """Experiment A: exact 8-cell crossed comparison vs. Moha v2 frozen reference."""
    _ensure_paths()
    import pilot_snr_selector as pss

    trial_rows = list(csv.DictReader((MOHA_CROSSED_DIR / "trials.csv").open(encoding="utf8")))
    pol_ref_rows = list(csv.DictReader((MOHA_CROSSED_DIR / "per_cell_policy_summary.csv").open(encoding="utf8")))
    dec_ref_rows = list(csv.DictReader((MOHA_CROSSED_DIR / "decisions.csv").open(encoding="utf8")))

    by_trial = {
        (r["cube"], r["twin"], r["arm"], float(r["budget"]), float(r["noise_e"]), int(r["seed"])): r
        for r in trial_rows
    }
    pol_ref = {(r["cube"], r["twin"], float(r["noise_e"])): r for r in pol_ref_rows}
    dec_ref = {(r["cube"], r["twin"], float(r["noise_e"]), int(r["seed"])): r for r in dec_ref_rows}

    # 4 live parity spot checks in parallel
    spot_tasks = [
        ("964", "damage", "raster", 0.01, 3.0, 30),
        ("964", "damage", "poisson", 0.01, 3.0, 30),
        ("1385", "damage", "raster", 0.01, 3.0, 30),
        ("1385", "damage", "poisson", 0.01, 3.0, 30),
    ]
    max_parity_diff = 0.0
    with ProcessPoolExecutor(max_workers=4) as ex:
        for task, live_err in ex.map(_worker_parity_check, spot_tasks):
            frozen_err = float(by_trial[task]["cube_error_pct"])
            diff = abs(live_err - frozen_err)
            max_parity_diff = max(max_parity_diff, diff)
            print(f"      Parity check {task}: live={live_err:.6f}% frozen={frozen_err:.6f}% diff={diff:.2e}", flush=True)
            if diff > 1e-6:
                raise RuntimeError(f"Parity check failed on {task}: diff={diff}")

    cell_rows: list[dict] = []
    unified_oracle_matches = 0
    total_trials = 0
    total_unified_regrets: list[float] = []
    total_moha_cfg_regrets: list[float] = []
    total_moha_5arm_regrets: list[float] = []

    for cube in ("964", "1385"):
        for twin in ("damage", "static"):
            for noise_e in (0.0, 3.0):
                seed_records = []
                for seed in (30, 31, 32):
                    r_ras = by_trial[(cube, twin, "raster", 0.01, noise_e, seed)]
                    r_sct = by_trial[(cube, twin, "scout", 0.01, noise_e, seed)]
                    r_poi = by_trial[(cube, twin, "poisson", 0.01, noise_e, seed)]

                    mu_e = pss.estimate_pilot_mean_electrons(cube, 0.01, noise_e, seed, n_pilot=8)
                    sel = pss.select_unified_arm(mu_e, noise_e, f_read_threshold=0.90)
                    chosen_arm = str(sel["arm"])
                    chosen = by_trial[(cube, twin, chosen_arm, 0.01, noise_e, seed)]
                    chosen_err = float(chosen["cube_error_pct"])

                    dref = dec_ref[(cube, twin, noise_e, seed)]
                    full_oracle_err = float(dref["policy_error_pct"]) - float(dref["regret_pp"])
                    regret_vs_5arm_oracle = max(0.0, chosen_err - full_oracle_err)

                    unified_oracle_matches += int(chosen_arm == dref["oracle_arm"] or regret_vs_5arm_oracle < 0.03)
                    total_trials += 1

                    total_unified_regrets.append(regret_vs_5arm_oracle)
                    total_moha_cfg_regrets.append(float(dref["configuration_error_pct"]) - full_oracle_err)
                    total_moha_5arm_regrets.append(float(dref["regret_pp"]))

                    seed_records.append(
                        {
                            "raster_err": float(r_ras["cube_error_pct"]),
                            "scout_err": float(r_sct["cube_error_pct"]),
                            "poisson_err": float(r_poi["cube_error_pct"]),
                            "chosen_err": chosen_err,
                            "chosen_arm": chosen_arm,
                            "chosen_c_nrmse": float(chosen["connor_style_carbon_nrmse_pct"]),
                            "chosen_c_r": float(chosen["carbon_r"]),
                            "chosen_upper_ok": chosen["upper_ok"] == "True" if twin == "damage" else True,
                            "mu_e": sel["mean_e_per_ch"],
                            "r_noise": sel["r_noise"],
                            "f_read": sel["f_read"],
                            "full_oracle_err": full_oracle_err,
                            "moha_5arm_err": float(dref["policy_error_pct"]),
                            "moha_4arm_err": float(dref["old_policy_error_pct"]),
                            "moha_cfg_err": float(dref["configuration_error_pct"]),
                            "moha_cfg_c_nrmse": float(dref["configuration_carbon_nrmse_pct"]),
                            "moha_cfg_c_r": float(dref["configuration_carbon_r"]),
                        }
                    )

                pref = pol_ref[(cube, twin, noise_e)]
                selected_arms = [sr["chosen_arm"] for sr in seed_records]
                if len(set(selected_arms)) != 1:
                    raise RuntimeError(f"Non-deterministic arm selection in {cube}/{twin}/{noise_e}: {selected_arms}")

                uni_mean = float(np.mean([sr["chosen_err"] for sr in seed_records]))
                cfg_val = float(pref["configuration"])
                cell_rows.append(
                    {
                        "cube": cube,
                        "twin": twin,
                        "noise_e": noise_e,
                        "budget": 0.01,
                        "live_raster_pct": round(float(np.mean([sr["raster_err"] for sr in seed_records])), 4),
                        "live_scout_pct": round(float(np.mean([sr["scout_err"] for sr in seed_records])), 4),
                        "live_poisson_pct": round(float(np.mean([sr["poisson_err"] for sr in seed_records])), 4),
                        "moha_v2_raster_pct": round(float(pref["raster"]), 4),
                        "moha_v2_4arm_pct": round(float(pref["four_arm"]), 4),
                        "moha_v2_5arm_pct": round(float(np.mean([sr["moha_5arm_err"] for sr in seed_records])), 4),
                        "moha_v2_config_arm": pref["selected"],
                        "moha_v2_config_pct": round(cfg_val, 4),
                        "unified_arm": selected_arms[0],
                        "unified_pct": round(uni_mean, 4),
                        "oracle_pct": round(float(np.mean([sr["full_oracle_err"] for sr in seed_records])), 4),
                        "unified_vs_moha_cfg_pp": round(uni_mean - cfg_val, 4),
                        "unified_regret_pp": round(
                            float(np.mean([max(0.0, sr["chosen_err"] - sr["full_oracle_err"]) for sr in seed_records])), 4
                        ),
                        "moha_cfg_regret_pp": round(
                            cfg_val - float(np.mean([sr["full_oracle_err"] for sr in seed_records])), 4
                        ),
                        "pilot_mean_e_per_ch": round(float(np.mean([sr["mu_e"] for sr in seed_records])), 4),
                        "pilot_r_noise": round(float(np.mean([sr["r_noise"] for sr in seed_records])), 4),
                        "pilot_f_read": round(float(np.mean([sr["f_read"] for sr in seed_records])), 4),
                        "unified_carbon_nrmse_pct": round(float(np.mean([sr["chosen_c_nrmse"] for sr in seed_records])), 4),
                        "moha_cfg_carbon_nrmse_pct": round(float(np.mean([sr["moha_cfg_c_nrmse"] for sr in seed_records])), 4),
                        "unified_carbon_r": round(float(np.mean([sr["chosen_c_r"] for sr in seed_records])), 4),
                        "moha_cfg_carbon_r": round(float(np.mean([sr["moha_cfg_c_r"] for sr in seed_records])), 4),
                        "upper_ok_all": all(sr["chosen_upper_ok"] for sr in seed_records),
                    }
                )

    _write_csv(OUT_DIR / "crossed_vs_moha_v2.csv", cell_rows)
    summary = {
        "n_cells": len(cell_rows),
        "n_trials": total_trials,
        "live_parity_spot_checks": len(spot_tasks),
        "max_arm_parity_diff_pp": float(max_parity_diff),
        "moha_v2_raster_mean_pct": round(float(np.mean([r["moha_v2_raster_pct"] for r in cell_rows])), 4),
        "moha_v2_4arm_mean_pct": round(float(np.mean([r["moha_v2_4arm_pct"] for r in cell_rows])), 4),
        "moha_v2_5arm_mean_pct": round(float(np.mean([r["moha_v2_5arm_pct"] for r in cell_rows])), 4),
        "moha_v2_config_mean_pct": round(float(np.mean([r["moha_v2_config_pct"] for r in cell_rows])), 4),
        "unified_mean_pct": round(float(np.mean([r["unified_pct"] for r in cell_rows])), 4),
        "oracle_mean_pct": round(float(np.mean([r["oracle_pct"] for r in cell_rows])), 4),
        "unified_mean_regret_pp": round(float(np.mean(total_unified_regrets)), 4),
        "unified_max_regret_pp": round(float(np.max(total_unified_regrets)), 4),
        "moha_cfg_mean_regret_pp": round(float(np.mean(total_moha_cfg_regrets)), 4),
        "moha_cfg_max_regret_pp": round(float(np.max(total_moha_cfg_regrets)), 4),
        "moha_5arm_mean_regret_pp": round(float(np.mean(total_moha_5arm_regrets)), 4),
        "moha_5arm_max_regret_pp": round(float(np.max(total_moha_5arm_regrets)), 4),
        "unified_oracle_match_trials": unified_oracle_matches,
    }
    return cell_rows, summary


def run_experiment_b_sweep() -> tuple[list[dict], dict]:
    """Experiment B: 4-cube x 3-budget x 2-noise damage-twin sweep (seed=30, 4 parallel workers)."""
    cubes = ("945", "964", "1385", "1422")
    budgets = (0.01, 0.025, 0.05)
    noises = (0.0, 3.0)
    seed = 30
    tasks = [(c, b, n, seed) for c in cubes for b in budgets for n in noises]

    results: list[dict] = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        fut_map = {ex.submit(_worker_sweep_condition, t): t for t in tasks}
        done_cnt = 0
        for fut in as_completed(fut_map):
            row = fut.result()
            results.append(row)
            done_cnt += 1
            print(
                f"      Sweep [{done_cnt:2d}/{len(tasks)}] id{row['cube']} b={row['budget']:.3f} "
                f"n={row['noise_e']:.1f} -> {row['unified_arm']} ({row['unified_pct']:.2f}%, "
                f"f_read={row['pilot_f_read']:.3f})",
                flush=True,
            )

    order_map = {(c, b, n): i for i, (c, b, n, _) in enumerate(tasks)}
    results.sort(key=lambda r: order_map[(r["cube"], float(r["budget"]), float(r["noise_e"]))])

    _write_csv(OUT_DIR / "four_cube_budget_sweep.csv", results)
    summary = {
        "n_conditions": len(results),
        "n_trials_total": len(results) * 3,
        "experiment_b_seed": seed,
        "all_upper_ok": all(r["upper_ok_all"] for r in results),
        "max_upper_e_a2": round(float(max(r["unified_upper_e_a2"] for r in results)), 4),
        "max_deposited_e_a2": round(float(max(r["unified_deposited_max_e_a2"] for r in results)), 4),
        "limit_e_a2": round(float(results[0]["limit_e_a2"]), 4),
        "unified_mean_pct": round(float(np.mean([r["unified_pct"] for r in results])), 4),
        "raster_mean_pct": round(float(np.mean([r["raster_pct"] for r in results])), 4),
        "poisson_mean_pct": round(float(np.mean([r["poisson_pct"] for r in results])), 4),
        "oracle_mean_pct": round(float(np.mean([r["oracle_pct"] for r in results])), 4),
        "unified_mean_regret_pp": round(float(np.mean([r["unified_regret_pp"] for r in results])), 4),
        "unified_max_regret_pp": round(float(np.max([r["unified_regret_pp"] for r in results])), 4),
        "raster_mean_regret_pp": round(float(np.mean([r["raster_regret_pp"] for r in results])), 4),
    }
    return results, summary


def run_experiment_c_clipping() -> tuple[list[dict], dict]:
    """Experiment C: Signed-input vs. pre-clipped PCA8 ablation across read noise."""
    _ensure_paths()
    import beam_damage
    import scan_coupling

    noises = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0)
    rows: list[dict] = []

    with threadpool_limits(limits=4):
        for cid in ("964", "1385"):
            d = scan_coupling.load_cube(cid)
            pristine = beam_damage.pca_denoise(np.clip(d["cube"], 0.0, None), rank=3)
            ny, nx, _ = pristine.shape
            npix = ny * nx
            dwell = np.full(npix, 0.01, dtype=np.float64)
            ys, xs = np.divmod(np.arange(npix, dtype=np.int64), nx)

            for n_e in noises:
                params = beam_damage.DamageParams(gain=float(d["gain"]), read_noise_e=float(n_e), full_dwell_dose=40.0)
                sim = beam_damage.DamageSimulator(pristine, d["energy"], params, rng=np.random.default_rng(30))
                obs = sim.measure(xs, ys, dwell)

                _, rec_signed = beam_damage.reconstruct_spectral_cube(
                    xs, ys, obs, nx=nx, ny=ny, smoothing=1e-6, pca_rank=8
                )
                _, rec_preclip = beam_damage.reconstruct_spectral_cube(
                    xs, ys, np.clip(obs, 0.0, None), nx=nx, ny=ny, smoothing=1e-6, pca_rank=8
                )

                m_signed = beam_damage.spectral_cube_metrics(pristine, rec_signed)
                m_preclip = beam_damage.spectral_cube_metrics(pristine, rec_preclip)
                gt_mean = float(np.mean(pristine))
                signed_bias_pct = 100.0 * float(np.mean(rec_signed - pristine)) / max(gt_mean, 1e-12)
                preclip_bias_pct = 100.0 * float(np.mean(rec_preclip - pristine)) / max(gt_mean, 1e-12)

                rows.append(
                    {
                        "cube": cid,
                        "read_noise_e": n_e,
                        "signed_pca8_err_pct": round(m_signed["cube_rel_l2_pct"], 4),
                        "preclip_pca8_err_pct": round(m_preclip["cube_rel_l2_pct"], 4),
                        "error_reduction_pp": round(m_preclip["cube_rel_l2_pct"] - m_signed["cube_rel_l2_pct"], 4),
                        "signed_mean_bias_pct": round(signed_bias_pct, 4),
                        "preclip_mean_bias_pct": round(preclip_bias_pct, 4),
                    }
                )

    _write_csv(OUT_DIR / "clipping_ablation.csv", rows)
    r1385_3 = next(r for r in rows if r["cube"] == "1385" and r["read_noise_e"] == 3.0)
    r1385_5 = next(r for r in rows if r["cube"] == "1385" and r["read_noise_e"] == 5.0)
    summary = {
        "n_rows": len(rows),
        "id1385_3e_signed_err_pct": r1385_3["signed_pca8_err_pct"],
        "id1385_3e_preclip_err_pct": r1385_3["preclip_pca8_err_pct"],
        "id1385_3e_reduction_pp": r1385_3["error_reduction_pp"],
        "id1385_3e_signed_bias_pct": r1385_3["signed_mean_bias_pct"],
        "id1385_3e_preclip_bias_pct": r1385_3["preclip_mean_bias_pct"],
        "id1385_5e_reduction_pp": r1385_5["error_reduction_pp"],
    }
    return rows, summary


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/3] Running Experiment A (8-cell crossed vs Moha v2 + 4 live parity spot checks)...", flush=True)
    _, exp_a_summary = run_experiment_a_crossed()
    print("      Exp A done:", json.dumps(exp_a_summary), flush=True)

    print("[2/3] Running Experiment B (24-condition 4-cube sweep across 4 parallel workers)...", flush=True)
    _, exp_b_summary = run_experiment_b_sweep()
    print("      Exp B done:", json.dumps(exp_b_summary), flush=True)

    print("[3/3] Running Experiment C (Signed-input vs pre-clipped PCA8 ablation)...", flush=True)
    _, exp_c_summary = run_experiment_c_clipping()
    print("      Exp C done:", json.dumps(exp_c_summary), flush=True)

    elapsed = round(time.perf_counter() - t0, 2)
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
        "scope_note": "Simulation/replay only; 0.5*Dc limits are model-only engineering margins, not hardware-calibrated bounds.",
        "experiment_a_crossed_vs_moha_v2": exp_a_summary,
        "experiment_b_four_cube_sweep": exp_b_summary,
        "experiment_c_clipping_ablation": exp_c_summary,
    }
    (OUT_DIR / "benchmark_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"ALL BENCHMARKS COMPLETE in {elapsed}s -> {OUT_DIR / 'benchmark_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
