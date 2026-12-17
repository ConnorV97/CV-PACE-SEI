#!/usr/bin/env python3
"""Generate 4 publication-grade comparison figures for PACE-SEI_final_synthesis vs. Moha v2."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results" / "unified_benchmark"
FIG_DIR = RES_DIR / "figures"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def plot_fig1_crossed(crossed: list[dict], summary: dict) -> Path:
    fig, (ax_main, ax_sum) = plt.subplots(
        1, 2, figsize=(15.8, 6.7), gridspec_kw={"width_ratios": [2.25, 1.0]}
    )

    labels = [
        f"id{r['cube']}\n{'Dmg' if r['twin']=='damage' else 'Stat'} {int(float(r['noise_e']))}e⁻"
        for r in crossed
    ]
    x = np.arange(len(crossed), dtype=float)
    w = 0.19

    y_ras = [float(r["moha_v2_raster_pct"]) for r in crossed]
    y_4arm = [float(r["moha_v2_4arm_pct"]) for r in crossed]
    y_cfg = [float(r["moha_v2_config_pct"]) for r in crossed]
    y_uni = [float(r["unified_pct"]) for r in crossed]
    y_ora = [float(r["oracle_pct"]) for r in crossed]

    c_ras = "#94a3b8"
    c_4arm = "#f59e0b"
    c_cfg = "#dc2626"
    c_uni = "#0f766e"

    ax_main.bar(x - 1.5 * w, y_ras, w, label="Fixed Raster", color=c_ras, edgecolor="#334155", linewidth=0.5)
    ax_main.bar(x - 0.5 * w, y_4arm, w, label="Moha v2 4-Arm Policy", color=c_4arm, edgecolor="#78350f", linewidth=0.5)
    ax_main.bar(x + 0.5 * w, y_cfg, w, label="Moha v2 Config Policy", color=c_cfg, edgecolor="#7f1d1d", linewidth=0.5)
    b4 = ax_main.bar(x + 1.5 * w, y_uni, w, label="Unified 3-Way PACE-SEI (Ours)", color=c_uni, edgecolor="#134e4a", linewidth=0.7)
    ax_main.plot(x + 1.5 * w, y_ora, "o", color="#facc15", markeredgecolor="#111827", markersize=6.2, zorder=5, label="5-Arm Oracle")

    # Callouts placed high above bars and below legend zone
    for idx, y_box in [(1, 56.0), (7, 65.5)]:
        cfg_v = y_cfg[idx]
        uni_v = y_uni[idx]
        diff = uni_v - cfg_v
        ax_main.annotate(
            f"Fixed: {cfg_v:.1f}% → {uni_v:.1f}%\n({diff:+.1f} pp)",
            xy=(x[idx] + 0.5 * w, cfg_v),
            xytext=(x[idx] + 0.25 if idx == 1 else x[idx] - 0.25, y_box),
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color="#0f766e",
            bbox=dict(boxstyle="round,pad=0.26", fc="#f0fdfa", ec="#0f766e", lw=0.9),
            arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.0),
        )

    for rect, val in zip(b4, y_uni):
        ax_main.text(
            rect.get_x() + rect.get_width() / 2.0 + (0.04 if val < 10 else 0.0),
            val + 2.2,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color="#134e4a",
            rotation=90 if val > 25 else 0,
        )

    ax_main.axvline(3.5, color="#cbd5e1", linestyle="--", linewidth=1.2)
    ax_main.text(1.5, 76.5, "Bright Specimen: id964 (~1,026 e⁻/ch full)", ha="center", fontsize=9.5, color="#334155", fontweight="bold")
    ax_main.text(5.5, 76.5, "Dim Specimen: id1385 (~30 e⁻/ch full)", ha="center", fontsize=9.5, color="#334155", fontweight="bold")

    ax_main.set_xticks(x)
    ax_main.set_xticklabels(labels, fontsize=9)
    ax_main.set_ylabel("Cube Relative L2 Error (%)  [lower is better]")
    ax_main.set_ylim(0, 82)
    ax_main.grid(axis="y", linestyle=":", alpha=0.5)
    ax_main.set_title("A. 8-Cell Crossed Evaluation (Budget = 1%, Seeds 30–32)", pad=46)
    ax_main.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        frameon=True,
        framealpha=0.95,
        ncol=3,
        fontsize=8.3,
    )

    exp_a = summary["experiment_a_crossed_vs_moha_v2"]
    names = [
        "Unified 3-Way\nPACE-SEI (Ours)",
        "Moha v2\n5-Arm Policy",
        "Moha v2\n4-Arm Policy",
        "Moha v2\nConfig Policy",
        "Fixed\nRaster",
    ]
    means = [
        exp_a["unified_mean_pct"],
        exp_a["moha_v2_5arm_mean_pct"],
        exp_a["moha_v2_4arm_mean_pct"],
        exp_a["moha_v2_config_mean_pct"],
        exp_a["moha_v2_raster_mean_pct"],
    ]
    max_regs = [
        exp_a["unified_max_regret_pp"],
        exp_a["moha_5arm_max_regret_pp"],
        max(float(r["moha_v2_4arm_pct"]) - float(r["oracle_pct"]) for r in crossed),
        exp_a["moha_cfg_max_regret_pp"],
        max(float(r["moha_v2_raster_pct"]) - float(r["oracle_pct"]) for r in crossed),
    ]
    y_pos = np.arange(len(names), dtype=float)
    bar_colors = [c_uni, "#3b82f6", c_4arm, c_cfg, c_ras]

    ax_sum.barh(y_pos - 0.17, means, height=0.32, color=bar_colors, edgecolor="#1e293b", linewidth=0.5, label="Mean Error (%)")
    ax_sum.barh(y_pos + 0.17, max_regs, height=0.32, color="none", edgecolor="#111827", hatch="///", linewidth=0.9, label="Max Regret (pp)")

    for yp, mv, rv in zip(y_pos, means, max_regs):
        ax_sum.text(mv + 0.9, yp - 0.17, f"{mv:.2f}%", va="center", fontsize=8.5, fontweight="bold", color="#0f172a")
        ax_sum.text(rv + 0.9, yp + 0.17, f"{rv:.2f} pp", va="center", fontsize=8.5, color="#334155")

    ax_sum.set_yticks(y_pos)
    ax_sum.set_yticklabels(names, fontsize=9)
    ax_sum.invert_yaxis()
    ax_sum.set_xlabel("Percentage / Regret (pp)  [lower is better]")
    ax_sum.set_xlim(0, 56)
    ax_sum.grid(axis="x", linestyle=":", alpha=0.5)
    ax_sum.set_title(
        f"B. Aggregate Across 8 Crossed Cells\nUnified Mean Regret: {exp_a['unified_mean_regret_pp']:.3f} pp"
    )
    ax_sum.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.5)

    fig.suptitle(
        "Head-to-Head Crossed Validation: Unified 3-Way PACE-SEI vs. Moha v2 (6aa0d48)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "fig1_unified_vs_moha_v2_crossed.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_fig2_sweep(sweep: list[dict]) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), sharex=True)
    cubes_meta = [
        ("945", "id945 · Bright (2,359 e⁻/ch)"),
        ("964", "id964 · Bright (1,026 e⁻/ch)"),
        ("1422", "id1422 · Intermediate-Dim (78 e⁻/ch)"),
        ("1385", "id1385 · Dimmest (30 e⁻/ch)"),
    ]
    budgets = np.array([1.0, 2.5, 5.0])

    for ax, (cid, title) in zip(axes.flat, cubes_meta):
        sub3 = sorted([r for r in sweep if r["cube"] == cid and float(r["noise_e"]) == 3.0], key=lambda r: float(r["budget"]))
        sub0 = sorted([r for r in sweep if r["cube"] == cid and float(r["noise_e"]) == 0.0], key=lambda r: float(r["budget"]))

        ras3 = [float(r["raster_pct"]) for r in sub3]
        sct3 = [float(r["scout_pct"]) for r in sub3]
        poi3 = [float(r["poisson_pct"]) for r in sub3]
        uni3 = [float(r["unified_pct"]) for r in sub3]
        arms3 = [r["unified_arm"] for r in sub3]
        uni0 = [float(r["unified_pct"]) for r in sub0]

        ax.plot(budgets, ras3, "--s", color="#64748b", lw=1.6, ms=5.5, label="Raster (3 e⁻)")
        ax.plot(budgets, sct3, ":^", color="#f59e0b", lw=1.6, ms=6.0, label="Scout Adaptive (3 e⁻)")
        ax.plot(budgets, poi3, "-.D", color="#dc2626", lw=1.6, ms=5.5, label="Poisson Sparse (3 e⁻)")
        ax.plot(budgets, uni3, "-o", color="#0f766e", lw=2.8, ms=7.5, label="Unified 3-Way PACE-SEI (3 e⁻)", zorder=5)
        ax.plot(budgets, uni0, "--o", color="#0284c7", lw=1.6, ms=5.0, label="Unified 3-Way (0 e⁻ shot-limited)")

        ymax = max(max(ras3), max(sct3), max(poi3)) * 1.15
        ylim_top = max(ymax, 12.0)

        for bx, uy, arm in zip(budgets, uni3, arms3):
            if cid == "945" and bx == 5.0:
                ty = 0.45
            elif cid in ("945", "964"):
                ty = uy + 0.14 * ylim_top
            else:
                ty = uy - 0.11 * ylim_top if uy > 0.18 * ylim_top else uy + 0.11 * ylim_top
            ax.annotate(
                arm,
                xy=(bx, uy),
                xytext=(bx, ty),
                ha="center",
                va="center",
                fontsize=8.2,
                fontweight="bold",
                color="#134e4a",
                bbox=dict(boxstyle="round,pad=0.18", fc="#f0fdfa", ec="#0f766e", lw=0.7),
            )

        ax.set_title(title)
        ax.set_ylabel("Cube Relative L2 Error (%)")
        ax.set_xticks(budgets)
        ax.set_xticklabels(["1.0%", "2.5%", "5.0%"])
        ax.grid(True, linestyle=":", alpha=0.55)
        ax.set_ylim(0, ylim_top)

    axes[1, 0].set_xlabel("Total Exposure Budget (% of Full Recorded Dwell)")
    axes[1, 1].set_xlabel("Total Exposure Budget (% of Full Recorded Dwell)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=True, bbox_to_anchor=(0.5, 0.945), fontsize=9.2)
    fig.suptitle(
        "Unified 3-Way PACE-SEI Across 4 Cryo-SEI Specimens & Exposure Budgets (Damage Twin, Seed 30)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.905])
    out = FIG_DIR / "fig2_unified_4cube_budget_sweep.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_fig3_physics_and_clipping(sweep: list[dict], clip_rows: list[dict]) -> Path:
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(15.2, 6.2))

    sub3 = [r for r in sweep if float(r["noise_e"]) == 3.0]
    f_vals = [float(r["pilot_f_read"]) for r in sub3]
    adv_vals = [float(r["raster_minus_poisson_pp"]) for r in sub3]
    arms = [r["unified_arm"] for r in sub3]
    cubes = [r["cube"] for r in sub3]
    budgets = [float(r["budget"]) for r in sub3]

    ax_a.axhspan(0, 32, color="#ecfdf5", alpha=0.65)
    ax_a.axhspan(-48, 0, color="#eff6ff", alpha=0.65)
    ax_a.axhline(0.0, color="#334155", lw=1.0)
    ax_a.axvline(0.90, color="#b91c1c", linestyle="--", lw=1.8, label=r"Threshold $f_{\mathrm{read}}=0.90$ ($R_{\mathrm{noise}}=9$)")

    cube_colors = {"945": "#0284c7", "964": "#2563eb", "1422": "#d97706", "1385": "#dc2626"}
    arm_markers = {"raster": "s", "poisson": "D"}

    # Exact clean text coordinates (xytext) to ensure zero collisions
    abs_positions = {
        ("945", 0.05): (0.04, 7.0, "left"),
        ("945", 0.025): (0.14, 4.0, "center"),
        ("945", 0.01): (0.31, 4.0, "center"),
        ("964", 0.05): (0.04, -19.5, "left"),
        ("964", 0.025): (0.28, -24.5, "left"),
        ("964", 0.01): (0.38, -36.1, "right"),
        ("1422", 0.05): (0.64, -7.5, "center"),
        ("1422", 0.025): (0.77, 8.5, "center"),
        ("1422", 0.01): (0.77, 17.5, "right"),
        ("1385", 0.05): (0.81, -11.5, "center"),
        ("1385", 0.025): (0.76, -2.8, "right"),
        ("1385", 0.01): (0.86, 25.0, "center"),
    }

    for fv, av, cid, b, arm in zip(f_vals, adv_vals, cubes, budgets, arms):
        ax_a.scatter(
            fv,
            av,
            s=85,
            c=cube_colors[cid],
            marker=arm_markers[arm],
            edgecolors="#0f172a",
            linewidth=0.9,
            zorder=5,
        )
        tx, ty, ha = abs_positions[(cid, b)]
        ax_a.annotate(
            f"id{cid} @{b*100:g}%",
            xy=(fv, av),
            xytext=(tx, ty),
            ha=ha,
            va="center",
            fontsize=8.2,
            color="#0f172a",
            arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.75, shrinkA=0, shrinkB=4),
        )

    for cid, col in cube_colors.items():
        ax_a.scatter([], [], c=col, s=55, edgecolors="#0f172a", label=f"id{cid}")
    ax_a.scatter([], [], c="#64748b", marker="s", s=60, edgecolors="#0f172a", label="Selected: raster")
    ax_a.scatter([], [], c="#64748b", marker="D", s=60, edgecolors="#0f172a", label="Selected: poisson")

    ax_a.text(0.03, 25.0, "Sparse Poisson Wins\n(Read-Noise Collapsed)", fontsize=9, fontweight="bold", color="#065f46")
    ax_a.text(0.02, -44.5, "Dense Raster Wins\n(Bright / Detail Preserved)", fontsize=9, fontweight="bold", color="#1e40af")
    ax_a.set_xlim(-0.02, 1.04)
    ax_a.set_ylim(-48, 31)
    ax_a.set_xlabel(r"Read-Noise Variance Fraction $f_{\mathrm{read}} = \sigma_e^2 / (\mu_e + \sigma_e^2)$")
    ax_a.set_ylabel("Raster Error − Poisson Error (pp)  [+ means Sparse Wins]")
    ax_a.set_title("A. Dimensionless Physics Selector Cleanly Separates All Regimes")
    ax_a.grid(True, linestyle=":", alpha=0.5)
    ax_a.legend(loc="lower right", bbox_to_anchor=(0.985, 0.16), ncol=2, fontsize=7.8, frameon=True, framealpha=0.95)

    for cid, col, lbl_c in [("1385", "#dc2626", "id1385 (Dim, 30 e⁻/ch)"), ("964", "#2563eb", "id964 (Bright, 1,026 e⁻/ch)")]:
        sub_c = sorted([r for r in clip_rows if r["cube"] == cid], key=lambda r: float(r["read_noise_e"]))
        nx_vals = [float(r["read_noise_e"]) for r in sub_c]
        y_sig = [float(r["signed_pca8_err_pct"]) for r in sub_c]
        y_pre = [float(r["preclip_pca8_err_pct"]) for r in sub_c]
        ax_b.plot(nx_vals, y_pre, "--o", color=col, lw=2.0, ms=5.5, alpha=0.75, label=f"{lbl_c} — Pre-clipped PCA8")
        ax_b.plot(nx_vals, y_sig, "-s", color=col, lw=2.6, ms=6.0, label=f"{lbl_c} — Signed-input PCA8 (Fix)")

    r3 = next(r for r in clip_rows if r["cube"] == "1385" and float(r["read_noise_e"]) == 3.0)
    r5 = next(r for r in clip_rows if r["cube"] == "1385" and float(r["read_noise_e"]) == 5.0)
    ax_b.annotate(
        f"3 e⁻ Fix: {float(r3['preclip_pca8_err_pct']):.1f}% → {float(r3['signed_pca8_err_pct']):.1f}%\n(-{float(r3['error_reduction_pp']):.1f} pp)",
        xy=(3.0, float(r3["preclip_pca8_err_pct"])),
        xytext=(1.75, float(r3["preclip_pca8_err_pct"]) + 20.0),
        ha="center",
        fontsize=8.5,
        fontweight="bold",
        color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fef2f2", ec="#dc2626", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.0),
    )
    ax_b.annotate(
        f"5 e⁻ Fix:\n-{float(r5['error_reduction_pp']):.1f} pp",
        xy=(5.0, float(r5["preclip_pca8_err_pct"])),
        xytext=(4.2, float(r5["preclip_pca8_err_pct"]) - 35.0),
        ha="center",
        fontsize=8.5,
        fontweight="bold",
        color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fef2f2", ec="#dc2626", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.0),
    )

    ax_b.set_xlabel("Detector Read Noise RMS (e⁻ / channel / readout)")
    ax_b.set_ylabel("1% Low-Dwell Raster PCA8 Error (%)")
    ax_b.set_title("B. Eliminating Positive Rectification Bias via Signed-Input PCA8")
    ax_b.grid(True, linestyle=":", alpha=0.5)
    ax_b.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.3)

    fig.suptitle(
        "Core Physics Unifications: Dimensionless SNR Regime Selector & Unbiased Signed-Input PCA8",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "fig3_read_noise_physics_and_clipping_fix.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_fig4_dose_and_chemistry(sweep: list[dict], crossed: list[dict]) -> Path:
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14.8, 6.2))

    cubes = ["945", "964", "1422", "1385"]
    x = np.arange(len(cubes), dtype=float)
    w = 0.28

    sub5 = {r["cube"]: r for r in sweep if float(r["budget"]) == 0.05 and float(r["noise_e"]) == 3.0}
    sub1 = {r["cube"]: r for r in sweep if float(r["budget"]) == 0.01 and float(r["noise_e"]) == 3.0}
    limit = float(next(iter(sub5.values()))["limit_e_a2"])

    dep1 = [float(sub1[c]["unified_deposited_max_e_a2"]) for c in cubes]
    up1 = [float(sub1[c]["unified_upper_e_a2"]) for c in cubes]
    up5 = [float(sub5[c]["unified_upper_e_a2"]) for c in cubes]
    dep5 = [float(sub5[c]["unified_deposited_max_e_a2"]) for c in cubes]

    ax_a.bar(x - 0.55 * w, dep1, w, label="Actual Deposited Max (1% budget)", color="#38bdf8", edgecolor="#0369a1", linewidth=0.6)
    ax_a.bar(x + 0.55 * w, up5, w, label="Guard Spillover Bound (5% budget)", color="#0f766e", edgecolor="#134e4a", linewidth=0.6)
    ax_a.bar(x + 0.55 * w, dep5, w, label="Actual Deposited Max (5% budget)", color="#5eead4", edgecolor="#0f766e", linewidth=0.6)

    for xp, c, v1, v5 in zip(x, cubes, up1, up5):
        arm1 = sub1[c]["unified_arm"]
        arm5 = sub5[c]["unified_arm"]
        # Put labels above the model cap line if close, else right above bar
        y1_txt = max(v1 + 0.35, limit + 0.35) if v1 > 12.5 else v1 + 0.35
        y5_txt = max(v5 + 0.35, limit + 0.35) if v5 > 12.5 else v5 + 0.35
        if v1 > 12.5 and v5 > 12.5:
            y5_txt = limit + 1.05
        ax_a.text(xp - 0.55 * w, y1_txt, f"{v1:.1f}\n({arm1})", ha="center", va="bottom", fontsize=7.6, color="#0369a1")
        ax_a.text(xp + 0.55 * w, y5_txt, f"{v5:.1f}\n({arm5})", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#134e4a")

    ax_a.axhline(limit, color="#dc2626", linestyle="--", lw=1.8, label=f"Model Cap: 0.5 × Dc_org = {limit:.2f} e⁻/Å²")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([f"id{c}" for c in cubes], fontsize=9.5)
    ax_a.set_ylabel("Peak Local Fluence (e⁻ / Å²)")
    ax_a.set_ylim(0, 19.2)
    ax_a.set_title("A. CumulativeDoseGuard Enforces 100% Safety Compliance (Zero Violations)")
    ax_a.grid(axis="y", linestyle=":", alpha=0.5)
    ax_a.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.4)

    ras_r = [float(sub1[c]["raster_carbon_r"]) for c in cubes]
    uni_r = [float(sub1[c]["unified_carbon_r"]) for c in cubes]
    crossed_map = {r["cube"]: r for r in crossed if r["twin"] == "damage" and float(r["noise_e"]) == 3.0}
    moha_r = [float(crossed_map[c]["moha_cfg_carbon_r"]) if c in crossed_map else np.nan for c in cubes]

    wb = 0.25
    br = ax_b.bar(x - wb, ras_r, wb, label="Fixed Raster (1%, 3 e⁻)", color="#94a3b8", edgecolor="#334155", linewidth=0.6)
    bu = ax_b.bar(x + wb, uni_r, wb, label="Unified 3-Way PACE-SEI (1%, 3 e⁻)", color="#0f766e", edgecolor="#134e4a", linewidth=0.7)
    valid_m = [i for i, v in enumerate(moha_r) if np.isfinite(v)]
    bm = ax_b.bar(
        x[valid_m],
        [moha_r[i] for i in valid_m],
        wb,
        label="Moha v2 Config Policy (crossed 1%, 3 e⁻)",
        color="#dc2626",
        edgecolor="#7f1d1d",
        linewidth=0.6,
    )

    for rect, val in zip(br, ras_r):
        ax_b.text(rect.get_x() + rect.get_width() / 2.0, val + 0.02, f"{val:.2f}", ha="center", va="bottom", fontsize=8.0, color="#334155")
    for rect, val in zip(bu, uni_r):
        ax_b.text(rect.get_x() + rect.get_width() / 2.0, val + 0.02, f"{val:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#134e4a")
    for rect, idx in zip(bm, valid_m):
        val = moha_r[idx]
        ax_b.text(rect.get_x() + rect.get_width() / 2.0, val + 0.02, f"{val:.2f}", ha="center", va="bottom", fontsize=8.0, color="#7f1d1d")

    ax_b.set_xticks(x)
    ax_b.set_xticklabels([f"id{c}" for c in cubes], fontsize=9.5)
    ax_b.set_ylabel("Carbon K-Edge Map Pearson r  [higher is better]")
    ax_b.set_ylim(0, 1.18)
    ax_b.set_title("B. Chemical Fidelity Preserved Across Bright & Dim SEIs (1%, 3 e⁻)")
    ax_b.grid(axis="y", linestyle=":", alpha=0.5)
    ax_b.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.3)

    fig.suptitle(
        "Model-Safe Dose Containment & Quantitative Carbon K-Edge Preservation",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.01,
        "Note: 0.5 × Dc_org (= 14.05 e⁻/Å² at 200 kV / 100 K) and spillover bounds are model-only simulation envelopes, not hardware-calibrated microscope protection.",
        ha="center",
        fontsize=8.5,
        style="italic",
        color="#475569",
    )
    fig.tight_layout(rect=[0, 0.035, 1, 0.94])
    out = FIG_DIR / "fig4_dose_guard_and_chemical_fidelity.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    crossed = _read_csv(RES_DIR / "crossed_vs_moha_v2.csv")
    sweep = _read_csv(RES_DIR / "four_cube_budget_sweep.csv")
    clip_rows = _read_csv(RES_DIR / "clipping_ablation.csv")
    summary = json.loads((RES_DIR / "benchmark_summary.json").read_text(encoding="utf-8"))

    outs = [
        plot_fig1_crossed(crossed, summary),
        plot_fig2_sweep(sweep),
        plot_fig3_physics_and_clipping(sweep, clip_rows),
        plot_fig4_dose_and_chemistry(sweep, crossed),
    ]
    for p in outs:
        print(f"Generated {p} ({p.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
