"""Generate publication-grade bilingual Figure 6 (EN & ZH) for TritonCryoEM:
20-Seed Quantitative & Mechanism Dashboard for Zero-Symmetry-Prior Uncentered 52 kDa Streptavidin (EMPIAR-10335).

Archetype A (2x2 Rounded-Card Quantitative Dashboard, Dopely Retro Blues):
  a: Core Mechanism — Four-quadrant pure-C1 Pass-2 FSC_6A scatter (Pilot A vs Pilot B,
     0.51 watershed + y=x selection line: Dual-Success, K=2 Rescue, Dual-Failure Seed 106)
     paired with the 10-group (<=6.0 A) cross-half symmetry screen (0.10 Bonferroni gate).
  b: Terminal Accuracy & Chirality Equivalence — Full bimodal overview (19 D2 cluster vs
     collapsed C1 Seed 106) opening into a large Zoom-in Inset (2.555-2.658 A x 0.7805-0.7875)
     distinguishing Hand +1 (13) vs -1 (6) with marginal median/IQR box-whisker strips.
  c: Full-Spectrum 20-Seed FSC Spaghetti Overlay — All 19 D2 phase-randomized Corrected FSC
     curves overlaid + 19-seed Map-to-Model FSC ribbon (rigid 6J6K) + Seed 106 C1 failure curve.
  d: K=1 vs K=2 Stacked Stage Runtime & Early-Stop Cost-Effectiveness — Shared Stage 0 (-160 s)
     and Pass-2 early termination (~7.1 min marginal 2nd start; -594 s pruned vs 2x naive run),
     lifting blind D2 convergence from 12/20 (60.0%) to 19/20 (95.0%).
"""
from __future__ import annotations

import json
import pathlib
import sys

DATA_ROOT = pathlib.Path(r"F:\triton_cryoem_data")
VENV_SITE = DATA_ROOT / ".venv_win_rocm" / "Lib" / "site-packages"
if VENV_SITE.is_dir() and str(VENV_SITE) not in sys.path:
    sys.path.insert(0, str(VENV_SITE))

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# --- Locked Dopely Retro Blues Palette ---
C_NAVY = "#004B87"
C_STEEL = "#2E6A9B"
C_SLATE = "#5D88B0"
C_SLATE_LT = "#8CA7C4"
C_TEAL = "#2A7B76"
C_TEAL_LT = "#8CC7C1"
C_AMBER = "#C78A49"
C_AMBER_LT = "#E9C79B"
C_CORAL = "#C44536"
C_PLUM = "#98629C"
C_TEXT = "#1E242B"
C_MUTED = "#52606D"
C_AXIS = "#8A98A8"
C_BORDER = "#D4E0EC"
C_GRID = "#E6EDF4"
C_BG = "#FFFFFF"
C_PILL_OK = "#EAF5F3"
C_PILL_NAVY = "#EEF4FA"
C_PILL_WARN = "#FDF1EF"
C_GRAY_BAR = "#B9C7D4"

PANEL_K2 = DATA_ROOT / "overnight_20261229" / "panel_20seed_52kda_2start_k2_s101"
PANEL_K1 = DATA_ROOT / "overnight_20261229" / "panel_20seed_52kda_gate01_s101"
OUT_TMP = DATA_ROOT / "fig_10335_20seed_build"


def _add_card(ax_bg, fig, x, y, w, h, letter: str, title: str) -> None:
    rect = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.012",
        transform=ax_bg.transAxes,
        facecolor=C_BG,
        edgecolor=C_BORDER,
        linewidth=1.35,
        zorder=1,
    )
    ax_bg.add_patch(rect)
    fig.text(
        x + 0.013, y + h - 0.016, letter,
        fontsize=11.4, fontweight="bold", color=C_NAVY,
        va="top", ha="left", zorder=10,
    )
    fig.text(
        x + 0.030, y + h - 0.016, title,
        fontsize=10.0, fontweight="bold", color=C_TEXT,
        va="top", ha="left", zorder=10,
    )


def _add_pill(ax_bg, fig, x, y, w, h, text: str, fc: str = C_PILL_OK, tc: str = C_TEAL) -> None:
    pill = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.007",
        transform=ax_bg.transAxes,
        facecolor=fc,
        edgecolor="none",
        zorder=2,
    )
    ax_bg.add_patch(pill)
    fig.text(
        x + w / 2.0, y + h / 2.0, text,
        fontsize=7.15, fontweight="bold", color=tc,
        va="center", ha="center", zorder=10,
    )


def _style_ax(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C_AXIS)
    ax.spines["bottom"].set_color(C_AXIS)
    ax.spines["left"].set_linewidth(0.85)
    ax.spines["bottom"].set_linewidth(0.85)
    ax.tick_params(colors=C_TEXT, labelsize=7.7, length=2.8, width=0.8)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=C_GRID, linewidth=0.72, zorder=0)
    ax.set_axisbelow(True)


def load_20seed_dataset() -> dict:
    sum_k2 = json.loads((PANEL_K2 / "summary_20seed_52kda_full_p123.json").read_text(encoding="utf-8"))
    sum_k1 = json.loads((PANEL_K1 / "summary_20seed_52kda_full_p123.json").read_text(encoding="utf-8"))
    rows_k2 = sum_k2["rows"]
    rows_k1 = sum_k1["rows"]

    # Collect full-spectrum (shells 5..61 -> 0.036..0.445 A^-1) FSC curves for all 19 D2 seeds + Seed 106 C1 + Map-Model FSC
    fov = 128.0 * 1.072  # 137.216 A
    s_min, s_max = 5, 58  # 27.4 A .. 2.366 A (matches j3_robust last shell 58)
    shells_full = np.arange(s_min, s_max + 1, dtype=np.int32)
    freqs_full = shells_full / fov

    d2_full_curves = []
    mm_full_curves = []
    c1_106_curve = None

    for r in rows_k2:
        sd = PANEL_K2 / f"seed_{r['seed']}"
        if not sd.is_dir():
            sd = PANEL_K1 / f"seed_{r['seed']}"
        if r["selected_symmetry"] != "D2":
            nf = json.loads((sd / "phase3" / "native_fsc.json").read_text(encoding="utf-8"))
            unmasked_all = np.asarray(nf["unmasked"], dtype=np.float64)
            c1_106_curve = unmasked_all[s_min : s_max + 1].copy()
            continue

        jf = json.loads((sd / "phase3" / "postprocess" / "j3_fsc.json").read_text(encoding="utf-8"))
        rob = json.loads((sd / "phase3" / "postprocess" / "j3_robust.json").read_text(encoding="utf-8"))
        r_first = int(rob["first"])  # 43
        r_last = int(rob["last"])    # 58
        corr_hi = np.asarray(rob["rows"]["4"]["corrected"], dtype=np.float64)

        fixed_fsc_all = np.asarray(jf["fixed"]["4"]["FSC_true"], dtype=np.float64)
        curve = fixed_fsc_all[s_min : s_max + 1].copy()
        for s_idx, sh in enumerate(shells_full):
            if r_first <= sh <= r_last:
                curve[s_idx] = corr_hi[sh - r_first]
        d2_full_curves.append(curve)

        mf = json.loads((sd / "phase3" / "postprocess" / "model_final_mrc_fit.json").read_text(encoding="utf-8"))
        # resolution_A_and_fsc is for s = 1..63 (0-indexed -> s-1)
        mm_pairs = mf["metrics_full"]["resolution_A_and_fsc"]
        mm_vals = np.array([float(mm_pairs[sh - 1][1]) for sh in shells_full], dtype=np.float64)
        mm_full_curves.append(mm_vals)

    # Representative Pass-2 10-group symmetry screen from median D2 seed 10335103
    sym_103 = json.loads((PANEL_K2 / "seed_10335103" / "phase2_c1_screen" / "symmetry_screen_pass2.json").read_text(encoding="utf-8"))

    return {
        "sum_k2": sum_k2,
        "sum_k1": sum_k1,
        "rows_k2": rows_k2,
        "rows_k1": rows_k1,
        "freqs_full": freqs_full,
        "d2_curves": np.vstack(d2_full_curves),
        "mm_curves": np.vstack(mm_full_curves),
        "c1_106_curve": c1_106_curve,
        "sym_103": sym_103,
    }


def render_dashboard(lang: str, data: dict) -> pathlib.Path:
    is_zh = lang == "zh"
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = (
        ["Microsoft YaHei", "SimHei", "DejaVu Sans"] if is_zh else ["Arial", "DejaVu Sans"]
    )
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.default"] = "regular"

    fig = plt.figure(figsize=(13.2, 8.2), dpi=280, facecolor=C_BG)
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=-10)
    ax_bg.set_xlim(0.0, 1.0)
    ax_bg.set_ylim(0.0, 1.0)
    ax_bg.axis("off")

    mx, my, gx, gy = 0.014, 0.016, 0.016, 0.022
    cw = (1.0 - 2 * mx - gx) / 2.0  # 0.478
    ch = (1.0 - 2 * my - gy) / 2.0  # 0.473
    b_a = (mx, my + ch + gy, cw, ch)
    b_b = (mx + cw + gx, my + ch + gy, cw, ch)
    b_c = (mx, my, cw, ch)
    b_d = (mx + cw + gx, my, cw, ch)

    rows_k2 = data["rows_k2"]
    agg_k2 = data["sum_k2"]["aggregate_stats"]
    agg_k1 = data["sum_k1"]["aggregate_stats"]

    # =========================================================================
    # CARD A: Step 1 (y=x C1 Pass-2 Selection, No Threshold) + Step 2 (0.10 Gate)
    # =========================================================================
    _add_card(
        ax_bg, fig, *b_a, "a",
        ("两步零先验机制：(1) 纯 C1 半图择优 (y = x) → (2) 10 点群旋转检验 (0.10 门限)"
         if is_zh else
         "Two-Step Mechanism: (1) C1 Half-Map Selection (y = x) → (2) 10-Group Test (0.10 Gate)"),
    )

    # Left sub-axis: Start A vs Start B pure-C1 Pass-2 FSC_6A (ONLY y=x decision rule; zero magic threshold!)
    ax_a1 = fig.add_axes([b_a[0] + 0.052, b_a[1] + 0.098, 0.228, 0.292])
    lo_q, hi_q = 0.345, 0.785
    # Shade above y=x (Start B selected) vs below y=x (Start A selected) subtly
    grid_xy = np.linspace(lo_q, hi_q, 100)
    ax_a1.fill_between(grid_xy, grid_xy, hi_q, color="#EEF4FA", alpha=0.55, zorder=0)
    ax_a1.fill_between(grid_xy, lo_q, grid_xy, color="#F5FAF9", alpha=0.55, zorder=0)
    ax_a1.plot([lo_q, hi_q], [lo_q, hi_q], color=C_NAVY, lw=1.35, ls="--", zorder=2)

    # Look up K=1 (Start A alone) blind symmetry outcome for each seed so rescue is exact from Step-2 0.10 gate
    k1_sym_by_seed = {r["seed"]: r["selected_symmetry"] for r in data["rows_k1"]}
    xs_a = [r["pilot_selection"]["score_a_fsc_6a"] for r in rows_k2]
    ys_b = [r["pilot_selection"]["score_b_fsc_6a"] for r in rows_k2]

    first_keep, first_resc, first_fail = True, True, True
    for r, xa, yb in zip(rows_k2, xs_a, ys_b):
        s_short = r["seed"] - 10335000
        sym_k2 = r["selected_symmetry"]
        sym_k1 = k1_sym_by_seed[r["seed"]]
        if sym_k2 != "D2":
            ax_a1.scatter(
                [xa], [yb], s=60, marker="X", color=C_CORAL, edgecolors="#FFFFFF", linewidths=0.7, zorder=8,
                label=("双起点均未过 0.10 门限 (1: #106)" if is_zh else "Neither passes 0.10 gate (1: #106)") if first_fail else None,
            )
            first_fail = False
            ax_a1.annotate(f"#{s_short} (C1)", xy=(xa, yb), xytext=(xa - 0.055, yb + 0.038),
                           ha="center", fontsize=6.5, fontweight="bold", color=C_CORAL,
                           arrowprops=dict(arrowstyle="-", color=C_CORAL, lw=0.85), zorder=9)
        elif sym_k1 != "D2":
            # Start A failed to reach D2 alone (6 C1 + 2 C2 = 8 seeds), rescued to D2 by Start B (yb > xa)!
            ax_a1.scatter(
                [xa], [yb], s=46, marker="D", color=C_TEAL, edgecolors="#FFFFFF", linewidths=0.7, zorder=7,
                label=("K=2 救活至 D2 (7 组: A 为 C1/C2 → B 胜出)" if is_zh else "Rescued to D2 by B (7: A was C1/C2)") if first_resc else None,
            )
            first_resc = False
        else:
            ax_a1.scatter(
                [xa], [yb], s=38, marker="o", color=C_NAVY, edgecolors="#FFFFFF", linewidths=0.65, zorder=6,
                label=("A 已达 D2，取 max 保持 D2 (12 组)" if is_zh else "Start A already D2, max keeps D2 (12)") if first_keep else None,
            )
            first_keep = False

    rescue_offsets = {
        113: (+0.008, -0.018, "left"),
        102: (-0.010, +0.017, "center"),
        111: (+0.010, +0.014, "left"),
        119: (+0.012, -0.013, "left"),
        108: (+0.012, -0.003, "left"),
        103: (+0.011, -0.008, "left"),
        105: (+0.011, -0.004, "left"),
    }
    for r, xa, yb in zip(rows_k2, xs_a, ys_b):
        s_short = r["seed"] - 10335000
        if s_short in rescue_offsets:
            dx, dy, ha_v = rescue_offsets[s_short]
            ax_a1.text(xa + dx, yb + dy, f"{s_short}", fontsize=6.0, fontweight="bold",
                       color=C_TEAL, ha=ha_v, va="center", zorder=9)

    ax_a1.text(0.358, 0.770,
               "y > x: 选起点 B (16/20)" if is_zh else "y > x: pick Start B (16/20)",
               fontsize=6.3, fontweight="bold", color=C_NAVY, ha="left", va="top")
    ax_a1.text(0.772, 0.358,
               "y < x: 选起点 A (4/20)" if is_zh else "y < x: pick Start A (4/20)",
               fontsize=6.3, fontweight="bold", color=C_STEEL, ha="right", va="bottom")
    ax_a1.text(0.518, 0.490,
               "y = x (取 max)" if is_zh else "y = x (pick max)",
               fontsize=6.2, color=C_NAVY, rotation=38, fontweight="bold")

    ax_a1.set_xlim(lo_q, hi_q)
    ax_a1.set_ylim(lo_q, hi_q)
    ax_a1.set_xticks([0.40, 0.50, 0.60, 0.70])
    ax_a1.set_yticks([0.40, 0.50, 0.60, 0.70])
    ax_a1.set_title("(1) 纯 C1 半图一致性 (无阈值，取 max)" if is_zh else "Step 1: C1 Half-Map FSC (pick max, no gate)",
                    fontsize=7.3, fontweight="bold", color=C_NAVY, pad=5)
    ax_a1.set_xlabel("起点 A 半图 $\\mathrm{FSC}_{6\\mathrm{Å}}(V_1, V_2)$" if is_zh else "Start A Half-Map $\\mathrm{FSC}_{6\\mathrm{Å}}(V_1, V_2)$",
                     fontsize=7.4, fontweight="bold", color=C_TEXT)
    ax_a1.set_ylabel("起点 B 半图 $\\mathrm{FSC}_{6\\mathrm{Å}}(V_1, V_2)$" if is_zh else "Start B Half-Map $\\mathrm{FSC}_{6\\mathrm{Å}}(V_1, V_2)$",
                     fontsize=7.4, fontweight="bold", color=C_TEXT)
    _style_ax(ax_a1, grid_axis="both")
    ax_a1.legend(loc="lower right", bbox_to_anchor=(1.0, 0.08), frameon=True, facecolor="#FFFFFF",
                 edgecolor=C_BORDER, fontsize=5.65, handletextpad=0.25, borderpad=0.28)

    # Right sub-axis of Card A: Step 2 — 10-Group Rotated Symmetry Test (g != I, 0.10 Bonferroni gate)
    ax_a2 = fig.add_axes([b_a[0] + 0.326, b_a[1] + 0.098, 0.134, 0.292])
    cands = sorted(data["sym_103"]["candidates"], key=lambda x: x["score"], reverse=True)
    d2_it = next(c for c in cands if c["name"] == "D2")
    c2_it = next(c for c in cands if c["name"] == "C2")
    others = [c for c in cands if c["name"] not in ("D2", "C2")]
    ordered = [d2_it, c2_it] + others
    nms = [c["name"] for c in ordered]
    scs = [float(c["score"]) for c in ordered]
    yp = np.arange(len(ordered))[::-1]
    cols_s = [C_NAVY if n == "D2" else (C_SLATE if n == "C2" else C_GRAY_BAR) for n in nms]
    ax_a2.barh(yp, scs, height=0.66, color=cols_s, edgecolor="none", zorder=3)
    ax_a2.axvline(0.0, color=C_AXIS, lw=0.8, zorder=2)
    ax_a2.axvline(0.10, color=C_CORAL, lw=1.1, ls="--", zorder=4)
    ax_a2.text(0.13, 2.1, "0.10 阈值\n(α=0.01)" if is_zh else "0.10 gate\n(α=0.01)",
               color=C_CORAL, fontsize=6.1, fontweight="bold", va="center", ha="left")
    for yi, nm, sc in zip(yp, nms, scs):
        if nm in ("D2", "C2"):
            ax_a2.text(sc + 0.02, yi, f"+{sc:.2f}", va="center", ha="left", fontsize=6.6,
                       fontweight="bold", color=(C_NAVY if nm == "D2" else C_STEEL))
        elif sc < 0:
            ax_a2.text(sc - 0.02, yi, f"{sc:+.2f}", va="center", ha="right", fontsize=5.9, color=C_MUTED)
        else:
            ax_a2.text(-0.02, yi, f"{sc:+.2f}", va="center", ha="right", fontsize=5.9, color=C_MUTED)
    ax_a2.set_yticks(yp)
    ax_a2.set_yticklabels(nms, fontsize=7.0, fontweight="bold")
    ax_a2.set_xlim(-0.34, 0.94)
    ax_a2.set_xticks([0.0, 0.4, 0.8])
    ax_a2.set_title("(2) 10 群旋转检验 (g≠I)" if is_zh else "Step 2: 10-Group Test (g≠I)",
                    fontsize=7.3, fontweight="bold", color=C_NAVY, pad=5)
    ax_a2.set_xlabel("旋转半图 CC ($g\\cdot V_1, V_2$)" if is_zh else "Rotated CC ($g\\cdot V_1, V_2$)",
                     fontsize=7.1, fontweight="bold", color=C_TEXT)
    _style_ax(ax_a2, grid_axis="x")

    _add_pill(
        ax_bg, fig, b_a[0] + 0.013, b_a[1] + 0.012, b_a[2] - 0.026, 0.036,
        ("单起点合并成功率 p = 30/40 (75.0%) · 理论 1−(1−p)² = 93.8% vs 实测 19/20 (95.0%) · 0/40 假阳性"
         if is_zh else
         "Pooled single-start p = 30/40 (75.0%) · 1−(1−p)² = 93.8% vs observed 19/20 (95.0%) · 0/40 false positives"),
        fc=C_PILL_OK, tc=C_TEAL,
    )

    # =========================================================================
    # CARD B: Bimodal Overview + Large Zoom-In Inset (Resolution vs CC_mask & Hand)
    # =========================================================================
    _add_card(
        ax_bg, fig, *b_b, "b",
        ("终态分辨率 vs 刚体 6J6K 相关性及正反手性等价性 (+1 vs −1)"
         if is_zh else
         "Terminal Resolution vs Rigid 6J6K CC_mask & Enantiomorphic Equivalence"),
    )

    d2_rows = [r for r in rows_k2 if r["selected_symmetry"] == "D2"]
    c1_row = next(r for r in rows_k2 if r["selected_symmetry"] != "D2")

    # Left compact overview box showing bimodal gap (19 D2 cluster vs Seed 106 C1 outlier)
    ax_b_ov = fig.add_axes([b_b[0] + 0.048, b_b[1] + 0.098, 0.115, 0.278])
    d2_res = np.array([float(r["corrected_fsc0143_native_A"]) for r in d2_rows])
    d2_cc = np.array([float(r["cc_mask"]) for r in d2_rows])
    d2_hand = np.array([int(r["hand"]) for r in d2_rows])

    ax_b_ov.scatter(d2_res, d2_cc, s=22, color=C_NAVY, alpha=0.75, zorder=5)
    c1_res_unm = float(c1_row["unmasked_fsc0143_native_A"])  # 4.276 A
    c1_cc = float(c1_row["cc_mask"])                         # 0.1744
    ax_b_ov.scatter([c1_res_unm], [c1_cc], s=55, marker="X", color=C_CORAL, zorder=6)
    ax_b_ov.annotate(
        ("#106 (C1 塌缩)\n4.28 Å* · CC 0.174" if is_zh else "#106 (C1 fail)\n4.28 Å* · CC 0.174"),
        xy=(c1_res_unm, c1_cc), xytext=(3.38, 0.31),
        ha="center", va="center", fontsize=6.2, fontweight="bold", color=C_CORAL,
        bbox=dict(boxstyle="round,pad=0.20", fc=C_PILL_WARN, ec=C_CORAL, lw=0.8),
        arrowprops=dict(arrowstyle="-|>", color=C_CORAL, lw=0.9),
        zorder=8,
    )
    zoom_box = mpatches.Rectangle((2.50, 0.755), 0.22, 0.055, fill=False, ec=C_NAVY, lw=1.1, ls="--", zorder=7)
    ax_b_ov.add_patch(zoom_box)
    ax_b_ov.text(2.62, 0.735, "19/20 D2 簇\n(右侧放大 →)" if is_zh else "19/20 D2 cluster\n(zoom right →)",
                 fontsize=6.2, fontweight="bold", color=C_NAVY, ha="left", va="top")
    ax_b_ov.set_xlim(2.40, 4.50)
    ax_b_ov.set_ylim(0.11, 0.85)
    ax_b_ov.set_xticks([2.6, 3.4, 4.2])
    ax_b_ov.set_xlabel("FSC 0.143 (Å)*", fontsize=7.4, fontweight="bold", color=C_TEXT)
    ax_b_ov.set_ylabel("刚体 6J6K $\\mathrm{CC}_{\\mathrm{mask}}$" if is_zh else "Rigid 6J6K $\\mathrm{CC}_{\\mathrm{mask}}$",
                       fontsize=7.6, fontweight="bold", color=C_TEXT)
    ax_b_ov.set_title("全量 20 种子双峰分布" if is_zh else "All-20 Bimodal View",
                      fontsize=7.4, fontweight="bold", color=C_MUTED, pad=5)
    _style_ax(ax_b_ov)

    # Right Large Zoom-in Inset (2.556 - 2.656 A x 0.7806 - 0.7874) + Marginal Boxplots
    zx0, zy0, zw, zh_in = b_b[0] + 0.214, b_b[1] + 0.098, 0.212, 0.244
    ax_bz = fig.add_axes([zx0, zy0, zw, zh_in])
    ax_btop = fig.add_axes([zx0, zy0 + zh_in + 0.006, zw, 0.036])
    ax_brgt = fig.add_axes([zx0 + zw + 0.006, zy0, 0.028, zh_in])

    m_pos = d2_hand == 1
    m_neg = d2_hand == -1
    ax_bz.scatter(
        d2_res[m_pos], d2_cc[m_pos], s=48, marker="o", color=C_NAVY,
        edgecolors="#FFFFFF", linewidths=0.75, zorder=6,
        label=(f"手性 +1 (n=13, 中位 {np.median(d2_res[m_pos]):.3f} Å)"
               if is_zh else
               f"Hand +1 (n=13, med. {np.median(d2_res[m_pos]):.3f} Å)"),
    )
    ax_bz.scatter(
        d2_res[m_neg], d2_cc[m_neg], s=48, marker="D", color=C_TEAL,
        edgecolors="#FFFFFF", linewidths=0.75, zorder=7,
        label=(f"手性 −1 (n=6, 中位 {np.median(d2_res[m_neg]):.3f} Å)"
               if is_zh else
               f"Hand −1 (n=6, med. {np.median(d2_res[m_neg]):.3f} Å)"),
    )
    med_r = float(np.median(d2_res))
    med_c = float(np.median(d2_cc))
    ax_bz.axvline(med_r, color=C_NAVY, lw=0.95, ls=":", alpha=0.7, zorder=3)
    ax_bz.axhline(med_c, color=C_NAVY, lw=0.95, ls=":", alpha=0.7, zorder=3)

    # Highlight representative median seed #103 (2.570 A, CC=0.7827, Hand +1)
    r103 = next(r for r in d2_rows if r["seed"] == 10335103)
    ax_bz.annotate(
        ("代表性种子 #103\n(2.570 Å, 图 5)" if is_zh else "Rep. seed #103\n(2.570 Å, Fig. 5)"),
        xy=(r103["corrected_fsc0143_native_A"], r103["cc_mask"]),
        xytext=(2.596, 0.7817),
        fontsize=6.35, fontweight="bold", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.20", fc=C_PILL_NAVY, ec=C_NAVY, lw=0.8),
        arrowprops=dict(arrowstyle="-|>", color=C_NAVY, lw=0.9),
        zorder=9,
    )

    z_xlim = (2.556, 2.658)
    z_ylim = (0.7806, 0.7874)
    ax_bz.set_xlim(*z_xlim)
    ax_bz.set_ylim(*z_ylim)
    ax_bz.set_xticks([2.56, 2.58, 2.60, 2.62, 2.64])
    ax_bz.set_yticks([0.781, 0.783, 0.785, 0.787])
    ax_bz.set_xlabel("掩膜校正 $\\mathrm{FSC}_{0.143}$ (原生 128³, Å)" if is_zh else "Corrected $\\mathrm{FSC}_{0.143}$ (native 128³, Å)",
                     fontsize=7.5, fontweight="bold", color=C_TEXT)
    ax_bz.set_ylabel("刚体 6J6K $\\mathrm{CC}_{\\mathrm{mask}}$" if is_zh else "Rigid 6J6K $\\mathrm{CC}_{\\mathrm{mask}}$",
                     fontsize=7.4, fontweight="bold", color=C_TEXT, labelpad=2)
    _style_ax(ax_bz)
    ax_bz.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=C_BORDER, fontsize=6.25, handletextpad=0.3)

    # Top marginal horizontal box-whisker
    ax_btop.boxplot(
        d2_res, orientation="horizontal", widths=0.55, patch_artist=True,
        boxprops=dict(facecolor=C_PILL_NAVY, edgecolor=C_NAVY, lw=1.0),
        medianprops=dict(color=C_CORAL, lw=1.6),
        whiskerprops=dict(color=C_NAVY, lw=1.0),
        capprops=dict(color=C_NAVY, lw=1.0),
        flierprops=dict(marker="o", markersize=3, markeredgecolor=C_NAVY),
    )
    ax_btop.set_xlim(*z_xlim)
    ax_btop.axis("off")
    ax_btop.text(
        0.50, 1.02,
        (f"19 D2 放大框: 中位 {med_r:.3f} Å (IQR {agg_k2['corrected_fsc0143_native_A']['iqr']:.3f} Å, 极差 0.086 Å)"
         if is_zh else
         f"19-D2 Zoom: Median {med_r:.3f} Å (IQR {agg_k2['corrected_fsc0143_native_A']['iqr']:.3f} Å, span 0.086 Å)"),
        transform=ax_btop.transAxes, ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=C_NAVY,
    )

    # Right marginal vertical box-whisker
    ax_brgt.boxplot(
        d2_cc, orientation="vertical", widths=0.55, patch_artist=True,
        boxprops=dict(facecolor=C_PILL_OK, edgecolor=C_TEAL, lw=1.0),
        medianprops=dict(color=C_CORAL, lw=1.6),
        whiskerprops=dict(color=C_TEAL, lw=1.0),
        capprops=dict(color=C_TEAL, lw=1.0),
        flierprops=dict(marker="o", markersize=3, markeredgecolor=C_TEAL),
    )
    ax_brgt.set_ylim(*z_ylim)
    ax_brgt.axis("off")

    _add_pill(
        ax_bg, fig, b_b[0] + 0.013, b_b[1] + 0.012, b_b[2] - 0.026, 0.036,
        ("手性 +1:−1 = 13:6 (双侧二项 p = 0.167, 无偏) · CC_mask 极差仅 0.0052 (*#106 以未掩膜 FSC 4.28 Å 标示)"
         if is_zh else
         "Chirality +1:−1 = 13:6 (binomial p = 0.167, unbiased) · CC_mask span 0.0052 (*#106 plotted at unmasked 4.28 Å)"),
        fc=C_PILL_NAVY, tc=C_NAVY,
    )

    # =========================================================================
    # CARD C: 20-Seed Full-Spectrum FSC Spaghetti Overlay + Map-to-Model Ribbon
    # =========================================================================
    _add_card(
        ax_bg, fig, *b_c, "c",
        ("20 组胜出种子全频段金标准 FSC 束带叠画与图—模型 FSC"
         if is_zh else
         "20-Seed Gold-Standard FSC Spaghetti Overlay & Map–Model FSC Ribbon"),
    )
    ax_c = fig.add_axes([b_c[0] + 0.056, b_c[1] + 0.120, b_c[2] - 0.084, 0.272])
    freqs = data["freqs_full"]
    d2_curves = data["d2_curves"]
    mm_curves = data["mm_curves"]
    c1_curve = data["c1_106_curve"]

    # Plot all 19 individual D2 Corrected FSC curves
    for idx_c in range(d2_curves.shape[0]):
        ax_c.plot(
            freqs, d2_curves[idx_c], color=C_NAVY, alpha=0.24, lw=1.15, zorder=4,
            label=("19 条 D2 掩膜校正 FSC 曲线 (2.56–2.65 Å)" if is_zh else "19 D2 Corrected FSC curves (2.56–2.65 Å)") if idx_c == 0 else None,
        )
    ax_c.plot(freqs, np.median(d2_curves, axis=0), color=C_NAVY, lw=2.15, zorder=6)

    # Plot 19-seed Map-to-Model FSC mean + min-max ribbon (rigid PDB 6J6K, 0 atoms moved)
    mm_mean = mm_curves.mean(axis=0)
    mm_lo = mm_curves.min(axis=0)
    mm_hi = mm_curves.max(axis=0)
    ax_c.fill_between(freqs, mm_lo, mm_hi, color=C_TEAL, alpha=0.18, zorder=3)
    ax_c.plot(
        freqs, mm_mean, color=C_TEAL, lw=1.85, ls="-.", zorder=5,
        label=("19 D2 刚体 6J6K 图—模型 FSC 均值带 (0.5: 2.92 Å)" if is_zh else "19-D2 Rigid 6J6K Map–Model FSC band (0.5: 2.92 Å)"),
    )

    # Plot failed Seed 106 (C1, raw unmasked FSC)
    ax_c.plot(
        freqs, c1_curve, color=C_CORAL, lw=1.65, ls="--", alpha=0.90, zorder=5,
        label=("唯一失败 #106 (C1 未掩膜 FSC: 4.28 Å)" if is_zh else "Single failure #106 (C1 unmasked FSC: 4.28 Å)"),
    )

    ax_c.axhline(0.5, color=C_GRID, lw=0.95, ls=":", zorder=1)
    ax_c.axhline(0.143, color=C_MUTED, lw=1.05, ls="--", zorder=2)
    ax_c.text(0.285, 0.162, "FSC = 0.143", fontsize=6.9, fontweight="bold", color=C_MUTED, ha="center")
    ax_c.text(0.044, 0.518, "FSC = 0.50", fontsize=6.7, color=C_MUTED, ha="left")

    # Callouts at 4.28 A (#106) and 2.57 A (19 D2 bundle)
    ax_c.annotate(
        ("#106 (C1): 4.28 Å" if is_zh else "#106 (C1): 4.28 Å"),
        xy=(1.0 / 4.276, 0.143), xytext=(0.155, 0.34),
        ha="center", va="center", fontsize=6.7, fontweight="bold", color=C_CORAL,
        bbox=dict(boxstyle="round,pad=0.22", fc=C_PILL_WARN, ec=C_CORAL, lw=0.85),
        arrowprops=dict(arrowstyle="-|>", color=C_CORAL, lw=0.95),
        zorder=8,
    )
    med_nat = agg_k2["corrected_fsc0143_native_A"]["median"]
    ax_c.annotate(
        (f"19 条 D2 紧束带\n中位 {med_nat:.2f} Å" if is_zh else f"19-D2 tight bundle\nMedian {med_nat:.2f} Å"),
        xy=(1.0 / med_nat, 0.143), xytext=(0.376, 0.72),
        ha="center", va="center", fontsize=6.85, fontweight="bold", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.24", fc=C_PILL_NAVY, ec=C_NAVY, lw=0.9),
        arrowprops=dict(arrowstyle="-|>", color=C_NAVY, lw=1.0),
        zorder=8,
    )

    ax_c.set_xlim(0.035, 0.435)
    ax_c.set_ylim(-0.06, 1.04)
    ax_c.set_xticks([0.10, 0.20, 0.30, 1.0 / med_nat])
    ax_c.set_xticklabels(["0.10\n(10.0 Å)", "0.20\n(5.00 Å)", "0.30\n(3.33 Å)", f"0.389\n({med_nat:.2f} Å)"], fontsize=7.0)
    ax_c.set_xlabel("空间频率 (1/Å，括号为对应分辨率)" if is_zh else "Spatial Frequency (1/Å, resolution in parentheses)",
                    fontsize=7.8, fontweight="bold", color=C_TEXT)
    ax_c.set_ylabel("傅里叶壳层相关 (FSC)" if is_zh else "Fourier Shell Correlation (FSC)",
                    fontsize=7.9, fontweight="bold", color=C_TEXT)
    _style_ax(ax_c)
    ax_c.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor=C_BORDER, fontsize=6.45, handlelength=1.7)

    _add_pill(
        ax_bg, fig, b_c[0] + 0.013, b_c[1] + 0.012, b_c[2] - 0.026, 0.036,
        ("全部 20 种子未过滤中位: 未掩膜 FSC_0.143 = 2.84 Å · CC_mask = 0.7842 · 图—模型 FSC_0.5 = 2.92 Å"
         if is_zh else
         "All-20 unfiltered median: Unmasked FSC_0.143 = 2.84 Å · CC_mask = 0.7842 · Map–Model FSC_0.5 = 2.92 Å"),
        fc=C_PILL_NAVY, tc=C_NAVY,
    )

    # =========================================================================
    # CARD D: K=1 vs K=2 Measured Stacked Stage Wall-Clock (No Artificial Ghost Box)
    # =========================================================================
    _add_card(
        ax_bg, fig, *b_d, "d",
        ("单起点 (K=1, 16.3 min) vs 双起点 (K=2, 24.1 min) 实测分阶段耗时"
         if is_zh else
         "Measured Per-Seed Stage Runtime: Single-Start (K=1) vs Two-Start (K=2)"),
    )
    ax_d = fig.add_axes([b_d[0] + 0.094, b_d[1] + 0.112, b_d[2] - 0.118, 0.256])

    rows_k1 = data["rows_k1"]
    s0_m = float(np.mean([r["wall_seconds"]["stage0_only"] for r in rows_k1])) / 60.0
    p1_a_m = float(np.mean([r["wall_seconds"]["phase1_wall"] for r in rows_k1])) / 60.0
    c1_a_m = float(np.mean([r["wall_seconds"]["phase2_c1_screen"] for r in rows_k1])) / 60.0
    p2m_k1 = float(np.mean([r["wall_seconds"]["phase2_main"] for r in rows_k1])) / 60.0
    tot_k1 = float(np.mean([r["wall_seconds"]["total_end_to_end"] for r in rows_k1])) / 60.0
    tail_k1 = tot_k1 - (s0_m + p1_a_m + c1_a_m + p2m_k1)

    p1_b_m = float(np.mean([r["pilot_selection"]["pilot_b_p1_s"] for r in rows_k2])) / 60.0
    c1_b_m = float(np.mean([r["pilot_selection"]["pilot_b_c1_pass12_s"] for r in rows_k2])) / 60.0
    p2m_k2 = float(np.mean([r["wall_seconds"]["phase2_main"] for r in rows_k2])) / 60.0
    tot_k2 = float(np.mean([r["wall_seconds"]["total_end_to_end"] for r in rows_k2])) / 60.0
    tail_k2 = tot_k2 - (s0_m + p1_a_m + c1_a_m + p1_b_m + c1_b_m + p2m_k2)

    k1_segs = [
        ("Stage 0", s0_m, C_TEAL, False),
        ("Start 1 P1", p1_a_m, C_SLATE, False),
        ("Start 1 C1", c1_a_m, C_AMBER, False),
        ("Pass 3–6", p2m_k1, C_NAVY, False),
        ("P3 + Post", tail_k1, C_PLUM, False),
    ]
    k2_segs = [
        ("Stage 0", s0_m, C_TEAL, False),
        ("Start 1 P1", p1_a_m, C_SLATE, False),
        ("Start 1 C1", c1_a_m, C_AMBER, False),
        ("Start 2 P1", p1_b_m, "#769DC0", True),
        ("Start 2 C1", c1_b_m, "#D99B52", True),
        ("Winner Pass 3–6", p2m_k2, C_NAVY, False),
        ("Winner P3 + Post", tail_k2, C_PLUM, False),
    ]

    y_k1, y_k2 = 1.0, 0.0
    bh = 0.44

    left = 0.0
    for lbl, w_m, col, _ in k1_segs:
        ax_d.barh(y_k1, w_m, left=left, height=bh, color=col, edgecolor="#FFFFFF", linewidth=0.8, zorder=4)
        ax_d.text(left + 0.5 * w_m, y_k1, f"{w_m:.1f}m", ha="center", va="center",
                  fontsize=6.5, fontweight="bold", color="#FFFFFF", zorder=6)
        left += w_m
    ax_d.text(left + 0.45, y_k1,
              "16.3 min · 12/20 D2 (60.0%)",
              va="center", ha="left", fontsize=7.45, fontweight="bold", color=C_TEXT, zorder=7)

    left = 0.0
    s2_x0, s2_x1 = None, None
    for lbl, w_m, col, is_s2 in k2_segs:
        if is_s2 and s2_x0 is None:
            s2_x0 = left
        ax_d.barh(
            y_k2, w_m, left=left, height=bh, color=col,
            edgecolor=(C_CORAL if is_s2 else "#FFFFFF"),
            linewidth=(1.25 if is_s2 else 0.8),
            hatch=("//" if is_s2 else None),
            zorder=(5 if is_s2 else 4),
        )
        txt_str = f"+{w_m:.1f}m" if is_s2 else f"{w_m:.1f}m"
        if is_s2:
            ax_d.text(
                left + 0.5 * w_m, y_k2, txt_str, ha="center", va="center",
                fontsize=6.35, fontweight="bold", color="#FFFFFF",
                bbox=dict(boxstyle="round,pad=0.10", fc=(C_SLATE if "P1" in lbl else C_AMBER), ec="none", alpha=0.93),
                zorder=7,
            )
        else:
            ax_d.text(left + 0.5 * w_m, y_k2, txt_str, ha="center", va="center",
                      fontsize=6.5, fontweight="bold", color="#FFFFFF", zorder=6)
        left += w_m
        if is_s2:
            s2_x1 = left

    yb = y_k2 - bh / 2.0 - 0.055
    tick_h = 0.055
    ax_d.plot([s2_x0, s2_x0, s2_x1, s2_x1], [yb + tick_h, yb, yb, yb + tick_h],
              color=C_CORAL, lw=1.15, zorder=8)
    s2_mid = 0.5 * (s2_x0 + s2_x1)
    ax_d.plot([s2_mid, s2_mid], [yb, yb - 0.055], color=C_CORAL, lw=1.15, zorder=8)
    ax_d.text(
        s2_mid + 0.4, yb - 0.075,
        ("第 2 白噪声起点 (复用 Stage 0): 独立 P1 (+2.3m) + Pass 1–2 C1 (+4.3m) = +6.6m"
         if is_zh else
         "2nd white-noise start (shared Stage 0): independent P1 (+2.3m) + Pass 1–2 C1 (+4.3m) = +6.6m"),
        ha="center", va="top", fontsize=6.35, fontweight="bold", color=C_CORAL, zorder=8,
    )
    ax_d.text(
        left + 0.45, y_k2,
        "24.1 min\n19/20 D2 (95.0%)",
        ha="left", va="center", fontsize=7.35, fontweight="bold", color=C_NAVY, zorder=8,
    )

    ax_d.set_yticks([y_k2, y_k1])
    ax_d.set_yticklabels(
        ["双起点\n(K=2)", "单起点\n(K=1)"] if is_zh else ["Two-Start\n(K=2)", "Single-Start\n(K=1)"],
        fontsize=7.8, fontweight="bold",
    )
    ax_d.set_xlim(0, 30.5)
    ax_d.set_ylim(-0.78, 1.50)
    ax_d.set_xlabel("单张 RX 9070 XT 每种子实测墙钟耗时 (分钟, 含 128 次随机化后处理)"
                    if is_zh else
                    "Measured Wall-Clock Time per Seed on Single RX 9070 XT (min, incl. 128-rep FSC)",
                    fontsize=7.6, fontweight="bold", color=C_TEXT)
    _style_ax(ax_d, grid_axis="x")

    leg_handles = [
        mpatches.Patch(color=C_TEAL, label="Stage 0 (52 kDa)"),
        mpatches.Patch(color=C_SLATE, label=("Phase 1 (C1 初模)" if is_zh else "Phase 1 (C1 SGD)")),
        mpatches.Patch(color=C_AMBER, label="Pass 1–2 C1 (6Å)"),
        mpatches.Patch(facecolor="#D99B52", edgecolor=C_CORAL, hatch="//", label=("第 2 起点 (P1+C1, +6.6m)" if is_zh else "2nd Start (P1+C1, +6.6m)")),
        mpatches.Patch(color=C_NAVY, label=("Pass 3–6 主精修" if is_zh else "Pass 3–6 Main")),
        mpatches.Patch(color=C_PLUM, label=("P3 + 后处理" if is_zh else "P3 + Post")),
    ]
    ax_d.legend(
        handles=leg_handles, frameon=False, fontsize=6.25,
        loc="lower center", bbox_to_anchor=(0.48, 1.02),
        ncol=3, columnspacing=0.85, handlelength=1.2, handletextpad=0.35,
    )

    _add_pill(
        ax_bg, fig, b_d[0] + 0.013, b_d[1] + 0.012, b_d[2] - 0.026, 0.036,
        ("净增 +7.7 min (第 2 起点 +6.6m + 7 组救活 D2 精修/后处理 +1.1m) 将盲筛 D2 率从 60.0% 提至 95.0% · 2.43 GiB"
         if is_zh else
         "Net +7.7 min (+6.6m 2nd start + 1.1m rescued D2 refine/FSC) lifts D2 discovery 60.0% → 95.0% · 2.43 GiB VRAM"),
        fc=C_PILL_OK, tc=C_TEAL,
    )

    OUT_TMP.mkdir(parents=True, exist_ok=True)
    out_png = OUT_TMP / f"fig6_v023_10335_20seed_data_{lang}.png"
    fig.savefig(out_png, dpi=280, facecolor=C_BG)
    if lang == "en":
        out_jpg = OUT_TMP / "fig6_v023_10335_20seed_data_en.jpg"
        Image.open(out_png).convert("RGB").save(out_jpg, quality=95, subsampling=0)
    plt.close(fig)
    print(f"[DONE] Saved {out_png} ({out_png.stat().st_size / 1024:.1f} KB)", flush=True)
    return out_png


def main() -> int:
    data = load_20seed_dataset()
    for lang in ("en", "zh"):
        render_dashboard(lang, data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
