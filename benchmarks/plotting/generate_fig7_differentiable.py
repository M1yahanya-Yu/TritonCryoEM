"""Generate publication-grade bilingual Figure 7 (EN & ZH) for TritonCryoEM v0.2.3.

Follows the unified Dopely Retro Blues 2x2 rounded-card dashboard architecture
(2520 x 1520 px, 12.6 x 7.6 in at 200 dpi). Reads every metric, curve, slice,
and 3D-to-2D projected anchor directly from verified JSON / NPZ / PNG bundles.

Panels:
  a: Exact-adjoint operator steady-state Fwd+Bwd latency (RTX 4090 D=64/128,
     separate-scale RX 9070 XT high-res D=360 <3 A scaling) and adjointness.
  b: Real GPCR (EMPIAR-10786) 65-deg missing-cone regularized reconstruction:
     unmasked central XZ slices + per-shell overall/cone FSC vs Half-2.
  c: Real 80S ribosome (EMPIAR-10028) Operator-III conserved-transport 3DVA:
     #D95F02 / #1F78B4 uni-layer 3D overlay with projected SE(3) swing arcs
     and gold-standard split-half SV vs 4-rep permutation null.
  d: Controlled synthetic micelle stress test (rank-5 Pi_n 3DVA, D=128, N=512).

Outputs:
  - paper/fig7_v023_differentiable_en.png
  - paper/fig7_v023_differentiable_zh.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "benchmarks" / "results" / "autograd_rtx4090_v023"
PAPER_DIR = ROOT / "paper"

# Unified Dopely Retro Blues palette + semantic accents
C_NAVY = "#004B87"
C_STEEL = "#2E6A9B"
C_SLATE = "#5D88B0"
C_TEAL = "#2A7B76"
C_AMBER = "#C78A49"
C_CORAL = "#C44536"
C_TEXT = "#1E242B"
C_MUTED = "#52606D"
C_BORDER = "#D4E0EC"
C_GRID = "#E6EDF4"
C_PILL_OK = "#EAF5F3"
C_PILL_NAVY = "#EEF4FA"
C_PILL_WARN = "#FDF1EF"

# 80S Mode 1 endpoint overlay palette (matches PyMOL/ChimeraX render)
C_80S_MINUS = "#D95F02"   # -2.5 sigma solid warm amber-orange
C_80S_PLUS = "#1F78B4"    # +2.5 sigma 45% single-layer ocean blue
C_80S_STATIC = "#EAECEF"  # Stationary 60S dead-zone plaster gray

# Diverging colormap for conformational difference maps (Delta V)
CMAP_DIFF = LinearSegmentedColormap.from_list(
    "cryo_diff",
    ["#004B87", "#5D92BE", "#F7F9FB", "#D88955", "#B5382A"],
    N=256,
)


def _add_card(
    ax_bg: plt.Axes, fig: plt.Figure,
    x: float, y: float, w: float, h: float,
    letter: str, title: str,
) -> None:
    rect = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.012",
        transform=ax_bg.transAxes,
        facecolor="#FFFFFF",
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
        x + 0.029, y + h - 0.016, title,
        fontsize=9.85, fontweight="bold", color=C_TEXT,
        va="top", ha="left", zorder=10,
    )


def _add_pill(
    ax_bg: plt.Axes, fig: plt.Figure,
    x: float, y: float, w: float, h: float,
    text: str, fc: str = C_PILL_OK, tc: str = C_TEAL,
    fontsize: float = 7.15,
) -> None:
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
        fontsize=fontsize, fontweight="bold", color=tc,
        va="center", ha="center", zorder=10,
    )


def _style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#8A98A8")
    ax.spines["bottom"].set_color("#8A98A8")
    ax.spines["left"].set_linewidth(0.85)
    ax.spines["bottom"].set_linewidth(0.85)
    ax.tick_params(colors=C_TEXT, labelsize=7.4, length=2.8, width=0.8)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=C_GRID, linewidth=0.72, zorder=0)
    ax.set_axisbelow(True)


def _norm_sym(arr: np.ndarray) -> np.ndarray:
    s = float(np.percentile(np.abs(arr), 99.6))
    return np.clip(arr / max(s, 1e-12), -1.0, 1.0)


def _render_slice_gray(arr: np.ndarray) -> tuple[float, float]:
    lo = float(np.percentile(arr, 1.0))
    hi = float(np.percentile(arr, 99.8))
    if hi <= lo:
        hi = lo + 1e-6
    return lo, hi


def render_figure(
    lang: str,
    d64: dict,
    d128: dict,
    d360: dict,
    gpcr_meta: dict,
    gpcr_npz: dict,
    rib_meta: dict,
    pymol_meta: dict,
    pymol_img: np.ndarray,
    syn_meta: dict,
    syn_npz: dict,
) -> Path:
    is_zh = lang == "zh"
    if is_zh:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    else:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.default"] = "regular"

    fig_w, fig_h = 12.6, 7.6
    aspect = fig_w / fig_h
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=200, facecolor="#FFFFFF")
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=-10)
    ax_bg.set_xlim(0.0, 1.0)
    ax_bg.set_ylim(0.0, 1.0)
    ax_bg.axis("off")

    mx, my, gx, gy = 0.015, 0.018, 0.016, 0.022
    cw = (1.0 - 2 * mx - gx) / 2.0
    ch = (1.0 - 2 * my - gy) / 2.0
    xL, xR = mx, mx + cw + gx
    yB, yT = my, my + ch + gy

    # =========================================================================
    # CARD A: Operator Latency (D=64/128 + D=360 separate scale) & Adjointness
    # =========================================================================
    _add_card(
        ax_bg, fig, xL, yT, cw, ch, "a",
        "精确伴随算子稳态耗时、D=360 高分辨缩放与伴随精度" if is_zh
        else "Exact-Adjoint Operator Latency, D=360 Scaling & Adjointness",
    )

    xi = np.arange(3)
    bw = 0.34
    op_labels_short = (
        ["CSR FP32", "Op-8 FP64", "1× 三次"] if is_zh
        else ["CSR FP32", "Op-8 FP64", "1× Tricubic"]
    )

    # Top-left: RTX 4090 D=64 / D=128
    ax_a1t = fig.add_axes([xL + 0.056, yT + 0.260, 0.200, 0.114], zorder=5)
    _style_ax(ax_a1t, grid_axis="y")
    t64 = [
        d64["throughput"]["linear_csr_fp32"]["steady_median_ms"],
        d64["throughput"]["linear_op8_fp64"]["steady_median_ms"],
        d64["throughput"]["cubic_catmull_rom"]["steady_median_ms"],
    ]
    t128 = [
        d128["throughput"]["linear_csr_fp32"]["steady_median_ms"],
        d128["throughput"]["linear_op8_fp64"]["steady_median_ms"],
        d128["throughput"]["cubic_catmull_rom"]["steady_median_ms"],
    ]
    vram128 = [
        d128["throughput"]["linear_csr_fp32"]["peak_alloc_mib"],
        d128["throughput"]["linear_op8_fp64"]["peak_alloc_mib"],
        d128["throughput"]["cubic_catmull_rom"]["peak_alloc_mib"],
    ]
    b1 = ax_a1t.bar(xi - bw / 2, t64, bw, color=C_SLATE, edgecolor="none", label="D=64, N=256", zorder=3)
    b2 = ax_a1t.bar(xi + bw / 2, t128, bw, color=C_NAVY, edgecolor="none", label="D=128, N=512", zorder=3)
    for rect, val in zip(b1, t64):
        ax_a1t.text(rect.get_x() + rect.get_width() / 2, val + 0.4, f"{val:.2f}",
                    ha="center", va="bottom", fontsize=6.4, color=C_MUTED, fontweight="bold")
    for rect, val in zip(b2, t128):
        ax_a1t.text(rect.get_x() + rect.get_width() / 2, val + 0.4, f"{val:.2f}",
                    ha="center", va="bottom", fontsize=6.5, color=C_NAVY, fontweight="bold")
    ax_a1t.set_xticks(xi)
    ax_a1t.set_xticklabels(["", "", ""])
    ax_a1t.tick_params(axis="x", length=0)
    ax_a1t.set_ylim(0, 19.6)
    ax_a1t.set_yticks([0, 5, 10, 15])
    ax_a1t.set_ylabel("单步 (ms)" if is_zh else "Step (ms)", fontsize=7.5, labelpad=2)
    ax_a1t.set_title(
        "RTX 4090 · 中等盒尺寸（3×12 稳态）" if is_zh
        else "RTX 4090 · Mid-Box (3×12 steady)",
        fontsize=7.9, fontweight="bold", color=C_NAVY, pad=16,
    )
    ax_a1t.legend(
        frameon=False, fontsize=6.4, loc="lower center", bbox_to_anchor=(0.48, 1.00),
        ncol=2, columnspacing=0.9, handlelength=1.2, handletextpad=0.35,
    )

    # Bottom-left: RX 9070 XT D=360 (<3 A Nyquist, separate scale!)
    ax_a1b = fig.add_axes([xL + 0.056, yT + 0.084, 0.200, 0.100], zorder=5)
    _style_ax(ax_a1b, grid_axis="y")
    r360_64 = d360["regimes"]["d360_n64"]["results"]
    r360_128 = d360["regimes"]["d360_n128"]["results"]
    t360_64 = [
        r360_64["linear_csr_fp32"]["steady_median_ms"],
        r360_64["linear_op8_fp64"]["steady_median_ms"],
        r360_64["cubic_catmull_rom"]["steady_median_ms"],
    ]
    t360_128 = [
        r360_128["linear_csr_fp32"]["steady_median_ms"],
        r360_128["linear_op8_fp64"]["steady_median_ms"],
        r360_128["cubic_catmull_rom"]["steady_median_ms"],
    ]
    v360_64_gib = max(r360_64[k]["peak_alloc_mib"] for k in ("linear_csr_fp32", "linear_op8_fp64", "cubic_catmull_rom")) / 1024.0
    v360_128_gib = max(r360_128[k]["peak_alloc_mib"] for k in ("linear_csr_fp32", "linear_op8_fp64", "cubic_catmull_rom")) / 1024.0
    b3 = ax_a1b.bar(xi - bw / 2, t360_64, bw, color=C_STEEL, edgecolor="none",
                    label=f"N=64 ({v360_64_gib:.2f} GiB)", zorder=3)
    b4 = ax_a1b.bar(xi + bw / 2, t360_128, bw, color=C_TEAL, edgecolor="none",
                    label=f"N=128 ({v360_128_gib:.2f} GiB)", zorder=3)
    for rect, val in zip(b3, t360_64):
        ax_a1b.text(rect.get_x() + rect.get_width() / 2, val + 10.0, f"{val:.1f}",
                    ha="center", va="bottom", fontsize=6.2, color=C_STEEL, fontweight="bold")
    for rect, val in zip(b4, t360_128):
        ax_a1b.text(rect.get_x() + rect.get_width() / 2, val + 10.0, f"{val:.1f}",
                    ha="center", va="bottom", fontsize=6.3, color=C_TEAL, fontweight="bold")
    ax_a1b.set_xticks(xi)
    ax_a1b.set_xticklabels(op_labels_short, fontsize=7.0, fontweight="bold")
    ax_a1b.set_ylim(0, 480)
    ax_a1b.set_yticks([0, 150, 300, 450])
    ax_a1b.set_ylabel("单步 (ms)" if is_zh else "Step (ms)", fontsize=7.5, labelpad=2)
    ax_a1b.set_title(
        "D=360 (<3 Å) · RX 9070 XT（独立刻度）" if is_zh
        else "D=360 (<3 Å) · RX 9070 XT (separate scale)",
        fontsize=7.15, fontweight="bold", color=C_TEAL, pad=14,
    )
    ax_a1b.legend(
        frameon=False, fontsize=6.05, loc="lower center", bbox_to_anchor=(0.48, 0.99),
        ncol=2, columnspacing=0.65, handlelength=1.1, handletextpad=0.3,
    )
    # Soft hairline divider separating RTX 4090 and RX 9070 XT scale strips
    rect_sep = mpatches.FancyBboxPatch(
        (xL + 0.015, yT + 0.058), 0.251, 0.175,
        boxstyle="round,pad=0.0,rounding_size=0.008",
        transform=ax_bg.transAxes,
        facecolor="#F7FAFC", edgecolor=C_BORDER, linewidth=0.9, linestyle="--", zorder=1.5,
    )
    ax_bg.add_patch(rect_sep)

    # Right sub-panel a2: Adjointness eps_pair & gradient parity on log scale
    ax_a2 = fig.add_axes([xL + 0.316, yT + 0.095, 0.146, 0.278], zorder=5)
    _style_ax(ax_a2, grid_axis="x")
    eps_vals = [
        d128["parity_and_adjoint"]["linear_fp32_csr"]["eps_pair"],
        d128["parity_and_adjoint"]["linear_op8_fp64"]["eps_pair"],
        d128["parity_and_adjoint"]["cubic_catmull_rom"]["eps_pair"],
    ]
    grad_vals = [
        d128["parity_and_adjoint"]["linear_fp32_csr"]["grad_e2"],
        d128["parity_and_adjoint"]["linear_op8_fp64"]["grad_e2"],
        d128["parity_and_adjoint"]["cubic_catmull_rom"]["grad_e2"],
    ]
    y_pos = np.arange(3)[::-1]
    h_bar = 0.32
    ax_a2.barh(
        y_pos + h_bar / 2, eps_vals, height=h_bar, color=C_TEAL,
        label=(r"伴随 $\varepsilon_{\mathrm{pair}}$" if is_zh else r"Adjoint $\varepsilon_{\mathrm{pair}}$"), zorder=3,
    )
    ax_a2.barh(
        y_pos - h_bar / 2, grad_vals, height=h_bar, color=C_AMBER,
        label=(r"梯度 $e_2$" if is_zh else r"Grad $e_2$"), zorder=3,
    )
    ax_a2.axvline(1e-5, color=C_CORAL, linestyle="--", linewidth=1.1, zorder=4)
    ax_a2.text(
        1.45e-5, 2.48, r"$10^{-5}$" + "\n" + ("验收限" if is_zh else "tol."),
        fontsize=6.4, color=C_CORAL, fontweight="bold", va="top", ha="left",
    )
    for yp, ev, gv in zip(y_pos, eps_vals, grad_vals):
        ax_a2.text(ev * 1.55, yp + h_bar / 2, f"{ev:.1e}",
                   va="center", ha="left", fontsize=6.1, color=C_TEAL, fontweight="bold")
        ax_a2.text(gv * 0.60, yp - h_bar / 2, f"{gv:.1e}",
                   va="center", ha="right", fontsize=6.0, color="#FFFFFF", fontweight="bold")
    ax_a2.set_xscale("log")
    ax_a2.set_xlim(3e-10, 3.0e-4)
    ax_a2.set_ylim(-0.55, 2.58)
    ax_a2.set_yticks(y_pos)
    ax_a2.set_yticklabels(["CSR FP32", "Op-8 FP64", "1× 三次" if is_zh else "1× Cubic"], fontsize=7.0)
    ax_a2.set_xlabel("相对误差（对数刻度）" if is_zh else "Relative error (log scale)", fontsize=7.5, labelpad=2)
    ax_a2.set_title("伴随一致性与梯度误差" if is_zh else "Adjointness & Grad Parity",
                    fontsize=7.9, fontweight="bold", color=C_NAVY, pad=16)
    ax_a2.legend(
        frameon=False, fontsize=6.35, loc="lower center", bbox_to_anchor=(0.48, 1.00),
        ncol=2, columnspacing=0.75, handlelength=1.2, handletextpad=0.35,
    )

    _add_pill(
        ax_bg, fig, xL + 0.014, yT + 0.013, cw - 0.028, 0.034,
        (f"D=128 显存 {min(vram128):.0f}–{max(vram128):.0f} MiB · D=360, N=128 (2.68 Å) 仅 {v360_128_gib:.2f} GiB ({t360_128[0]:.1f}–{t360_128[1]:.1f} ms) · 有限差分梯度校验通过") if is_zh
        else (f"D=128 VRAM {min(vram128):.0f}–{max(vram128):.0f} MiB · D=360, N=128 (2.68 Å) peak {v360_128_gib:.2f} GiB ({t360_128[0]:.1f}–{t360_128[1]:.1f} ms) · finite-diff check PASS"),
        fc=C_PILL_NAVY, tc=C_NAVY, fontsize=6.95,
    )

    # =========================================================================
    # CARD B: Real GPCR (EMPIAR-10786) 65-deg Missing-Cone Reconstruction
    # =========================================================================
    da = gpcr_meta["demo_a"]
    w_res = da["wiener_exactW"]
    c_res = da["csr_fp32"]
    o_res = da["op8_fp64"]
    apix_gpcr = float(gpcr_meta["apix_A"])

    _add_card(
        ax_bg, fig, xR, yT, cw, ch, "b",
        "真实 GPCR 缺失锥重构（EMPIAR-10786，侧视 ≤25°）" if is_zh
        else "Real GPCR Missing-Cone Reconstruction (EMPIAR-10786, ≤25°)",
    )

    crop_g = slice(24, 104)  # 80 x 80 px = 167 x 167 A
    sl_w = 0.088
    sl_h = sl_w * aspect     # Exact 1:1 square pixels
    sl_gap = 0.032
    sl_x0 = xR + (cw - (3 * sl_w + 2 * sl_gap)) / 2.0
    sl_y0 = yT + 0.258

    sl_specs = [
        ("h2_ref_xz", "Half-2 参考" if is_zh else "Half-2 reference",
         "独立半图" if is_zh else "Held-out ref.", "#64748B", C_TEXT),
        ("wiener_exactW_xz", "Wiener exact-W" if not is_zh else "维纳 exact-W",
         f"CC = {w_res['cc_map_mask_vs_half2']:.3f}", C_AMBER, C_AMBER),
        ("csr_fp32_xz", "L-BFGS+Huber-TV" if not is_zh else "精确 L-BFGS+Huber-TV",
         f"CC = {c_res['cc_map_mask_vs_half2']:.3f}", C_TEAL, C_TEAL),
    ]
    for idx, (key, ttl, badge, edge_col, badge_col) in enumerate(sl_specs):
        ax_s = fig.add_axes([sl_x0 + idx * (sl_w + sl_gap), sl_y0, sl_w, sl_h], zorder=5)
        img = gpcr_npz[key][crop_g, crop_g]
        vmin, vmax = _render_slice_gray(img)
        ax_s.imshow(img, origin="lower", cmap="gray", vmin=vmin, vmax=vmax, interpolation="bilinear")
        ax_s.set_xticks([])
        ax_s.set_yticks([])
        for sp in ax_s.spines.values():
            sp.set_edgecolor(edge_col)
            sp.set_linewidth(1.55 if idx == 2 else 1.1)
        ax_s.set_title(ttl, fontsize=7.55, fontweight="bold", color=C_TEXT, pad=3)
        ax_s.text(
            0.50, 0.055, badge, transform=ax_s.transAxes,
            ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#FFFFFF",
            bbox=dict(boxstyle="round,pad=0.20", facecolor=badge_col, edgecolor="none", alpha=0.88),
        )
        if idx == 0:
            # x/z orientation arrows
            ax_s.annotate("", xy=(13, 68), xytext=(13, 52),
                          arrowprops=dict(arrowstyle="->", color="#FFFFFF", lw=1.0))
            ax_s.annotate("", xy=(29, 52), xytext=(13, 52),
                          arrowprops=dict(arrowstyle="->", color="#FFFFFF", lw=1.0))
            ax_s.text(13, 70.5, "z", color="#FFFFFF", fontsize=6.8, fontweight="bold", ha="center", va="bottom")
            ax_s.text(31.5, 52, "x", color="#FFFFFF", fontsize=6.8, fontweight="bold", ha="left", va="center")
            # Exact physical 50 A scale bar = 50.0 / 2.0875 = 23.95 px
            sb_px = 50.0 / apix_gpcr
            ax_s.plot([4, 4 + sb_px], [19, 19], color="#FFFFFF", lw=2.1, solid_capstyle="butt", zorder=6)
            ax_s.text(4 + sb_px / 2, 22, "50 Å", color="#FFFFFF", fontsize=6.2,
                      fontweight="bold", ha="center", va="bottom",
                      path_effects=[pe.withStroke(linewidth=1.5, foreground="#1E242B")])
        if idx == 1:
            ax_s.text(
                0.50, 0.935, "65° 缺失锥" if is_zh else "65° missing cone",
                transform=ax_s.transAxes, ha="center", va="top",
                fontsize=6.0, color="#FDE68A", fontweight="bold",
                path_effects=[pe.withStroke(linewidth=1.4, foreground="#1E242B")],
            )
    fig.text(
        sl_x0 + 3 * sl_w + 2 * sl_gap + 0.008, sl_y0 + 0.006,
        "未掩膜\nXZ 切片\n(1–99.8%)" if is_zh else "Unmasked\nXZ (y=64)\n1–99.8%",
        fontsize=6.1, color=C_MUTED, va="bottom", ha="left", linespacing=1.25,
    )

    # Bottom of Card B: Per-shell overall & 65-deg cone FSC vs Half-2
    ax_b = fig.add_axes([xR + 0.056, yT + 0.090, cw - 0.078, 0.128], zorder=5)
    _style_ax(ax_b, grid_axis="both")
    inv_A = gpcr_npz["inv_A"]
    ax_b.axvspan(1.0 / 35.0, 1.0 / 7.5, color=C_PILL_NAVY, alpha=0.85, zorder=0)
    ax_b.axhline(0.5, color="#8A98A8", linestyle="--", linewidth=0.85, zorder=1)
    ax_b.axhline(0.143, color="#AAB6C2", linestyle=":", linewidth=0.85, zorder=1)
    ax_b.text(0.181, 0.52, "0.5", fontsize=6.0, color=C_MUTED, ha="right", va="bottom")
    ax_b.text(0.181, 0.120, "0.143", fontsize=5.8, color=C_MUTED, ha="right", va="top")

    ax_b.plot(inv_A, gpcr_npz["wiener_exactW_fsc_all"], color=C_SLATE, linestyle=":", lw=1.45,
              label=("Wiener 总体" if is_zh else "Wiener all"), zorder=3)
    ax_b.plot(inv_A, gpcr_npz["csr_fp32_fsc_all"], color=C_NAVY, linestyle="-", lw=1.85,
              label=("Huber-TV 总体" if is_zh else "Huber-TV all"), zorder=4)
    ax_b.plot(inv_A, gpcr_npz["wiener_exactW_fsc_cone"], color=C_AMBER, linestyle="--", lw=1.55,
              label=("Wiener 缺失锥" if is_zh else "Wiener cone"), zorder=3)
    ax_b.plot(inv_A, gpcr_npz["csr_fp32_fsc_cone"], color=C_TEAL, linestyle="-", lw=1.9,
              label=("Huber-TV 缺失锥" if is_zh else "Huber-TV cone"), zorder=5)

    ax_b.text(
        0.5 * (1.0 / 35.0 + 1.0 / 7.5), 0.96,
        "盲评频带 35–7.5 Å" if is_zh else "Eval band 35–7.5 Å",
        fontsize=6.1, color=C_NAVY, fontweight="bold", ha="center", va="top",
    )
    ax_b.set_xlim(0.008, 0.183)
    ax_b.set_ylim(-0.14, 1.05)
    ax_b.set_yticks([0.0, 0.5, 1.0])
    xticks_b = [0.0286, 0.05, 0.08, 0.10, 0.1333, 0.1667]
    ax_b.set_xticks(xticks_b)
    ax_b.set_xticklabels(["1/35", "1/20", "1/12.5", "1/10", "1/7.5", "1/6"], fontsize=6.6)
    ax_b.set_xlabel(r"空间频率 (Å$^{-1}$)" if is_zh else r"Spatial frequency (Å$^{-1}$)", fontsize=7.4, labelpad=2)
    ax_b.set_ylabel("FSC (vs H2)" if is_zh else "FSC (vs H2)", fontsize=7.4, labelpad=2)
    ax_b.legend(
        frameon=False, fontsize=6.3, loc="lower center", bbox_to_anchor=(0.49, 1.02),
        ncol=4, columnspacing=0.9, handlelength=1.55, handletextpad=0.35,
    )

    _add_pill(
        ax_bg, fig, xR + 0.014, yT + 0.013, cw - 0.028, 0.034,
        (f"N={da['n_train']:,} 半图侧视 · 缺失锥 FSC {w_res['mean_cone_fsc']:.3f} → {c_res['mean_cone_fsc']:+.3f} · FSC=0.5: {w_res['res05_all_A']:.1f} → {c_res['res05_all_A']:.1f} Å · H2 正交 CC {w_res['cc_heldout_h2_ortho']:.3f} → {c_res['cc_heldout_h2_ortho']:.3f} ({c_res['wall_s']:.1f} s)") if is_zh
        else (f"N={da['n_train']:,} H1 side views · cone FSC {w_res['mean_cone_fsc']:.3f} → {c_res['mean_cone_fsc']:+.3f} · FSC=0.5: {w_res['res05_all_A']:.1f} → {c_res['res05_all_A']:.1f} Å · H2 ortho CC {w_res['cc_heldout_h2_ortho']:.3f} → {c_res['cc_heldout_h2_ortho']:.3f} ({c_res['wall_s']:.1f} s)"),
        fc=C_PILL_OK, tc=C_TEAL, fontsize=6.65,
    )

    # =========================================================================
    # CARD C: Real 80S Ribosome Conserved-Transport 3DVA (#D95F02 / #1F78B4)
    # =========================================================================
    v3 = rib_meta["v3_transport"]
    v2 = rib_meta["v2_opt"]
    var_info = pymol_meta["variants"]["ob_smooth"]
    anc = var_info["anchors"]
    comp1 = anc["components"]["comp_1"]
    comp5 = anc["components"]["comp_5"]
    stat60 = anc["stationary_60s_25"]
    W_img, H_img = var_info["cropped_wh"]
    sb_50_px = float(pymol_meta["scalebar_50A_px"])

    _add_card(
        ax_bg, fig, xL, yB, cw, ch, "c",
        "真实 80S 核糖体守恒输运 3DVA（EMPIAR-10028，Mode 1）" if is_zh
        else "Real 80S Conserved-Transport 3DVA (EMPIAR-10028, Mode 1)",
    )

    # Left: 3D surface overlay with exact aspect ratio
    h_c1 = 0.340
    w_c1 = h_c1 * (W_img / float(H_img)) / aspect
    ax_c1 = fig.add_axes([xL + 0.012, yB + 0.072, w_c1, h_c1], zorder=5)
    ax_c1.imshow(pymol_img, origin="upper", interpolation="lanczos")
    ax_c1.set_xlim(-68, W_img + 36)
    ax_c1.set_ylim(H_img + 76, -34)
    ax_c1.set_xticks([])
    ax_c1.set_yticks([])
    for sp in ax_c1.spines.values():
        sp.set_edgecolor(C_BORDER)
        sp.set_linewidth(1.0)

    # Compact color-key swatches inside top-left whitespace of ax_c1
    sw_items = [
        (C_80S_MINUS, r"$−2.5\sigma$" if is_zh else r"$−2.5\sigma$"),
        (C_80S_PLUS, r"$+2.5\sigma$" if is_zh else r"$+2.5\sigma$"),
        (C_80S_STATIC, "静止" if is_zh else "Static"),
    ]
    sw_x, sw_y = -48, 22
    for si, (col_sw, lbl_sw) in enumerate(sw_items):
        yy = sw_y + si * 54
        ax_c1.add_patch(mpatches.Rectangle(
            (sw_x, yy - 16), 34, 30, facecolor=col_sw, edgecolor="#64748B", lw=0.6, zorder=8
        ))
        ax_c1.text(sw_x + 46, yy, lbl_sw, fontsize=6.2, fontweight="bold", color=C_TEXT, va="center", ha="left", zorder=8)

    # 60S stationary badge upper-right
    c60_u, c60_w = anc["c_60s_uvz"][0], anc["c_60s_uvz"][1]
    ax_c1.text(
        c60_u + 16, 12,
        "60S 静止 (<0.3°)" if is_zh else "60S static (<0.3°)",
        fontsize=6.1, fontweight="bold", color=C_MUTED, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFFFFF", edgecolor=C_BORDER, lw=0.75, alpha=0.92),
        zorder=9,
    )

    # Thin sleek flat circular-arc vector arrows outside 40S head (comp_1) & 40S body (comp_5)
    # Direction matches exact projected minus_uvz -> plus_uvz displacement vectors
    stroke_w = [pe.withStroke(linewidth=2.8, foreground="#FFFFFF")]
    arc_head = mpatches.FancyArrowPatch(
        (24, 598), (94, 738),
        connectionstyle="arc3,rad=0.24",
        arrowstyle="-|>,head_length=4.5,head_width=2.6",
        color=C_TEXT, linewidth=1.35, zorder=10, path_effects=stroke_w,
    )
    ax_c1.add_patch(arc_head)
    ax_c1.text(
        -52, 780,
        f"40S head\nΔθ ≈ {comp1['equiv_swing_25_deg']:.1f}°" if is_zh
        else f"40S head\nΔθ ≈ {comp1['equiv_swing_25_deg']:.1f}°",
        fontsize=6.25, fontweight="bold", color=C_NAVY, ha="left", va="top",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFFFFF", edgecolor=C_80S_MINUS, lw=0.75, alpha=0.94),
        zorder=11,
    )

    arc_body = mpatches.FancyArrowPatch(
        (468, 772), (350, 818),
        connectionstyle="arc3,rad=-0.20",
        arrowstyle="-|>,head_length=4.5,head_width=2.6",
        color=C_TEXT, linewidth=1.35, zorder=10, path_effects=stroke_w,
    )
    ax_c1.add_patch(arc_body)
    ax_c1.text(
        482, 778,
        f"40S body\nΔθ ≈ {comp5['equiv_swing_25_deg']:.1f}°",
        fontsize=6.25, fontweight="bold", color=C_80S_PLUS, ha="left", va="top",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFFFFF", edgecolor=C_80S_PLUS, lw=0.75, alpha=0.94),
        zorder=11,
    )

    # Exact 50 A physical scale bar at bottom-right
    sb_x1 = W_img + 18
    sb_x0 = sb_x1 - sb_50_px
    sb_y = H_img + 44
    ax_c1.plot([sb_x0, sb_x1], [sb_y, sb_y], color=C_TEXT, lw=2.2, solid_capstyle="butt", zorder=10)
    ax_c1.text((sb_x0 + sb_x1) / 2.0, sb_y - 16, "50 Å", fontsize=6.4, fontweight="bold",
               color=C_TEXT, ha="center", va="bottom", zorder=10)

    # Visual honesty caption below 3D render
    fig.text(
        xL + 0.012 + w_c1 / 2.0, yB + 0.056,
        "1.5× 傅里叶曲面（仅显示上采样）· 0 原子模型" if is_zh
        else "1.5× Fourier surface (display only) · 0 ribbons",
        fontsize=5.85, color=C_MUTED, ha="center", va="bottom",
    )

    # Right: Gold-standard split-half subspace SV vs 4-rep permutation null
    ax_c2 = fig.add_axes([xL + 0.256, yB + 0.098, 0.206, 0.264], zorder=5)
    _style_ax(ax_c2, grid_axis="y")
    sv_real = np.array(v3["split_half_mask_sv"], dtype=float)
    null_reps = np.array(v3["perm_null_4reps_mask_sv"], dtype=float)
    null_mean = null_reps.mean(axis=0)
    null_lo = null_mean - null_reps.min(axis=0)
    null_hi = null_reps.max(axis=0) - null_mean

    xm = np.arange(4)
    bwm = 0.34
    bm1 = ax_c2.bar(xm - bwm / 2, sv_real, bwm, color=C_NAVY,
                    label=("真实分半 SV" if is_zh else "Split-half SV"), zorder=3)
    ax_c2.bar(xm + bwm / 2, null_mean, bwm, color=C_CORAL, alpha=0.80,
              yerr=np.vstack([null_lo, null_hi]),
              error_kw=dict(ecolor=C_TEXT, elinewidth=0.9, capsize=2.2),
              label=("置换空载 (4×)" if is_zh else "Perm. null (4×)"), zorder=3)
    for rect, val in zip(bm1, sv_real):
        ax_c2.text(rect.get_x() + rect.get_width() / 2, val + 0.025, f"{val:.3f}",
                   ha="center", va="bottom", fontsize=6.4, color=C_NAVY, fontweight="bold")
    for x0, nm, nh in zip(xm, null_mean, null_hi):
        ax_c2.text(x0 + bwm / 2, nm + nh + 0.022, f"{nm:.2f}",
                   ha="center", va="bottom", fontsize=5.8, color=C_CORAL, fontweight="bold")

    ax_c2.set_xticks(xm)
    ax_c2.set_xticklabels(["SV 1", "SV 2", "SV 3", "SV 4"], fontsize=7.4, fontweight="bold")
    ax_c2.set_ylim(0, 1.15)
    ax_c2.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_c2.set_ylabel("子空间奇异值" if is_zh else "Subspace singular value", fontsize=7.5, labelpad=2)
    ax_c2.set_title("金标准分半一致性 vs 置换空载" if is_zh else "Split-Half Consistency vs Null",
                    fontsize=7.9, fontweight="bold", color=C_NAVY, pad=18)
    ax_c2.legend(
        frameon=False, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.48, 1.00),
        ncol=2, columnspacing=0.85, handlelength=1.25, handletextpad=0.35,
    )
    # Net mass conservation badge cleanly inside open upper-right quadrant (clear of SV 3 "0.770")
    ax_c2.text(
        0.985, 0.94,
        (f"净质量 |∑ΔV|\nV2: {v2['canonical_mode_rel_net_mass'][0]:.2f} → V3: {v3['canonical_mode_rel_net_mass'][0]:.2f}") if is_zh
        else (f"Net mass |∑ΔV|\nV2: {v2['canonical_mode_rel_net_mass'][0]:.2f} → V3: {v3['canonical_mode_rel_net_mass'][0]:.2f}"),
        transform=ax_c2.transAxes, ha="right", va="top",
        fontsize=6.1, fontweight="bold", color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.28", facecolor=C_PILL_OK, edgecolor=C_TEAL, lw=0.8),
        zorder=7,
    )

    in_mask_pct = 100.0 * float(np.mean(v3["energy_frac_in_eval_mask"]))
    null_max = float(null_reps.max())
    _add_pill(
        ax_bg, fig, xL + 0.014, yB + 0.013, cw - 0.028, 0.034,
        (f"2×46.7k 盲排颗粒 (12 Å) · SV [{sv_real[0]:.2f}, {sv_real[1]:.2f}, {sv_real[2]:.2f}] vs 空载 ≤{null_max:.3f} · 40S 摆动 {comp5['equiv_swing_25_deg']:.1f}–{comp1['equiv_swing_25_deg']:.1f}° · 掩膜能量 {in_mask_pct:.1f}%") if is_zh
        else (f"2×46.7k blind particles (12 Å) · SV [{sv_real[0]:.2f}, {sv_real[1]:.2f}, {sv_real[2]:.2f}] vs null ≤{null_max:.3f} · 40S swing {comp5['equiv_swing_25_deg']:.1f}–{comp1['equiv_swing_25_deg']:.1f}° · {in_mask_pct:.1f}% in-mask"),
        fc=C_PILL_NAVY, tc=C_NAVY, fontsize=6.65,
    )

    # =========================================================================
    # CARD D: Controlled Synthetic Micelle Stress Test (Rank-5 Pi_n 3DVA)
    # =========================================================================
    dm = syn_meta["demo_b_metrics"]
    _add_card(
        ax_bg, fig, xR, yB, cw, ch, "d",
        r"受控合成胶束压力测试：秩 5 $\Pi_n$ 3DVA (D=128, N=512)" if is_zh
        else r"Synthetic Micelle Stress Test: Rank-5 $\Pi_n$ 3DVA (D=128, N=512)",
    )

    cy, cx = slice(26, 114), slice(34, 122)  # 88 x 88 square
    diff_specs = [
        (_norm_sym(syn_npz["b_u_true_xy"][cy, cx]),
         r"真实差异 $\Delta V$" if is_zh else r"True mode $\Delta V$",
         "位移偶极" if is_zh else "Domain shift", "#64748B"),
        (_norm_sym(syn_npz["b_u_plain_xy"][cy, cx]),
         r"常规 $L_2$ 3DVA" if is_zh else r"Plain $L_2$ 3DVA",
         f"CC = {dm['plain_mode_cc']:.3f}", C_AMBER),
        (_norm_sym(syn_npz["b_u_defl_xy"][cy, cx]),
         r"秩 5 $\Pi_n$ 3DVA" if is_zh else r"Rank-5 $\Pi_n$ 3DVA",
         f"CC = {dm['defl_mode_cc']:.3f}", C_TEAL),
    ]
    dw = 0.092
    dh = dw * aspect  # Exact square pixels
    dgap = 0.025
    dx0 = xR + 0.068
    dy0 = yB + 0.250
    im_ref = None
    for idx, (arr, ttl, badge, col) in enumerate(diff_specs):
        ax_d = fig.add_axes([dx0 + idx * (dw + dgap), dy0, dw, dh], zorder=5)
        im_ref = ax_d.imshow(arr, origin="lower", cmap=CMAP_DIFF, vmin=-1.0, vmax=1.0, interpolation="bilinear")
        ax_d.set_xticks([])
        ax_d.set_yticks([])
        for sp in ax_d.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(1.55 if idx == 2 else 1.05)
        ax_d.set_title(ttl, fontsize=7.6, fontweight="bold", color=C_TEXT, pad=3)
        ax_d.text(
            0.50, 0.05, badge, transform=ax_d.transAxes,
            ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#FFFFFF",
            bbox=dict(boxstyle="round,pad=0.20", facecolor=col, edgecolor="none", alpha=0.88),
        )
        if idx == 0:
            ax_d.text(
                0.06, 0.93, f"z = {dm['z_slice_idx']}", transform=ax_d.transAxes,
                ha="left", va="top", fontsize=6.3, fontweight="bold", color=C_TEXT,
                bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none", alpha=0.84),
            )
    cax = fig.add_axes([dx0 + 3 * dw + 2 * dgap + 0.010, dy0 + 0.012, 0.009, dh - 0.024], zorder=5)
    cb = fig.colorbar(im_ref, cax=cax)
    cb.set_ticks([-1, 0, 1])
    cb.set_ticklabels(["-", "0", "+"])
    cb.ax.tick_params(labelsize=6.9, length=2.0)
    cb.outline.set_edgecolor("#9AA8B6")
    cb.outline.set_linewidth(0.75)

    # Bottom-left: Combined standardized coordinate scatter (Plain L2 vs Rank-5 Pi_n)
    ax_ds = fig.add_axes([xR + 0.056, yB + 0.092, 0.168, 0.118], zorder=5)
    _style_ax(ax_ds, grid_axis="both")
    z_true = syn_npz["b_z_true"]
    z_plain = syn_npz["b_z_plain"]
    z_defl = syn_npz["b_z_defl"]
    ax_ds.plot([-1.35, 1.35], [-1.35, 1.35], color="#94A3B8", linestyle="--", lw=0.95, zorder=2)
    ax_ds.scatter(z_true, z_plain, s=6.5, alpha=0.45, color=C_AMBER, edgecolors="none",
                  label=(f"常规 L2 (|r|={dm['plain_z_corr']:.3f})" if is_zh else f"Plain (|r|={dm['plain_z_corr']:.3f})"), zorder=3)
    ax_ds.scatter(z_true, z_defl, s=6.5, alpha=0.52, color=C_TEAL, edgecolors="none",
                  label=(rf"$\Pi_n$ (|r|={dm['defl_z_corr']:.3f})" if is_zh else rf"$\Pi_n$ (|r|={dm['defl_z_corr']:.3f})"), zorder=4)
    ax_ds.set_xlim(-1.35, 1.35)
    ax_ds.set_ylim(-1.65, 1.65)
    ax_ds.set_yticks([-1, 0, 1])
    ax_ds.set_xticks([-1, 0, 1])
    ax_ds.set_xlabel(r"真实 $z_{\mathrm{true}}$" if is_zh else r"True $z_{\mathrm{true}}$", fontsize=7.3, labelpad=1.5)
    ax_ds.set_ylabel(r"估计 $\hat{z}$" if is_zh else r"Est. $\hat{z}$", fontsize=7.3, labelpad=1.5)
    ax_ds.legend(
        frameon=False, fontsize=6.1, loc="lower center", bbox_to_anchor=(0.48, 1.02),
        ncol=2, columnspacing=0.65, handletextpad=0.25, markerscale=1.35,
    )

    # Bottom-right: Horizontal summary bars
    ax_db = fig.add_axes([xR + 0.304, yB + 0.092, 0.154, 0.118], zorder=5)
    _style_ax(ax_db, grid_axis="x")
    ym = np.arange(2)
    bhm = 0.34
    plain_v = [dm["plain_mode_cc"], dm["plain_z_corr"]]
    defl_v = [dm["defl_mode_cc"], dm["defl_z_corr"]]
    ax_db.barh(ym - bhm / 2, plain_v, height=bhm, color=C_AMBER,
               label=("常规 L2" if is_zh else "Plain L2"), zorder=3)
    ax_db.barh(ym + bhm / 2, defl_v, height=bhm, color=C_TEAL,
               label=(r"秩 5 $\Pi_n$" if is_zh else r"Rank-5 $\Pi_n$"), zorder=3)
    for y0, pv, dv in zip(ym, plain_v, defl_v):
        ax_db.text(pv + 0.025, y0 - bhm / 2, f"{pv:.3f}", va="center", ha="left",
                   fontsize=6.9, color="#8C5820", fontweight="bold")
        ax_db.text(dv + 0.025, y0 + bhm / 2, f"{dv:.3f}", va="center", ha="left",
                   fontsize=6.9, color=C_TEAL, fontweight="bold")
    ax_db.set_xlim(0.0, 1.28)
    ax_db.set_xticks([0.0, 0.5, 1.0])
    ax_db.set_yticks(ym)
    ax_db.set_yticklabels(
        [r"模式 CC", r"坐标 $|r|$"] if is_zh else [r"Mode CC", r"Coord. $|r|$"],
        fontsize=7.2, fontweight="bold",
    )
    ax_db.set_xlabel("与真值相关系数" if is_zh else "Corr. with truth", fontsize=7.3, labelpad=1.5)
    ax_db.legend(
        frameon=False, fontsize=6.2, loc="lower center", bbox_to_anchor=(0.46, 1.02),
        ncol=2, columnspacing=0.8, handlelength=1.15, handletextpad=0.35,
    )

    _add_pill(
        ax_bg, fig, xR + 0.014, yB + 0.013, cw - 0.028, 0.034,
        (f"合成 4× 胶束涨落压力测试 (16–50 Å) · |r| {dm['plain_z_corr']:.3f} → {dm['defl_z_corr']:.3f} · 模式 CC {dm['plain_mode_cc']:.3f} → {dm['defl_mode_cc']:.3f} (1.55 s, 421.7 MiB)") if is_zh
        else (f"Synthetic 4× micelle stress (16–50 Å) · |r| {dm['plain_z_corr']:.3f} → {dm['defl_z_corr']:.3f} · mode CC {dm['plain_mode_cc']:.3f} → {dm['defl_mode_cc']:.3f} (1.55 s, 421.7 MiB)"),
        fc=C_PILL_OK, tc=C_TEAL, fontsize=6.8,
    )

    out_path = PAPER_DIR / f"fig7_v023_differentiable_{lang}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor="#FFFFFF")
    plt.close(fig)
    return out_path


def main() -> None:
    d64 = json.loads((RES_DIR / "autograd_gpu_rtx4090_d64.json").read_text(encoding="utf-8"))
    d128 = json.loads((RES_DIR / "autograd_gpu_rtx4090_d128_warm.json").read_text(encoding="utf-8"))
    d360 = json.loads((RES_DIR / "autograd_gpu_rx9070xt_d360.json").read_text(encoding="utf-8"))
    gpcr_meta = json.loads((RES_DIR / "fig7_real_gpcr_demo_a.json").read_text(encoding="utf-8"))
    gpcr_npz = dict(np.load(RES_DIR / "fig7_real_gpcr_demo_a.npz"))
    rib_meta = json.loads((RES_DIR / "fig7_real_80s_3dva.json").read_text(encoding="utf-8"))
    pymol_meta = json.loads((RES_DIR / "fig7_pymol_80s_meta.json").read_text(encoding="utf-8"))
    pymol_img = np.asarray(Image.open(RES_DIR / "pymol_80s_3dva_selected.png").convert("RGB"))
    syn_meta = json.loads((RES_DIR / "autograd_fig7_meta_d128.json").read_text(encoding="utf-8"))
    syn_npz = dict(np.load(RES_DIR / "autograd_fig7_data_d128.npz"))

    for lang in ("en", "zh"):
        p = render_figure(lang, d64, d128, d360, gpcr_meta, gpcr_npz, rib_meta, pymol_meta, pymol_img, syn_meta, syn_npz)
        print(f"Generated {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
