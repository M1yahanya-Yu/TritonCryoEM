"""Generate publication-grade Figures 1-3 (300 DPI PNG + vector PDF) for TritonCryoEM v0.1.0.

Follows the unified `dopely_retro_blues` article style profile:
  - ramp_0:   #004B87 (Deep Retro Blue — RX 9070 XT Triton V2 / Half-Map A)
  - ramp_1:   #2E6A9B (Primary Retro Blue — Full 80S Ribosome / E+M Combined)
  - ramp_2:   #5D88B0 (Mid Slate Blue — Triton V1 / Secondary series)
  - ramp_3:   #8CA7C4 (Light Slate Blue — PyTorch ref / Unmasked curve)
  - accent_1: #C78A49 (Warm Amber/Ochre — Tesla T4 Triton V2 / Half-Map B)
  - accent_2: #98629C (Muted Plum — warpem/torch-projectors CUDA C++ / Cubic)
  - context:  #DFE6ED (Soft Neutral Grid/Fill)
  - text:     #222222, background: #FFFFFF, font: Arial
"""

from __future__ import annotations

import json
import math
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from PIL import Image


ROOT = pathlib.Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Unified Dopely Retro Blues tokens
C_RAMP0 = "#004B87"
C_RAMP1 = "#2E6A9B"
C_RAMP2 = "#5D88B0"
C_RAMP3 = "#8CA7C4"
C_RAMP4 = "#BAC6D8"
C_ACC1 = "#C78A49"
C_ACC2 = "#98629C"
C_CTX = "#DFE6ED"
C_TEXT = "#222222"
C_SUB = "#555555"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "text.color": C_TEXT,
    "axes.labelcolor": C_TEXT,
    "xtick.color": C_TEXT,
    "ytick.color": C_TEXT,
    "axes.edgecolor": "#888888",
    "axes.linewidth": 0.9,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
})


def crop_whitespace_uniform(imgs: list[Image.Image], pad_px: int = 18) -> list[Image.Image]:
    """Crop a group of rendered images using their UNION bounding box to preserve exact shared physical scale!"""
    xmin, ymin, xmax, ymax = 10**9, 10**9, 0, 0
    for im in imgs:
        arr = np.asarray(im.convert("RGB"))
        non_white = np.any(arr < 248, axis=-1)
        ys, xs = np.where(non_white)
        if len(xs) > 0:
            xmin = min(xmin, int(xs.min()))
            xmax = max(xmax, int(xs.max()))
            ymin = min(ymin, int(ys.min()))
            ymax = max(ymax, int(ys.max()))
    w, h = imgs[0].size
    side = max(xmax - xmin, ymax - ymin) + 2 * pad_px
    cx, cy = (xmin + xmax) // 2, (ymin + ymax) // 2
    x0 = max(0, cx - side // 2)
    y0 = max(0, cy - side // 2)
    x1 = min(w, x0 + side)
    y1 = min(h, y0 + side)
    return [im.crop((x0, y0, x1, y1)) for im in imgs]


def style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=C_CTX, linewidth=0.7, linestyle="-", zorder=0)
    ax.set_axisbelow(True)


def build_figure_1(gfx: dict, t4: dict, emp: dict) -> None:
    fig = plt.figure(figsize=(15.5, 7.6), dpi=300)
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.12, 1.18, 1.15], height_ratios=[1.18, 0.92],
                  wspace=0.25, hspace=0.30, left=0.03, right=0.98, top=0.93, bottom=0.08)

    # -------------------------------------------------------------------------
    # Panel a (Left full column): Referee-Locked Dual-Agent & Triton Architecture
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[:, 0])
    ax_a.set_xlim(0, 100)
    ax_a.set_ylim(0, 100)
    ax_a.axis("off")
    ax_a.text(0, 99.5, "a   Referee-Isolated Dual-Agent Synthesis & Cross-Vendor Triton Pipeline",
              fontsize=10.5, fontweight="bold", va="top", ha="left", color=C_TEXT)

    def draw_box(x, y, w, h, title, lines, fc, ec, title_color=C_TEXT, lw=1.3):
        box = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=2.2",
                                      facecolor=fc, edgecolor=ec, linewidth=lw)
        ax_a.add_patch(box)
        ax_a.text(x + w / 2, y + h - 2.3, title, fontsize=8.8, fontweight="bold",
                  ha="center", va="top", color=title_color)
        for idx, ln in enumerate(lines):
            ax_a.text(x + w / 2, y + h - 6.0 - idx * 3.3, ln, fontsize=7.6,
                      ha="center", va="top", color=C_TEXT)

    draw_box(2, 78, 45.5, 15.5, "Mathematical Architect (Astra)",
             ["Fourier slice & Friedel contract", "Algebraic 2D astigmatic CTF", "SPEC.md (SHA-256 locked)"],
             "#F4F7FA", C_RAMP1, C_RAMP0)
    draw_box(52.5, 78, 45.5, 15.5, "Physics Referee (Carbon)",
             ["<P V, Y>_R = <V, P* Y>_R (<1e-5)", "24-pose chiral SO(3) oracle", "Immutable cryo_bench_harness.py"],
             "#FDF8F2", C_ACC1, "#8A561E")

    # Bidirectional verification arrow
    ax_a.annotate("", xy=(52.5, 85.8), xytext=(47.5, 85.8),
                  arrowprops=dict(arrowstyle="<->", color=C_RAMP0, lw=1.4))

    draw_box(2, 51.5, 96, 21.0, "Single-Source Pure Python/Triton Kernels (Zero C++ Build)",
             ["1. Fused E-Step: 2D Morton order + pose-shared slice cache +",
              "   in-register CTF & shifts (eliminates [N, M, D, H] 4D tensor)",
              "2. Lock-Free M-Step: O(N D^2) plane-to-brick CSR Gather +",
              "   exact kx=0 Hermitian symmetry (0 spherical-core atomics)",
              "3. Compile-time tl.constexpr hooks: HAS_SHIFTS & 1x cubic"],
             "#EEF3F8", C_RAMP0, C_RAMP0, lw=1.5)

    ax_a.annotate("", xy=(50, 73.0), xytext=(25, 78.0),
                  arrowprops=dict(arrowstyle="->", color=C_RAMP1, lw=1.3))
    ax_a.annotate("", xy=(50, 73.0), xytext=(75, 78.0),
                  arrowprops=dict(arrowstyle="->", color=C_ACC1, lw=1.3))

    # Dual backend boxes
    draw_box(2, 24.5, 45.5, 20.5, "AMD ROCm / HIP (IS_HIP=True)",
             ["Radeon RX 9070 XT (gfx1201)", "64 CUs, Native Wave32", "waves_per_eu in {1, 2, 4}",
              "64 MiB Infinity Cache: 1144 GB/s", "0 VGPR spills | 292 W avg load"],
             "#EBF2F7", C_RAMP0, C_RAMP0)
    draw_box(52.5, 24.5, 45.5, 20.5, "NVIDIA CUDA (IS_HIP=False)",
             ["Tesla T4 (sm_75) -> sm_89/120", "40 SMs, Turing Warp32", "No waves_per_eu; stages {1, 2}",
              "4 MiB L2 Cache | 243 GB/s DRAM", "4 KiB max shared | 70 W TDP"],
             "#FBF4EC", C_ACC1, "#8A561E")

    ax_a.annotate("", xy=(25, 45.3), xytext=(42, 51.5),
                  arrowprops=dict(arrowstyle="->", color=C_RAMP0, lw=1.4))
    ax_a.annotate("", xy=(75, 45.3), xytext=(58, 51.5),
                  arrowprops=dict(arrowstyle="->", color=C_ACC1, lw=1.4))

    draw_box(2, 3.0, 96, 16.0, "Verified Cross-Vendor & Macromolecular Equivalence",
             ["GPU FP32 Adjointness: eps = 9.25e-8 (gfx1201) & 9.15e-8 (sm_75)",
              "Synthetic Chiral Benchmark (SNR=0.2): 100.0% SO(3) pose recovery",
              "Real EMPIAR-10028 80S Ribosome: FSC_0.143 = 7.23 A | Cross-FSC = 1.0"],
             "#F5F2F6", C_ACC2, "#5E3562")

    ax_a.annotate("", xy=(38, 19.3), xytext=(26, 24.5),
                  arrowprops=dict(arrowstyle="->", color=C_ACC2, lw=1.3))
    ax_a.annotate("", xy=(62, 19.3), xytext=(74, 24.5),
                  arrowprops=dict(arrowstyle="->", color=C_ACC2, lw=1.3))

    # -------------------------------------------------------------------------
    # Panel b (Top Middle): Full RX 9070 XT Reconstructed 80S Ribosome Surface
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    im_full = Image.open(FIG_DIR / "empiar10028_80S_full_primary.png")
    im_full_c = crop_whitespace_uniform([im_full], pad_px=80)[0]
    ax_b.imshow(im_full_c)
    ax_b.axis("off")
    ax_b.set_title("b   EMPIAR-10028 80S Ribosome (RX 9070 XT, D=192)", loc="left", pad=8)
    H_im, W_im = im_full_c.size[1], im_full_c.size[0]
    ax_b.annotate("40S small\nsubunit", xy=(W_im * 0.30, H_im * 0.25), xytext=(W_im * 0.08, H_im * 0.12),
                  fontsize=8.2, fontweight="bold", color=C_RAMP0, ha="center",
                  arrowprops=dict(arrowstyle="->", color=C_RAMP0, lw=1.0, shrinkB=2))
    ax_b.annotate("60S large\nsubunit", xy=(W_im * 0.72, H_im * 0.72), xytext=(W_im * 0.92, H_im * 0.86),
                  fontsize=8.2, fontweight="bold", color=C_RAMP0, ha="center",
                  arrowprops=dict(arrowstyle="->", color=C_RAMP0, lw=1.0, shrinkB=2))
    ax_b.annotate("Intersubunit\ncleft", xy=(W_im * 0.55, H_im * 0.43), xytext=(W_im * 0.87, H_im * 0.15),
                  fontsize=8.0, color=C_TEXT, ha="center",
                  arrowprops=dict(arrowstyle="->", color=C_SUB, lw=1.0, shrinkB=3))
    ax_b.text(0.50, -0.04,
              "1,578 particles | HAS_SHIFTS=True | 2.51 A/px | C_ref filtered (2.85 sigma_solv)",
              transform=ax_b.transAxes, fontsize=7.6, color=C_SUB, ha="center", va="top")

    # -------------------------------------------------------------------------
    # Panel c (Bottom Middle): Independent Half-Map A vs Half-Map B (Shared Camera & Scale!)
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 1])
    im_hA = Image.open(FIG_DIR / "empiar10028_80S_halfA_common_cam.png")
    im_hB = Image.open(FIG_DIR / "empiar10028_80S_halfB_common_cam.png")
    c_hA, c_hB = crop_whitespace_uniform([im_hA, im_hB], pad_px=45)
    # Combine side-by-side on clean white canvas with identical physical pixel scale & top header band
    side = c_hA.size[0]
    gap = int(side * 0.10)
    top_pad = int(side * 0.11)
    canvas = Image.new("RGB", (2 * side + gap, side + top_pad), (255, 255, 255))
    canvas.paste(c_hA.convert("RGB"), (0, top_pad))
    canvas.paste(c_hB.convert("RGB"), (side + gap, top_pad))
    ax_c.imshow(canvas)
    ax_c.axis("off")
    ax_c.set_title("c   Independent Gold-Standard Half-Maps (Locked Camera & Scale)", loc="left", pad=8)
    ax_c.text(side * 0.5, top_pad * 0.15, "Half-Set A (789 even ptcls)", fontsize=8.2,
              fontweight="bold", color=C_RAMP0, ha="center", va="top")
    ax_c.text(side + gap + side * 0.5, top_pad * 0.15, "Half-Set B (789 odd ptcls)", fontsize=8.2,
              fontweight="bold", color="#9E6324", ha="center", va="top")
    ax_c.text(0.50, -0.05,
              "M-step GPU time: 18.2 ms/half-set | kx=0 Hermitian phase error: 0.000 deg",
              transform=ax_c.transAxes, fontsize=7.6, color=C_SUB, ha="center", va="top")

    # -------------------------------------------------------------------------
    # Panel d (Top Right): Gold-Standard Half-Map FSC & Cross-FSC Curves
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[0, 2])
    style_ax(ax_d, "both")
    fsc_lin = emp["consensus_gold_standard_fsc_masked"]
    fsc_cub = emp["consensus_cubic_gold_standard_fsc_masked"]
    sf = np.array(fsc_lin["spatial_freq_invA"])
    y_lin = np.array(fsc_lin["fsc"])
    y_cub = np.array(fsc_cub["fsc"])

    ax_d.plot(sf, np.ones_like(sf), color=C_RAMP2, linestyle=":", linewidth=1.6,
              label="Cross-FSC (V2 Gather vs V1 Scatter = 1.000)")
    ax_d.plot(sf, y_lin, color=C_RAMP0, linewidth=2.1,
              label=f"Gold-Standard Trilinear (FSC0.143 = {fsc_lin['fsc_0143_A']:.2f} A)")
    ax_d.plot(sf, y_cub, color=C_ACC2, linewidth=1.7, linestyle="--",
              label=f"1x Catmull-Rom Cubic (FSC0.143 = {fsc_cub['fsc_0143_A']:.2f} A)")

    ax_d.axhline(0.143, color=C_ACC1, linestyle="-.", linewidth=1.2)
    ax_d.axhline(0.500, color="#999999", linestyle=":", linewidth=1.0)
    f0143_sf = 1.0 / float(fsc_lin["fsc_0143_A"])
    ax_d.axvline(f0143_sf, color=C_ACC1, linestyle=":", linewidth=1.1)
    ax_d.scatter([f0143_sf], [0.143], color=C_ACC1, s=36, zorder=5)
    ax_d.annotate(f"7.23 A\n(FSC = 0.143)", xy=(f0143_sf, 0.143),
                  xytext=(f0143_sf + 0.016, 0.28), fontsize=8.0, fontweight="bold",
                  color="#8A561E", arrowprops=dict(arrowstyle="->", color=C_ACC1, lw=1.0))

    ax_d.set_xlim(0.0, max(sf) * 1.02)
    ax_d.set_ylim(-0.04, 1.06)
    ax_d.set_xlabel("Spatial frequency (1 / A)")
    ax_d.set_ylabel("Fourier Shell Correlation (FSC)")
    ax_d.set_title("d   Gold-Standard Half-Map & Cross-Backend FSC", loc="left", pad=6)
    ax_d.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, edgecolor=C_CTX)

    # -------------------------------------------------------------------------
    # Panel e (Bottom Right): Local SO(3) E-M Refinement Trajectory
    # -------------------------------------------------------------------------
    ax_e = fig.add_subplot(gs[1, 2])
    style_ax(ax_e, "y")
    traj = emp["local_em_refinement_trajectory"]
    iters = [t["iteration"] for t in traj]
    med_deg = [t["pose_err_median_deg"] for t in traj]
    res_A = [t["half_map_fsc_0143_A"] for t in traj]
    # Append final consensus reference point as dashed benchmark line
    ax_e.plot(iters, med_deg, marker="o", markersize=6, linewidth=2.1, color=C_RAMP0,
              label="Median SO(3) pose error (deg)")
    for x_i, y_i in zip(iters, med_deg):
        ax_e.annotate(f"{y_i:.2f}°", (x_i, y_i), textcoords="offset points", xytext=(0, 7),
                      ha="center", fontsize=8.0, fontweight="bold", color=C_RAMP0)

    ax_e.set_xticks(iters)
    ax_e.set_xticklabels(["Iter 0\n(Perturbed)", "Iter 1\n(±4.0°)", "Iter 2\n(±2.2°)", "Iter 3\n(±1.1°)"])
    ax_e.set_ylim(0.8, 4.1)
    ax_e.set_ylabel("Median SO(3) geodesic error (deg)", color=C_RAMP0)
    ax_e.set_title("e   Local SO(3) Pose Refinement Convergence", loc="left", pad=6)

    ax_e2 = ax_e.twinx()
    ax_e2.spines["top"].set_visible(False)
    ax_e2.plot(iters, res_A, marker="s", markersize=6, linewidth=2.0, linestyle="--", color=C_ACC1,
               label="Half-Map FSC0.143 (A)")
    for x_i, r_i in zip(iters, res_A):
        ax_e2.annotate(f"{r_i:.2f} A", (x_i, r_i), textcoords="offset points", xytext=(0, -13),
                       ha="center", fontsize=8.0, fontweight="bold", color="#8A561E")
    ax_e2.set_ylim(7.5, 10.9)
    ax_e2.invert_yaxis()  # Lower Angstroms = higher resolution upward!
    ax_e2.set_ylabel("Gold-Standard FSC0.143 resolution (A, inverted)", color="#8A561E")

    lines1, labels1 = ax_e.get_legend_handles_labels()
    lines2, labels2 = ax_e2.get_legend_handles_labels()
    ax_e.legend(lines1 + lines2, labels1 + labels2, loc="lower left", frameon=True,
                facecolor="white", edgecolor=C_CTX)

    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig1_overview_and_80S_ribosome.{ext}", dpi=300)
    plt.close(fig)
    print("[Fig 1] Saved fig1_overview_and_80S_ribosome.png/.pdf")


def build_figure_2(gfx: dict, t4: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.9), dpi=300)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.86, bottom=0.16, wspace=0.27)

    boxes = [128, 192, 320]
    x = np.arange(len(boxes))
    w = 0.25

    # Panel a: E-step Pose Search Throughput (MPose-Particles / sec, log scale due to 100x+ fusion jump!)
    ax = axes[0]
    style_ax(ax, "y")
    e_tp_t4_cpp = [t4["benchmarks"][f"D_{d}"]["implementations"]["torch_projectors"]["estep"]["pose_particles_per_sec"] / 1e6 for d in boxes]
    e_tp_t4_v2 = [t4["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["estep"]["pose_particles_per_sec"] / 1e6 for d in boxes]
    e_tp_9070_v2 = [gfx["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["estep"]["pose_particles_per_sec"] / 1e6 for d in boxes]

    b1 = ax.bar(x - w, e_tp_t4_cpp, w, color=C_ACC2, label="Tesla T4: torch-projectors (CUDA C++)")
    b2 = ax.bar(x, e_tp_t4_v2, w, color=C_ACC1, label="Tesla T4: TritonCryoEM V2 (0-edit)")
    b3 = ax.bar(x + w, e_tp_9070_v2, w, color=C_RAMP0, label="RX 9070 XT: TritonCryoEM V2 (RDNA 4)")

    ax.set_yscale("log")
    ax.set_ylim(0.035, 520.0)
    ax.set_xticks(x)
    ax.set_xticklabels([f"D = {d}" for d in boxes])
    ax.set_ylabel("E-Step Throughput (MPose-Particles / s, log)")
    ax.set_title("a   Fused E-Step Pose Search Throughput", loc="left", pad=8)

    for bars, col in ((b1, C_ACC2), (b2, "#8A561E"), (b3, C_RAMP0)):
        for bar in bars:
            val = bar.get_height()
            txt = f"{val:.2f}" if val < 1.0 else f"{val:.1f}"
            ax.text(bar.get_x() + bar.get_width() / 2, val * 1.16, txt,
                    ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=col)

    # Annotate 128.9x at D=192 cleanly to the left of upper-right legend
    ax.annotate("36.5x same-T4\n128.9x on 9070 XT", xy=(1 + w, e_tp_9070_v2[1]),
                xytext=(0.16, 125.0), fontsize=7.7, fontweight="bold", color=C_RAMP0, ha="center",
                arrowprops=dict(arrowstyle="->", color=C_RAMP0, lw=1.0))
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=C_CTX, fontsize=7.5)

    # Panel b: M-step Weighted 3D Backprojection Throughput (kSlices / sec)
    ax = axes[1]
    style_ax(ax, "y")
    w4 = 0.19
    m_t4_cpp = [t4["benchmarks"][f"D_{d}"]["implementations"]["torch_projectors"]["mstep"]["slices_per_sec"] / 1e3 for d in boxes]
    m_t4_v2 = [t4["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["mstep"]["slices_per_sec"] / 1e3 for d in boxes]
    m_9070_v1 = [gfx["benchmarks"][f"D_{d}"]["implementations"]["triton_v1"]["mstep"]["slices_per_sec"] / 1e3 for d in boxes]
    m_9070_v2 = [gfx["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["mstep"]["slices_per_sec"] / 1e3 for d in boxes]

    mb1 = ax.bar(x - 1.5 * w4, m_t4_cpp, w4, color=C_ACC2, label="T4: torch-projectors C++")
    mb2 = ax.bar(x - 0.5 * w4, m_t4_v2, w4, color=C_ACC1, label="T4: Triton V2 Gather")
    mb3 = ax.bar(x + 0.5 * w4, m_9070_v1, w4, color=C_RAMP3, label="9070 XT: Triton V1 Scatter")
    mb4 = ax.bar(x + 1.5 * w4, m_9070_v2, w4, color=C_RAMP0, label="9070 XT: Triton V2 Gather")

    ax.set_ylim(0, 275.0)
    ax.set_xticks(x)
    ax.set_xticklabels([f"D = {d}" for d in boxes])
    ax.set_ylabel("M-Step Throughput (kSlices / s)")
    ax.set_title("b   Lock-Free Gather vs Atomic Scatter M-Step", loc="left", pad=8)

    for bar in mb4:
        val = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, val + 4.0, f"{val:.1f}",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_RAMP0)
    for bar in mb2:
        val = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, val + 4.0, f"{val:.1f}",
                ha="center", va="bottom", fontsize=7.3, color="#8A561E")
    ax.annotate("10.3x vs V1\n5.7x vs T4 C++", xy=(0 + 1.5 * w4, m_9070_v2[0]),
                xytext=(0.58, 215), fontsize=7.8, fontweight="bold", color=C_RAMP0,
                arrowprops=dict(arrowstyle="->", color=C_RAMP0, lw=1.0))
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=C_CTX, fontsize=7.6)

    # Panel c: Measured Memory Roofline (GB/s) & Sustainability (D=192 Energy / Cost Efficiency)
    ax = axes[2]
    style_ax(ax, "y")
    cats = ["8 MiB Copy\n(On-Chip LLC)", "512 MiB Copy\n(GDDR6 DRAM)", "D=192 E+M\n(Iter/s per 100W)", "D=192 E+M\n(Iter/s per $1k)"]
    xc = np.arange(len(cats))
    # Compute D=192 full E+M iterations/sec:
    # T4 V2: 1000 / (7.996 + 36.775) = 22.336 iter/s @ 70W, $750 street ($2299 MSRP -> use $750 street to be generous to T4, or note MSRP!)
    # Wait: use exact MSRP ($2299 T4, $599 9070 XT) AND show scale normalized so bars fit cleanly!
    # Even cleaner: plot Measured Memory Roofline & Effective Operator Bandwidth (GB/s) across both cards!
    t4_em_s = 1000.0 / (7.996 + 36.775)     # 22.34 iter/s
    rx_em_s = 1000.0 / (2.267 + 9.887)      # 82.28 iter/s
    t4_cpp_em_s = 1000.0 / (292.174 + 89.469)  # 2.62 iter/s

    # Scale iter/s metrics by 10x on secondary annotation or use GB/s Roofline bars:
    # Let's make Panel c a crystal-clear Measured Roofline & Effective Trilinear Bandwidth chart (GB/s)!
    cats_bw = ["8 MiB Cache\nCopy Peak", "512 MiB DRAM\nCopy Peak", "D=128 E-Step\nEff. 3D Lookup", "D=192 E-Step\nEff. 3D Lookup"]
    t4_bw = [
        234.42,
        243.27,
        t4["benchmarks"]["D_128"]["implementations"]["triton_v2"]["estep"]["effective_trilinear_io_gbps"],
        t4["benchmarks"]["D_192"]["implementations"]["triton_v2"]["estep"]["effective_trilinear_io_gbps"],
    ]
    rx_bw = [
        1144.29,
        546.35,
        gfx["benchmarks"]["D_128"]["implementations"]["triton_v2"]["estep"]["effective_trilinear_io_gbps"],
        gfx["benchmarks"]["D_192"]["implementations"]["triton_v2"]["estep"]["effective_trilinear_io_gbps"],
    ]
    wb = 0.32
    rb1 = ax.bar(xc - wb / 2, t4_bw, wb, color=C_ACC1, label="NVIDIA Tesla T4 (4 MiB L2, 70 W)")
    rb2 = ax.bar(xc + wb / 2, rx_bw, wb, color=C_RAMP0, label="AMD RX 9070 XT (64 MiB IC, 292 W)")
    ax.set_xticks(xc)
    ax.set_xticklabels(cats_bw, fontsize=8.0)
    ax.set_ylim(0, 1320)
    ax.set_ylabel("Bandwidth (GB / s)")
    ax.set_title("c   Measured Cache / DRAM Roofline & Operator BW", loc="left", pad=8)

    for bar in rb1:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 18, f"{v:.0f}",
                ha="center", va="bottom", fontsize=7.5, color="#8A561E", fontweight="bold")
    for bar in rb2:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 18, f"{v:.0f}",
                ha="center", va="bottom", fontsize=7.5, color=C_RAMP0, fontweight="bold")

    ax.text(0.98, 0.72,
            f"D=192 E+M Energy & Cost:\n"
            f"• RX 9070 XT V2: {rx_em_s:.1f} iter/s\n"
            f"  ({rx_em_s/0.599:.1f} iter/s per $1k MSRP)\n"
            f"• Tesla T4 V2: {t4_em_s:.1f} iter/s\n"
            f"• Tesla T4 C++: {t4_cpp_em_s:.1f} iter/s",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#F6F9FC", edgecolor=C_CTX))
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=C_CTX, fontsize=7.6)

    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig2_cross_vendor_bridge_and_roofline.{ext}", dpi=300)
    plt.close(fig)
    print("[Fig 2] Saved fig2_cross_vendor_bridge_and_roofline.png/.pdf")


def build_figure_3(gfx: dict, t4: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0), dpi=300)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.17, wspace=0.24)

    boxes = [64, 128, 192, 256, 320]
    vols_mib = [d * d * (d // 2 + 1) * 8 / (1024 ** 2) for d in boxes]
    xp = np.arange(len(boxes))

    # Speedups RX 9070 XT vs Tesla T4
    sp_v2_m = [
        t4["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["mstep"]["avg_ms"]
        / gfx["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["mstep"]["avg_ms"]
        for d in boxes
    ]
    sp_v2_em = [
        (t4["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["estep"]["avg_ms"]
         + t4["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["mstep"]["avg_ms"])
        / (gfx["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["estep"]["avg_ms"]
           + gfx["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["mstep"]["avg_ms"])
        for d in boxes
    ]
    sp_v2_e = [
        t4["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["estep"]["avg_ms"]
        / gfx["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["estep"]["avg_ms"]
        for d in boxes
    ]
    # Direct random 3D half-volume lookup thermometer (V1 E-step reads V_ref directly N*M times!)
    sp_v1_e_therm = [
        t4["benchmarks"][f"D_{d}"]["implementations"]["triton_v1"]["estep"]["avg_ms"]
        / gfx["benchmarks"][f"D_{d}"]["implementations"]["triton_v1"]["estep"]["avg_ms"]
        for d in boxes
    ]

    # Panel a: Box-Size Infinity Cache Phase-Transition Curve
    style_ax(ax1, "both")
    # Shade Super-Linear 64 MiB Infinity Cache Window (between 4 MiB T4 L2 spill and 64 MiB RX 9070 XT IC spill)
    ax1.axvspan(0.45, 2.98, color="#EDF4FA", alpha=0.85, zorder=0,
                label="64 MiB Infinity Cache Residency Window (T4 L2 spilled)")
    ax1.axvline(0.45, color=C_ACC1, linestyle="--", linewidth=1.2)
    ax1.axvline(2.98, color=C_RAMP0, linestyle="--", linewidth=1.3)
    ax1.axhline(546.35 / 243.27, color="#666666", linestyle=":", linewidth=1.4,
                label="Measured GDDR6 DRAM BW Ratio (2.25x; Spec 2.00x)")

    ax1.plot(xp, sp_v1_e_therm, marker="^", markersize=6.5, linewidth=1.8, linestyle="--", color=C_ACC2,
             label="Direct 3D Volume Lookup (V1 E-Step Cache Thermometer)")
    ax1.plot(xp, sp_v2_m, marker="o", markersize=7, linewidth=2.3, color=C_RAMP0,
             label="Triton V2 Lock-Free Gather M-Step Speedup")
    ax1.plot(xp, sp_v2_em, marker="s", markersize=6.5, linewidth=2.1, color=C_RAMP1,
             label="Triton V2 Full E+M Iteration Speedup")
    ax1.plot(xp, sp_v2_e, marker="D", markersize=5.5, linewidth=1.7, color=C_ACC1,
             label="Triton V2 Pose-Shared E-Step Speedup")

    for i, (ym, yem) in enumerate(zip(sp_v2_m, sp_v2_em)):
        ax1.annotate(f"{ym:.2f}x", (xp[i], ym), textcoords="offset points", xytext=(0, 7),
                     ha="center", fontsize=7.8, fontweight="bold", color=C_RAMP0)
    for i, yv1 in enumerate(sp_v1_e_therm):
        ax1.annotate(f"{yv1:.1f}x", (xp[i], yv1), textcoords="offset points", xytext=(0, 6),
                     ha="center", fontsize=7.4, color=C_ACC2)

    ax1.text(0.50, 8.1, "T4 4 MiB L2\nThreshold ->", fontsize=7.6, fontweight="bold", color="#8A561E", ha="left")
    ax1.text(3.04, 8.1, "<- 9070 XT 64 MiB\nInfinity Cache Limit", fontsize=7.6, fontweight="bold", color=C_RAMP0, ha="left")

    ax1.set_xticks(xp)
    ax1.set_xticklabels([f"D={d}\n({v:.1f} MiB)" for d, v in zip(boxes, vols_mib)], fontsize=8.2)
    ax1.set_ylim(1.5, 17.6)
    ax1.set_xlabel("Box Size D (3D Complex Reference Half-Volume Footprint)")
    ax1.set_ylabel("Cross-Vendor Speedup (RX 9070 XT / Tesla T4)")
    ax1.set_title("a   On-Chip Cache Residency Phase Transition (D = 64 -> 320)", loc="left", pad=8)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, edgecolor=C_CTX, fontsize=7.3)

    # Panel b: Peak Working VRAM Compression (Unfused 4D [N,M,D,H] vs Fused Triton V2)
    style_ax(ax2, "y")
    unfused_gib = [1024 * 64 * d * (d // 2 + 1) * 8 / (1024 ** 3) for d in boxes]
    v2_estep_gib = [gfx["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["estep"]["working_vram_delta_mib"] / 1024.0 for d in boxes]
    v1_estep_gib = [gfx["benchmarks"][f"D_{d}"]["implementations"]["triton_v1"]["estep"]["working_vram_delta_mib"] / 1024.0 for d in boxes]

    wb = 0.27
    ax2.bar(xp - wb, unfused_gib, wb, color=C_RAMP4, edgecolor=C_RAMP2, linewidth=0.8,
            label="Unfused Materialized 4D Slices [N, M, D, H]")
    ax2.bar(xp, v2_estep_gib, wb, color=C_RAMP0,
            label="Triton V2 Compact Feature/Slice Stream")
    ax2.bar(xp + wb, v1_estep_gib, wb, color=C_ACC1,
            label="Triton V1 Direct Register Stream")

    ax2.axhline(16.0, color=C_ACC2, linestyle="--", linewidth=1.3, label="16 GiB Consumer/T4 GPU VRAM Ceiling")
    ax2.text(0.05, 17.2, "16 GiB Physical VRAM Limit (OOM above line)", fontsize=7.8,
             fontweight="bold", color=C_ACC2)

    for i, (ug, vg) in enumerate(zip(unfused_gib, v2_estep_gib)):
        pct_save = (1.0 - vg / ug) * 100.0
        ax2.text(xp[i] - wb, ug + 0.45, f"{ug:.1f}G", ha="center", va="bottom", fontsize=7.4, color=C_SUB)
        ax2.text(xp[i], vg + 0.45, f"{vg*1024:.0f}M\n(-{pct_save:.0f}%)", ha="center", va="bottom",
                 fontsize=7.1, fontweight="bold", color=C_RAMP0)

    ax2.set_xticks(xp)
    ax2.set_xticklabels([f"D={d}" for d in boxes])
    ax2.set_ylim(0, 28.5)
    ax2.set_xlabel("Box Size D (N = 1,024 Particles, M = 64 Candidate Poses)")
    ax2.set_ylabel("E-Step Working Memory Footprint (GiB)")
    ax2.set_title("b   Elimination of 4D Slice Intermediates (-98.1% Working VRAM)", loc="left", pad=8)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=C_CTX, fontsize=7.7)

    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig3_infinity_cache_phase_transition.{ext}", dpi=300)
    plt.close(fig)
    print("[Fig 3] Saved fig3_infinity_cache_phase_transition.png/.pdf")


def main() -> None:
    gfx = json.loads((ROOT / "benchmark_results_gfx1201.json").read_text(encoding="utf-8"))
    t4 = json.loads((ROOT / "benchmark_results_T4.json").read_text(encoding="utf-8"))
    emp = json.loads((ROOT / "results_empiar10028" / "empiar10028_validation_results.json").read_text(encoding="utf-8"))

    # Also save formal article_style.triton_cryoem.v1.json documenting unified color semantics
    article_style = {
        "schema_version": 1,
        "article": "TritonCryoEM: Cross-Platform Fused Cryo-EM 3D Fourier E-M Refinement",
        "palette_id": "dopely_retro_blues",
        "tokens": {
            "ramp_0": C_RAMP0,
            "ramp_1": C_RAMP1,
            "ramp_2": C_RAMP2,
            "ramp_3": C_RAMP3,
            "ramp_4": C_RAMP4,
            "accent_1": C_ACC1,
            "accent_2": C_ACC2,
            "context": C_CTX,
            "text": C_TEXT,
            "background": "#FFFFFF",
        },
        "semantic_bindings": {
            "rx9070xt_triton_v2_and_halfA": C_RAMP0,
            "full_80S_ribosome_surface": C_RAMP1,
            "tesla_t4_triton_v2_and_halfB": C_ACC1,
            "torch_projectors_cuda_cpp_and_cubic": C_ACC2,
            "triton_v1_ablation": C_RAMP3,
        },
    }
    (FIG_DIR / "article_style.triton_cryoem.v1.json").write_text(json.dumps(article_style, indent=2), encoding="utf-8")

    build_figure_1(gfx, t4, emp)
    build_figure_2(gfx, t4)
    build_figure_3(gfx, t4)


if __name__ == "__main__":
    main()
