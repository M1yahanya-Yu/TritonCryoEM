"""Generate publication-grade 7-GPU Figures 1-3 (300 DPI PNG + vector PDF) for TritonCryoEM.

Covers 7 GPUs (8 independent bare-metal + cloud runs across 5 GPU microarchitectures & 6 cache tiers):
  0. AMD Radeon 780M       (RDNA 3 gfx1103, Laptop APU iGPU, <2.0 GiB shared RAM at D=320)
  1. NVIDIA Tesla T4       (Turing sm_75,    4 MiB L2,  243.3 GB/s DRAM,  70 W)
  2. NVIDIA RTX 4060 Ti    (Ada sm_89,      32 MiB L2,  248.9 GB/s DRAM,  80 W avg)
  3. NVIDIA RTX 4080       (Ada sm_89,      64 MiB L2,  585.5 GB/s DRAM, 320 W TDP)
  4. AMD Radeon RX 9070 XT (RDNA 4 gfx1201, 64 MiB IC,  546.4 GB/s DRAM, 292 W avg)
  5. NVIDIA RTX 4090       (Ada sm_89,      72 MiB L2,  894.3 GB/s DRAM, 142 W avg)
  6. NVIDIA RTX 5090 (x2)  (Blackwell sm_120, 96 MiB L2, 1530.3 / 1382.6 GB/s DRAM, Linux cu128 & Win cu132)
"""

from __future__ import annotations

import json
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

# Unified Dopely Retro Blues + coordinated Dopely accent tokens
C_RAMP0 = "#004B87"   # RX 9070 XT (Primary consumer RDNA 4) / Half-Map A
C_RAMP1 = "#2E6A9B"   # Full 80S Ribosome
C_RAMP2 = "#5D88B0"   # RTX 4060 Ti (Ada 32 MiB L2)
C_RAMP3 = "#8CA7C4"   # Triton V1 / Light slate
C_RAMP4 = "#BAC6D8"   # Unfused 4D bar
C_ACC1 = "#C78A49"    # Tesla T4 Triton V2 / Half-Map B
C_ACC2 = "#98629C"    # Tesla T4 torch-projectors C++ / Cubic
C_4080 = "#B05A3A"    # RTX 4080 (Ada 64 MiB L2)
C_4090 = "#3D5A80"    # RTX 4090 (Ada 72 MiB L2 Cryo-EM Lab Workstation)
C_TEAL = "#2A7B76"    # RTX 5090 (Blackwell 96 MiB L2 flagship)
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
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 7.8,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
})


def crop_whitespace_uniform(imgs: list[Image.Image], pad_px: int = 18) -> list[Image.Image]:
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


def build_figure_1(emp: dict) -> None:
    fig = plt.figure(figsize=(15.5, 7.6), dpi=300)
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.12, 1.18, 1.15], height_ratios=[1.18, 0.92],
                  wspace=0.25, hspace=0.30, left=0.03, right=0.98, top=0.93, bottom=0.08)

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
            ax_a.text(x + w / 2, y + h - 6.0 - idx * 3.3, ln, fontsize=7.5,
                      ha="center", va="top", color=C_TEXT)

    draw_box(2, 78, 45.5, 15.5, "Mathematical Architect (Astra)",
             ["Fourier slice & Friedel contract", "Algebraic 2D astigmatic CTF", "SPEC.md (SHA-256 locked)"],
             "#F4F7FA", C_RAMP1, C_RAMP0)
    draw_box(52.5, 78, 45.5, 15.5, "Physics Referee (Carbon)",
             ["<P V, Y>_R = <V, P* Y>_R (<1e-5)", "24-pose chiral SO(3) oracle", "Immutable cryo_bench_harness.py"],
             "#FDF8F2", C_ACC1, "#8A561E")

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

    draw_box(2, 24.5, 45.5, 20.5, "AMD ROCm / HIP (IS_HIP=True)",
             ["RX 9070 XT (RDNA4 gfx1201, 64 CUs)", "Radeon 780M iGPU (RDNA3 gfx1103)", "waves_per_eu in {1, 2, 4}",
              "64 MiB Infinity Cache: 1144 GB/s", "0 VGPR spills | 292 W avg load"],
             "#EBF2F7", C_RAMP0, C_RAMP0)
    draw_box(52.5, 24.5, 45.5, 20.5, "NVIDIA CUDA (IS_HIP=False)",
             ["T4 (sm_75) | 4060Ti/4080/4090 (sm_89)", "RTX 5090 x2 (sm_120, Linux & Win)", "No waves_per_eu; stages {1, 2}",
              "4 -> 32 -> 64 -> 72 -> 96 MiB L2", "0 kernel edits across 7 GPUs"],
             "#FBF4EC", C_ACC1, "#8A561E")

    ax_a.annotate("", xy=(25, 45.3), xytext=(42, 51.5),
                  arrowprops=dict(arrowstyle="->", color=C_RAMP0, lw=1.4))
    ax_a.annotate("", xy=(75, 45.3), xytext=(58, 51.5),
                  arrowprops=dict(arrowstyle="->", color=C_ACC1, lw=1.4))

    draw_box(2, 3.0, 96, 16.0, "Verified 7-GPU / 5-Architecture & Macromolecular Equivalence",
             ["GPU FP32 Adjointness: eps ~ 3.9e-8..9.3e-8 across RDNA3/4, Turing, Ada & Blackwell",
              "Synthetic Chiral Benchmark (SNR=0.2): 100.0% exact SO(3) recovery on all 8 runs",
              "Real EMPIAR-10028 80S Ribosome: Sub-stack 7.23 A -> 15% Full-D360 4.05 A+"],
             "#F5F2F6", C_ACC2, "#5E3562")

    ax_a.annotate("", xy=(38, 19.3), xytext=(26, 24.5),
                  arrowprops=dict(arrowstyle="->", color=C_ACC2, lw=1.3))
    ax_a.annotate("", xy=(62, 19.3), xytext=(74, 24.5),
                  arrowprops=dict(arrowstyle="->", color=C_ACC2, lw=1.3))

    # Panel b: Full 80S Ribosome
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

    # Panel c: Independent Half-Maps A/B
    ax_c = fig.add_subplot(gs[1, 1])
    im_hA = Image.open(FIG_DIR / "empiar10028_80S_halfA_common_cam.png")
    im_hB = Image.open(FIG_DIR / "empiar10028_80S_halfB_common_cam.png")
    c_hA, c_hB = crop_whitespace_uniform([im_hA, im_hB], pad_px=45)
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

    # Panel d: Gold-Standard FSC
    ax_d = fig.add_subplot(gs[0, 2])
    style_ax(ax_d, "both")
    fsc_lin = emp["consensus_gold_standard_fsc_masked"]
    fsc_cub = emp["consensus_cubic_gold_standard_fsc_masked"]
    sf = np.array(fsc_lin["spatial_freq_invA"])
    ax_d.plot(sf, np.ones_like(sf), color=C_RAMP2, linestyle=":", linewidth=1.6,
              label="Cross-FSC (V2 Gather vs V1 Scatter = 1.000)")
    ax_d.plot(sf, np.array(fsc_lin["fsc"]), color=C_RAMP0, linewidth=2.1,
              label=f"Gold-Standard Trilinear (FSC0.143 = {fsc_lin['fsc_0143_A']:.2f} A)")
    ax_d.plot(sf, np.array(fsc_cub["fsc"]), color=C_ACC2, linewidth=1.7, linestyle="--",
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

    # Panel e: Refinement Trajectory
    ax_e = fig.add_subplot(gs[1, 2])
    style_ax(ax_e, "y")
    traj = emp["local_em_refinement_trajectory"]
    iters = [t["iteration"] for t in traj]
    med_deg = [t["pose_err_median_deg"] for t in traj]
    res_A = [t["half_map_fsc_0143_A"] for t in traj]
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
    ax_e2.invert_yaxis()
    ax_e2.set_ylabel("Gold-Standard FSC0.143 resolution (A, inverted)", color="#8A561E")

    lines1, labels1 = ax_e.get_legend_handles_labels()
    lines2, labels2 = ax_e2.get_legend_handles_labels()
    ax_e.legend(lines1 + lines2, labels1 + labels2, loc="lower left", frameon=True,
                facecolor="white", edgecolor=C_CTX)

    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig1_overview_and_80S_ribosome.{ext}", dpi=300)
    plt.close(fig)
    print("[Fig 1] Saved fig1_overview_and_80S_ribosome.png/.pdf")


def build_figure_2(t4: dict, g4060: dict, g4080: dict, gfx: dict, g4090: dict, g5090: dict, g5090w: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.35), dpi=300)
    fig.subplots_adjust(left=0.048, right=0.988, top=0.86, bottom=0.17, wspace=0.23)

    boxes = [128, 192, 320]
    x = np.arange(len(boxes))
    w = 0.118

    # Panel a: 6-GPU + C++ Baseline E-step Pose Search Throughput (log scale)
    ax = axes[0]
    style_ax(ax, "y")
    series_e = [
        ("T4: torch-projectors C++", C_ACC2, [t4["benchmarks"][f"D_{d}"]["implementations"]["torch_projectors"]["estep"]["pose_particles_per_sec"] / 1e6 for d in boxes]),
        ("T4: Triton V2 (4MB L2)", C_ACC1, [t4["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["estep"]["pose_particles_per_sec"] / 1e6 for d in boxes]),
        ("RTX 4060 Ti: V2 (32MB L2)", C_RAMP2, [g4060["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["estep"]["pose_particles_per_sec"] / 1e6 for d in boxes]),
        ("RTX 4080: V2 (64MB L2)", C_4080, [g4080["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["estep"]["pose_particles_per_sec"] / 1e6 for d in boxes]),
        ("RTX 4090: V2 (72MB L2)", C_4090, [g4090["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["estep"]["pose_particles_per_sec"] / 1e6 for d in boxes]),
        ("RX 9070 XT: V2 (64MB IC)", C_RAMP0, [gfx["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["estep"]["pose_particles_per_sec"] / 1e6 for d in boxes]),
        ("RTX 5090: V2 (96MB L2)", C_TEAL, [g5090["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["estep"]["pose_particles_per_sec"] / 1e6 for d in boxes]),
    ]
    offsets = [-3 * w, -2 * w, -w, 0.0, w, 2 * w, 3 * w]
    for (lbl, col, vals), off in zip(series_e, offsets):
        bars = ax.bar(x + off, vals, w, color=col, label=lbl)
        for bar in bars:
            v = bar.get_height()
            txt = f"{v:.2f}" if v < 1.0 else (f"{v:.1f}" if v < 10.0 else f"{v:.0f}")
            ax.text(bar.get_x() + bar.get_width() / 2, v * 1.12, txt,
                    ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=col, rotation=90)

    ax.set_yscale("log")
    ax.set_ylim(0.035, 2500.0)
    ax.set_xticks(x)
    ax.set_xticklabels([f"D = {d}" for d in boxes])
    ax.set_ylabel("E-Step Throughput (MPose-Particles / s, log)")
    ax.set_title("a   6-GPU Fused E-Step Throughput (9070 XT Beats 4090!)", loc="left", pad=8)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, edgecolor=C_CTX, fontsize=6.5, ncol=1)

    # Panel b: 6-GPU M-Step Weighted Backprojection Throughput (kSlices / s)
    ax = axes[1]
    style_ax(ax, "y")
    series_m = [
        ("T4: torch-projectors C++", C_ACC2, [t4["benchmarks"][f"D_{d}"]["implementations"]["torch_projectors"]["mstep"]["slices_per_sec"] / 1e3 for d in boxes]),
        ("T4: Triton V2 Gather", C_ACC1, [t4["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["mstep"]["slices_per_sec"] / 1e3 for d in boxes]),
        ("RTX 4060 Ti: V2 Gather", C_RAMP2, [g4060["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["mstep"]["slices_per_sec"] / 1e3 for d in boxes]),
        ("RTX 4080: V2 Gather", C_4080, [g4080["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["mstep"]["slices_per_sec"] / 1e3 for d in boxes]),
        ("RX 9070 XT: V2 Gather", C_RAMP0, [gfx["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["mstep"]["slices_per_sec"] / 1e3 for d in boxes]),
        ("RTX 4090: V2 Gather", C_4090, [g4090["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["mstep"]["slices_per_sec"] / 1e3 for d in boxes]),
        ("RTX 5090 (cu132): V2 Gather", C_TEAL, [g5090w["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["mstep"]["slices_per_sec"] / 1e3 for d in boxes]),
    ]
    for (lbl, col, vals), off in zip(series_m, offsets):
        bars = ax.bar(x + off, vals, w, color=col, label=lbl)
        if col in (C_RAMP0, C_4090, C_TEAL):
            for bar in bars:
                v = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, v + 5.5, f"{v:.0f}",
                        ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=col, rotation=90)

    ax.set_ylim(0, 480.0)
    ax.set_xticks(x)
    ax.set_xticklabels([f"D = {d}" for d in boxes])
    ax.set_ylabel("M-Step Throughput (kSlices / s)")
    ax.set_title("b   6-GPU Lock-Free CSR Brick-Gather M-Step", loc="left", pad=8)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, edgecolor=C_CTX, fontsize=6.5)

    # Panel c: 6-GPU Measured On-Chip Cache vs DRAM Roofline & Value Democratization ($1k MSRP)
    ax = axes[2]
    style_ax(ax, "y")
    gpu_labels = ["T4\n(4MB)", "4060Ti\n(32MB)", "4080\n(64MB)", "9070XT\n(64MB)", "4090\n(72MB)", "5090\n(96MB)"]
    xg = np.arange(len(gpu_labels))
    cache_gbps = [234.42, 1493.53, 1351.82, 1144.29, 2114.06, 4037.02]
    dram_gbps = [243.27, 248.92, 585.52, 546.35, 894.29, 1530.33]
    wb = 0.35

    b_c = ax.bar(xg - wb / 2, cache_gbps, wb, color=C_RAMP0, label="Measured 8 MiB Cache Copy (GB/s)")
    b_d = ax.bar(xg + wb / 2, dram_gbps, wb, color=C_ACC1, label="Measured 512 MiB DRAM Copy (GB/s)")

    for bar in b_c:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 55, f"{v:.0f}",
                ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_RAMP0)
    for bar in b_d:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 55, f"{v:.0f}",
                ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#8A561E")

    ax.set_xticks(xg)
    ax.set_xticklabels(gpu_labels, fontsize=7.5)
    ax.set_ylim(0, 4750)
    ax.set_ylabel("Measured Copy Bandwidth (GB / s)")
    ax.set_title("c   6-GPU Cache / DRAM Roofline & Cost Efficiency", loc="left", pad=8)

    em_9070 = 1000.0 / (2.267 + 9.887)       # 82.28 iter/s -> 137.4 / $1k
    em_4090 = 1000.0 / (3.046 + 5.087)       # 122.96 iter/s -> 76.9 / $1k
    em_5090w = 1000.0 / (1.679 + 3.989)      # 176.43 iter/s -> 88.3 / $1k
    em_4060 = 1000.0 / (3.685 + 30.561)      # 29.20 iter/s ->  73.2 / $1k
    ax.text(0.03, 0.76,
            f"D=192 V2 Value (Iter/s per 1k USD MSRP):\n"
            f"• RX 9070 XT (USD 599):  {em_9070/0.599:.1f} / 1k ({em_9070:.1f} iter/s)\n"
            f"• RTX 5090 (USD 1,999):  {em_5090w/1.999:.1f} / 1k ({em_5090w:.1f} iter/s cu132)\n"
            f"• RTX 4090 (USD 1,599):  {em_4090/1.599:.1f} / 1k ({em_4090:.1f} iter/s)\n"
            f"• RTX 4060 Ti (USD 399): {em_4060/0.399:.1f} / 1k ({em_4060:.1f} iter/s)\n"
            f"• 780M Laptop iGPU:      8.3 iter/s (3.16x T4 C++!)",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.6,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F6F9FC", edgecolor=C_CTX))
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=C_CTX, fontsize=6.9)

    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig2_cross_vendor_bridge_and_roofline.{ext}", dpi=300)
    plt.close(fig)
    print("[Fig 2] Saved 6-GPU fig2_cross_vendor_bridge_and_roofline.png/.pdf")


def build_figure_3(t4: dict, g4060: dict, g4080: dict, gfx: dict, g4090: dict, g5090w: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2), dpi=300)
    fig.subplots_adjust(left=0.058, right=0.982, top=0.86, bottom=0.17, wspace=0.23)

    boxes = [64, 128, 192, 256, 320]
    vols_mib = [d * d * (d // 2 + 1) * 8 / (1024 ** 2) for d in boxes]
    xp = np.arange(len(boxes))

    def tot_v2(doc, d):
        im = doc["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]
        return im["estep"]["avg_ms"] + im["mstep"]["avg_ms"]

    def tot_v2_graph_4080(d):
        im2 = g4080["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]
        gr = im2.get("cuda_hip_graph_replay", {})
        return gr["graph_em_iter_ms"] if gr.get("supported") else im2["em_combined_avg_ms"]

    sp_4060 = [tot_v2(t4, d) / tot_v2(g4060, d) for d in boxes]
    sp_4080_v2g = [tot_v2(t4, d) / tot_v2_graph_4080(d) for d in boxes]
    sp_9070 = [tot_v2(t4, d) / tot_v2(gfx, d) for d in boxes]
    sp_4090 = [tot_v2(t4, d) / tot_v2(g4090, d) for d in boxes]
    sp_5090w = [tot_v2(t4, d) / tot_v2(g5090w, d) for d in boxes]

    style_ax(ax1, "both")
    # Vertical cache threshold markers: 4 MiB -> 32 MiB -> 64 MiB -> 72 MiB -> 96 MiB!
    ax1.axvline(0.38, color=C_ACC1, linestyle="--", linewidth=1.0)
    ax1.axvline(2.18, color=C_RAMP2, linestyle="--", linewidth=1.0)
    ax1.axvline(2.98, color=C_RAMP0, linestyle="--", linewidth=1.2)
    ax1.axvline(3.15, color=C_4090, linestyle=":", linewidth=1.2)
    ax1.axvline(3.52, color=C_TEAL, linestyle="--", linewidth=1.1)

    ax1.plot(xp, sp_5090w, marker="^", markersize=6.3, linewidth=2.2, color=C_TEAL,
             label="RTX 5090 (cu132) V2 E+M vs T4 (96 MiB L2)")
    ax1.plot(xp, sp_4090, marker="P", markersize=6.2, linewidth=2.0, color=C_4090,
             label="RTX 4090 V2 E+M vs T4 (72 MiB L2, USD 1,599)")
    ax1.plot(xp, sp_9070, marker="o", markersize=6.6, linewidth=2.3, color=C_RAMP0,
             label="RX 9070 XT V2 E+M vs T4 (64 MiB IC, USD 599)")
    ax1.plot(xp, sp_4080_v2g, marker="v", markersize=5.4, linewidth=1.7, linestyle="-.", color=C_4080,
             label="RTX 4080 V2 (CUDA Graph, 64 MiB L2, USD 1,199)")
    ax1.plot(xp, sp_4060, marker="s", markersize=5.4, linewidth=1.8, color=C_RAMP2,
             label="RTX 4060 Ti V2 E+M vs T4 (32 MiB L2, USD 399)")

    for i, yv in enumerate(sp_5090w):
        off_xy = (-12, -10) if i == 0 else (0, 7)
        ax1.annotate(f"{yv:.2f}x", (xp[i], yv), textcoords="offset points", xytext=off_xy,
                     ha="center", fontsize=7.1, fontweight="bold", color=C_TEAL)
    for i, yv in enumerate(sp_4090):
        off_xy = (0, -13) if i in (0, 1) else (0, 6)
        ax1.annotate(f"{yv:.2f}x", (xp[i], yv), textcoords="offset points", xytext=off_xy,
                     ha="center", fontsize=7.0, fontweight="bold", color=C_4090)
    for i, yv in enumerate(sp_9070):
        off_xy = (0, 8) if i == 0 else ((0, -13) if i in (1, 2, 3) else (0, 6))
        ax1.annotate(f"{yv:.2f}x", (xp[i], yv), textcoords="offset points", xytext=off_xy,
                     ha="center", fontsize=7.2, fontweight="bold", color=C_RAMP0)

    ax1.text(0.42, 7.6, "4MB\n(T4)", fontsize=6.7, fontweight="bold", color="#8A561E")
    ax1.text(2.21, 11.2, "32MB\n(4060Ti)", fontsize=6.7, fontweight="bold", color=C_RAMP2)
    ax1.text(2.95, 9.9, "64MB\n(9070XT/\n4080)", fontsize=6.6, fontweight="bold", color=C_RAMP0, ha="right")
    ax1.text(3.18, 9.1, "72MB\n(4090)", fontsize=6.7, fontweight="bold", color=C_4090)
    ax1.text(3.56, 10.8, "96MB\n(5090)", fontsize=6.7, fontweight="bold", color=C_TEAL)

    ax1.set_xticks(xp)
    ax1.set_xticklabels([f"D={d}\n({v:.1f} MiB)" for d, v in zip(boxes, vols_mib)], fontsize=8.0)
    ax1.set_ylim(0.5, 12.6)
    ax1.set_xlabel("Box Size D (3D Complex Reference Half-Volume Footprint)")
    ax1.set_ylabel("Speedup Relative to Tesla T4 V2 (4 MiB L2)")
    ax1.set_title("a   6-Tier Cache Residency Ladder (4 -> 32 -> 64 -> 72 -> 96 MiB)", loc="left", pad=8)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, edgecolor=C_CTX, fontsize=6.5)

    # Panel b: Peak Working VRAM Compression (Unfused 4D [N,M,D,H] vs Fused Triton V2 across 8/16/32 GiB cards)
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

    ax2.axhline(8.0, color=C_RAMP2, linestyle=":", linewidth=1.2, label="8 GiB VRAM Ceiling (RTX 4060 Ti)")
    ax2.axhline(16.0, color=C_ACC2, linestyle="--", linewidth=1.3, label="16 GiB VRAM Ceiling (9070 XT / 4080 / T4)")
    ax2.text(0.03, 8.6, "8 GiB Limit (RTX 4060 Ti)", fontsize=7.3,
             fontweight="bold", color=C_RAMP2)
    ax2.text(0.05, 16.7, "16 GiB Limit (RX 9070 XT / RTX 4080 / T4)", fontsize=7.3,
             fontweight="bold", color=C_ACC2)

    for i, (ug, vg) in enumerate(zip(unfused_gib, v2_estep_gib)):
        pct_save = (1.0 - vg / ug) * 100.0
        ax2.text(xp[i] - wb, ug + 0.45, f"{ug:.1f}G", ha="center", va="bottom", fontsize=7.4, color=C_SUB)
        ax2.text(xp[i], vg + 0.45, f"{vg*1024:.0f}M\n(-{pct_save:.0f}%)", ha="center", va="bottom",
                 fontsize=7.0, fontweight="bold", color=C_RAMP0)

    ax2.set_xticks(xp)
    ax2.set_xticklabels([f"D={d}" for d in boxes])
    ax2.set_ylim(0, 28.5)
    ax2.set_xlabel("Box Size D (N = 1,024 Particles, M = 64 Candidate Poses)")
    ax2.set_ylabel("E-Step Working Memory Footprint (GiB)")
    ax2.set_title("b   4D Slice Elimination Unlocks D=320 Even on 8 GiB GPUs", loc="left", pad=8)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=C_CTX, fontsize=7.2)

    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig3_infinity_cache_phase_transition.{ext}", dpi=300)
    plt.close(fig)
    print("[Fig 3] Saved 4-GPU fig3_infinity_cache_phase_transition.png/.pdf")


def main() -> None:
    res_dir = ROOT / "benchmarks" / "results"
    gfx = json.loads((res_dir / "benchmark_results_gfx1201.json").read_text(encoding="utf-8"))
    t4 = json.loads((res_dir / "benchmark_results_T4.json").read_text(encoding="utf-8"))
    g4060 = json.loads((res_dir / "benchmark_results_RTX4060TI.json").read_text(encoding="utf-8"))
    g4080 = json.loads((res_dir / "benchmark_results_RTX4080.json").read_text(encoding="utf-8"))
    g4090 = json.loads((res_dir / "benchmark_results_RTX4090.json").read_text(encoding="utf-8"))
    g5090 = json.loads((res_dir / "benchmark_results_RTX5090.json").read_text(encoding="utf-8"))
    g5090w = json.loads((res_dir / "benchmark_results_RTX5090_WIN_CU132.json").read_text(encoding="utf-8"))
    emp = json.loads((ROOT / "results_empiar10028" / "empiar10028_validation_results.json").read_text(encoding="utf-8"))

    build_figure_1(emp)
    build_figure_2(t4, g4060, g4080, gfx, g4090, g5090, g5090w)
    build_figure_3(t4, g4060, g4080, gfx, g4090, g5090w)


if __name__ == "__main__":
    main()
