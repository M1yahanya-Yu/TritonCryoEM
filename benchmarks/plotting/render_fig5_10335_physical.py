"""Generate bilingual Figure 5 (EN & ZH): physical reconstruction of zero-symmetry-prior
uncentered 52 kDa streptavidin (EMPIAR-10335) from raw graphene micrograph to 2.57 A density."""
from __future__ import annotations

import json
import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import mrcfile
import numpy as np
from PIL import Image

from benchmarks.plotting._fig5_10335_pymol_helpers import (
    C_AMBER,
    C_AXIS,
    C_BG,
    C_BORDER,
    C_CORAL,
    C_GRID,
    C_MUTED,
    C_NAVY,
    C_PILL_NAVY,
    C_PILL_OK,
    C_PILL_WARN,
    C_PLUM,
    C_SLATE,
    C_STEEL,
    C_TEAL,
    C_TEXT,
    OUT_TMP,
    REPO_ROOT,
    REP_SEED_DIR,
    STAGE_REPRO_DIR,
    _autocrop_with_white_pad,
    _draw_callout,
    _draw_scalebar,
    _extract_stage0_tile,
    _load_micrograph_and_particles,
    _lowpass_2d_gaussian,
    _prepare_seed103_and_106_assets,
    render_pymol_physical_panels,
)


def compose_physical_figure(lang: str, anchors: dict, assets: dict, raw_data: dict) -> pathlib.Path:
    is_zh = lang == "zh"
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = (
        ["Microsoft YaHei", "SimHei", "DejaVu Sans"] if is_zh else ["Arial", "DejaVu Sans"]
    )
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.default"] = "regular"

    fit = assets["fit"]
    per_res = assets["per_res"]
    trp92 = per_res[("A", "TRP", "92")]
    phe29 = per_res[("A", "PHE", "29")]
    trp21 = per_res[("A", "TRP", "21")]
    tyr22 = per_res[("A", "TYR", "22")]
    z_103 = assets["z_103"]
    z_106 = assets["z_106"]
    wn_z = assets["wn_z"]
    apix = assets["apix"]

    fig = plt.figure(figsize=(15.4, 9.5), dpi=260, facecolor=C_BG)
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=-10)
    ax_bg.set_xlim(0.0, 1.0)
    ax_bg.set_ylim(0.0, 1.0)
    ax_bg.axis("off")

    # --- Header Banner (Zero software version hype) ---
    fig.text(
        0.5, 0.975,
        ("从未居中原始散粒噪声到 2.57 Å 侧链密度：52 kDa 链霉亲和素零对称先验从头重构"
         if is_zh else
         "From Raw Uncentered Shot Noise to 2.57 Å Side-Chain Density: Zero-Symmetry-Prior 52 kDa Streptavidin"),
        ha="center", va="top", fontsize=13.5, fontweight="bold", color=C_NAVY,
    )
    fig.text(
        0.5, 0.944,
        ("EMPIAR-10335（11,402 颗未居中颗粒，47.9% > ±10 px，128³，1.072 Å/px，仅输入 52 kDa 分子量支撑） | "
         "代表性中位种子 #103（2.570 Å，原生手性 +1，无需镜像翻转） | 刚体对接 PDB 6J6K（0 原子移动）"
         if is_zh else
         "EMPIAR-10335 (11,402 raw uncentered particles, 47.9% > ±10 px, 128³, 1.072 Å/px, 52 kDa mass support prior)  |  "
         "Representative Median Seed #103 (2.570 Å, native hand +1, no mirror flip)  |  Rigid PDB 6J6K (0 atoms moved)"),
        ha="center", va="top", fontsize=8.35, color=C_MUTED,
    )

    def _pt(an, k, x0, y0):
        return (an[k][0] - x0, an[k][1] - y0)

    # =========================================================================
    # PANEL A (Top-Left): Raw Micrograph Field (20 nm bar) + 6 Uncentered Patches
    # =========================================================================
    fig.text(0.020, 0.908, "A.", fontsize=11.0, fontweight="bold", color=C_NAVY, va="top")
    fig.text(
        0.039, 0.908,
        "原始微图局部与大偏移单颗粒输入（EMPIAR-10335）" if is_zh else "Raw Micrograph Field & Uncentered Particle Patches",
        fontsize=10.0, fontweight="bold", color=C_TEXT, va="top",
    )

    mic_crop = raw_data["mic_crop"]
    mic_lbl = raw_data.get("mic_label", "stack_0266")
    n_picks = len(raw_data["picked_in_crop"])
    # Place micrograph caption strip cleanly ABOVE ax_mic so zero text badge covers particles inside the micrograph!
    fig.text(
        0.178, 0.887,
        (f"微图 {mic_lbl}（14 Å 显示低通*；金色虚线圈：{n_picks} 颗挑取的 52 kDa 颗粒）"
         if is_zh else
         f"Micrograph {mic_lbl} (14 Å display LP*; gold dashed rings: {n_picks} picked 52 kDa particles)"),
        ha="center", va="top", fontsize=6.65, fontweight="bold", color=C_MUTED,
    )
    ax_mic = fig.add_axes([0.022, 0.648, 0.312, 0.224])
    if mic_crop is not None:
        mic_disp = _lowpass_2d_gaussian(mic_crop, apix, res_A=14.0)
        vmin_m, vmax_m = np.percentile(mic_disp, [1.5, 98.5])
        ax_mic.imshow(mic_disp, cmap="gray", vmin=vmin_m, vmax=vmax_m, interpolation="bilinear")
        for (px_c, py_c, _, _) in raw_data["picked_in_crop"]:
            halo_c = mpatches.Circle((px_c, py_c), radius=26.0 / apix, fill=False, ec="#0D131A", lw=3.0, alpha=0.88, zorder=7)
            ring_c = mpatches.Circle((px_c, py_c), radius=26.0 / apix, fill=False, ec="#FFC436", lw=1.85, ls=(0, (3.2, 2.0)), alpha=1.0, zorder=8)
            ax_mic.add_patch(halo_c)
            ax_mic.add_patch(ring_c)
        # Physical 20 nm (= 200 A = 186.57 px at 1.072 A/px) scale bar placed in the corner with MAXIMUM clearance from all rings!
        hm, wm = mic_disp.shape
        bar_20nm_px = 200.0 / apix
        cand_corners = [
            (0.045 * wm, 0.915 * hm),                        # bottom-left (preferred)
            (wm - 0.045 * wm - bar_20nm_px, 0.915 * hm),     # bottom-right
            (0.045 * wm, 0.135 * hm),                        # top-left
            (wm - 0.045 * wm - bar_20nm_px, 0.135 * hm),     # top-right
        ]
        def _corner_clearance(xy_c):
            xb, yb = xy_c
            rx0, rx1, ry0, ry1 = xb - 10.0, xb + bar_20nm_px + 10.0, yb - 36.0, yb + 12.0
            if not raw_data["picked_in_crop"]:
                return 999.0
            min_d = 999.0
            for px_c, py_c, _, _ in raw_data["picked_in_crop"]:
                dx = max(rx0 - px_c, 0.0, px_c - rx1)
                dy = max(ry0 - py_c, 0.0, py_c - ry1)
                min_d = min(min_d, math.hypot(dx, dy) - (26.0 / apix))
            return min_d
        # Pick bottom-left if completely clear (>= 6 px gap outside circle), else cleanest corner
        if _corner_clearance(cand_corners[0]) >= 6.0:
            x_sb, y_sb = cand_corners[0]
        else:
            x_sb, y_sb = max(cand_corners, key=_corner_clearance)
        sb_bg = mpatches.FancyBboxPatch(
            (x_sb - 10, y_sb - 36), bar_20nm_px + 20, 48,
            boxstyle="round,pad=0.0,rounding_size=5", facecolor="#101820", edgecolor="none", alpha=0.76, zorder=9,
        )
        ax_mic.add_patch(sb_bg)
        ax_mic.plot([x_sb, x_sb + bar_20nm_px], [y_sb, y_sb], color="#FFFFFF", lw=2.8, solid_capstyle="butt", zorder=10)
        ax_mic.text(x_sb + 0.5 * bar_20nm_px, y_sb - 0.025 * hm, "20 nm", color="#FFFFFF",
                    fontsize=7.8, fontweight="bold", ha="center", va="bottom", zorder=10)
    ax_mic.set_xticks([])
    ax_mic.set_yticks([])
    for sp in ax_mic.spines.values():
        sp.set_edgecolor(C_BORDER)
        sp.set_linewidth(1.1)

    # 2 x 6 strip of 6 raw uncentered 128x128 (13.7 nm) particle boxes: Row 1 raw, Row 2 20 A CTF-restored LP* + blind Stage-0 circle
    p6 = raw_data["particles_6"]
    pw_tile = 0.0475
    gap_tile = 0.0052
    for j_p, (r_sh, sx_s0, sy_s0, patch, lp) in enumerate(p6):
        xl = 0.022 + j_p * (pw_tile + gap_tile)
        # Top sub-row: raw unfiltered
        ax_pr = fig.add_axes([xl, 0.562, pw_tile, 0.072])
        lo_p, hi_p = np.percentile(patch, [1.5, 98.5])
        ax_pr.imshow(patch, cmap="gray", vmin=lo_p, vmax=hi_p)
        ax_pr.set_xticks([])
        ax_pr.set_yticks([])
        for sp in ax_pr.spines.values():
            sp.set_edgecolor(C_BORDER)
            sp.set_linewidth(0.8)
        if j_p == 0:
            ax_pr.set_ylabel("原始" if is_zh else "Raw", fontsize=6.6, fontweight="bold", color=C_TEXT, labelpad=2)

        # Bottom sub-row: 20 A CTF-restored low-pass (display only) + box-center crosshairs + blind Stage-0 particle ring & shift arrow!
        ax_lp = fig.add_axes([xl, 0.485, pw_tile, 0.072])
        lo_l, hi_l = np.percentile(lp, [2.0, 99.2])
        ax_lp.imshow(lp, cmap="gray", vmin=lo_l, vmax=hi_l, interpolation="bilinear")
        ax_lp.axhline(64, color="#93B5D9", lw=0.75, ls=":", alpha=0.90, zorder=4)
        ax_lp.axvline(64, color="#93B5D9", lw=0.75, ls=":", alpha=0.90, zorder=4)
        px_p, py_p = 64.0 + sx_s0, 64.0 + sy_s0
        p_halo = mpatches.Circle((px_p, py_p), radius=19.0, fill=False, ec="#0D131A", lw=2.2, alpha=0.88, zorder=6)
        p_ring = mpatches.Circle((px_p, py_p), radius=19.0, fill=False, ec="#FFC436", lw=1.35, ls=(0, (2.6, 1.6)), alpha=1.0, zorder=7)
        ax_lp.add_patch(p_halo)
        ax_lp.add_patch(p_ring)
        ax_lp.annotate(
            "", xy=(px_p, py_p), xytext=(64.0, 64.0),
            arrowprops=dict(arrowstyle="-|>", color=C_CORAL, lw=1.1, mutation_scale=6.5, shrinkA=0, shrinkB=1),
            zorder=8,
        )
        ax_lp.set_xticks([])
        ax_lp.set_yticks([])
        for sp in ax_lp.spines.values():
            sp.set_edgecolor(C_BORDER)
            sp.set_linewidth(0.8)
        ax_lp.set_xlabel(f"Δ={r_sh:.0f}px", fontsize=6.1, fontweight="bold", color=C_CORAL, labelpad=1.5)
        if j_p == 0:
            ax_lp.set_ylabel("28Å低通*" if is_zh else "28Å LP*", fontsize=6.2, fontweight="bold", color=C_TEAL, labelpad=2)

    fig.text(
        0.178, 0.464,
        ("*微图 (14 Å) 与下排颗粒 (28 Å CTF 相位校正) 低通仅用于肉眼观察偏心 (十字: 128² px = 13.7 nm 盒中心，\n黄圈/红箭头: Stage 0 盲检颗粒位置；进入重构器的输入为上排未滤波原始半谱)"
         if is_zh else
         "*Micrograph (14 Å) & bottom row (28 Å CTF-restored) low-pass for visualization only (crosshairs: 128² px = 13.7 nm\nbox center; gold rings/arrows: blind Stage-0 centers; raw unfiltered spectra enter reconstruction)"),
        ha="center", va="top", fontsize=6.25, color=C_MUTED, linespacing=1.20,
    )

    # =========================================================================
    # PANEL B (Top-Center): Representative Median Seed #103 Pure Opaque D2 Density
    # =========================================================================
    ax_b = fig.add_axes([0.352, 0.486, 0.308, 0.402])
    img_b_raw = mpimg.imread(str(OUT_TMP / "fig5_phys_tetramer_103.png"))
    img_b, xb0, yb0 = _autocrop_with_white_pad(img_b_raw, pad_lr=255, pad_top=55, pad_bot=140)
    ax_b.imshow(img_b)
    ax_b.axis("off")
    fig.text(0.355, 0.908, "B.", fontsize=11.0, fontweight="bold", color=C_NAVY, va="top")
    fig.text(
        0.374, 0.908,
        "盲建 D2 四聚体实验密度（代表性中位种子 #103，零丝带）" if is_zh else "Blind D2 Tetramer Density (Median Seed #103, 0 Ribbons)",
        fontsize=10.0, fontweight="bold", color=C_TEXT, va="top",
    )
    anB = anchors["B"]
    hb_img, wb_img = img_b.shape[:2]
    _draw_scalebar(ax_b, img_b.shape, anB["chainA"][2], 20.0, "Å", x_frac=0.06, y_frac=0.955)

    pts_b = {k: _pt(anB, k, xb0, yb0) for k in ("chainA", "chainB", "chainC", "chainD", "siteC", "siteE")}
    for k, lbl_en, lbl_zh, col in (
        ("chainA", "Chain A (focus)", "A 链（放大区）", C_NAVY),
        ("chainB", "Chain B", "B 链", C_TEAL),
        ("chainC", "Chain C", "C 链", C_AMBER),
        ("chainD", "Chain D", "D 链", C_SLATE),
    ):
        px, py = pts_b[k]
        is_right = px >= 0.5 * wb_img
        is_top = py <= 0.5 * hb_img
        tx = 0.985 if is_right else 0.008
        ty = 0.89 if is_top else (0.31 if k == "chainA" else 0.21)
        _draw_callout(ax_b, (px, py), (tx, ty), (lbl_zh if is_zh else lbl_en), col, ha=("right" if is_right else "left"))

    for k, lbl, col, y_off in (("siteC", "C", C_CORAL, 0.14), ("siteE", "E", C_PLUM, 0.56)):
        px, py = pts_b[k]
        is_right = px >= 0.5 * wb_img
        tx = 0.96 if is_right else 0.035
        _draw_callout(ax_b, (px, py), (tx, y_off), lbl, col, ha="center")

    fig.text(
        0.506, 0.474,
        (f"不透明无先验实验密度（2.2σ，种子 #103: 2.570 Å，原生手性 +1，零丝带）\n"
         f"刚体 PDB 6J6K $\\mathrm{{CC}}_{{\\mathrm{{mask}}}} = {fit['cc_mask']:.3f}$  |  "
         f"图—模型 $\\mathrm{{FSC}}_{{0.5}} = {fit['map_model_fsc05_A']:.2f}$ Å（0 原子移动）"
         if is_zh else
         f"Pure opaque blind density ($2.2\\sigma$, Seed #103: 2.570 Å, native hand $+1$, 0 ribbons)\n"
         f"Rigid PDB 6J6K $\\mathrm{{CC}}_{{\\mathrm{{mask}}}} = {fit['cc_mask']:.3f}$  |  "
         f"Map–Model $\\mathrm{{FSC}}_{{0.5}} = {fit['map_model_fsc05_A']:.2f}$ Å (0 atoms moved)"),
        ha="center", va="top", fontsize=7.45, color=C_MUTED,
    )

    # =========================================================================
    # PANEL C (Top-Right): Beta-Barrel Strand Separation & Aromatic Triad
    # =========================================================================
    ax_c = fig.add_axes([0.674, 0.486, 0.306, 0.402])
    img_c_raw = mpimg.imread(str(OUT_TMP / "fig5_phys_aromatics_103.png"))
    img_c, xc0, yc0 = _autocrop_with_white_pad(img_c_raw, pad_lr=175, pad_top=45, pad_bot=135)
    ax_c.imshow(img_c)
    ax_c.axis("off")
    fig.text(0.677, 0.908, "C.", fontsize=11.0, fontweight="bold", color=C_NAVY, va="top")
    fig.text(
        0.696, 0.908,
        "A 链芳香族三联体侧链嵌合（Trp21, Tyr22, Phe29）" if is_zh else "Chain A Aromatic Triad Side-Chain Fit (Trp21, Tyr22, Phe29)",
        fontsize=10.0, fontweight="bold", color=C_TEXT, va="top",
    )
    anC = anchors["C"]
    _draw_scalebar(ax_c, img_c.shape, anC["trp21"][2], 5.0, "Å", x_frac=0.06, y_frac=0.955)
    for key, label_en, label_zh, pos_xy, ha_v in (
        ("trp21", "Trp21\n(indole)", "Trp21\n(吲哚环)", (0.025, 0.89), "left"),
        ("tyr22", "Tyr22\n(phenol)", "Tyr22\n(苯酚环)", (0.020, 0.35), "left"),
        ("phe29", "Phe29\n(benzene)", "Phe29\n(苯环)", (0.975, 0.28), "right"),
    ):
        _draw_callout(ax_c, _pt(anC, key, xc0, yc0), pos_xy, (label_zh if is_zh else label_en), C_AMBER, ha=ha_v)
    fig.text(
        0.827, 0.474,
        (f"$4\\times$ 傅里叶透明网格（$2.8\\sigma$，仅显示上采样；0 原子移动）\n"
         f"Phe29 CC = {phe29['local_cc']:.3f}  |  Trp21 CC = {trp21['local_cc']:.3f}  |  Tyr22 CC = {tyr22['local_cc']:.3f}"
         if is_zh else
         f"$4\\times$ Fourier transparent mesh ($2.8\\sigma$, display upsampling only; 0 atoms moved)\n"
         f"Phe29 CC = {phe29['local_cc']:.3f}  |  Trp21 CC = {trp21['local_cc']:.3f}  |  Tyr22 CC = {tyr22['local_cc']:.3f}"),
        ha="center", va="top", fontsize=7.45, color=C_MUTED,
    )

    # =========================================================================
    # PANEL D (Bottom-Left/Center): Cold-Start Evolution & Healthy D2 vs C1 Failure
    # =========================================================================
    fig.text(0.020, 0.418, "D.", fontsize=11.0, fontweight="bold", color=C_NAVY, va="top")
    fig.text(
        0.039, 0.418,
        "无模板冷启动截面演化（白噪声 → 2.57 Å D2）与唯一 C1 塌缩负对照（#106）"
        if is_zh else
        "Template-Free Cold-Start Evolution (White Noise → 2.57 Å D2) vs. Collapsed C1 Outlier (#106)",
        fontsize=10.0, fontweight="bold", color=C_TEXT, va="top",
    )

    # Load authentic intermediate maps from stage0b_repro for Phase 1 (600 steps) & Pass 2 (6.0 A C1)
    p1_slice = wn_z[64, 20:108, 20:108]
    p2_slice = z_103[64, 20:108, 20:108]
    p1_mrc = STAGE_REPRO_DIR / "phase1" / "phase1_600.mrc"
    p2_mrc = STAGE_REPRO_DIR / "phase2" / "pass2_average.mrc"
    if p1_mrc.is_file():
        with mrcfile.open(str(p1_mrc), permissive=True) as m:
            v1 = np.asarray(m.data, dtype=np.float32)
            c1_mid = v1.shape[0] // 2
            h_crop = int(round(44 * (v1.shape[0] / 128.0)))
            p1_slice = v1[c1_mid, c1_mid - h_crop : c1_mid + h_crop, c1_mid - h_crop : c1_mid + h_crop].copy()
    if p2_mrc.is_file():
        with mrcfile.open(str(p2_mrc), permissive=True) as m:
            v2 = np.asarray(m.data, dtype=np.float32)
            c2_mid = v2.shape[0] // 2
            h_crop = int(round(44 * (v2.shape[0] / 128.0)))
            p2_slice = v2[c2_mid, c2_mid - h_crop : c2_mid + h_crop, c2_mid - h_crop : c2_mid + h_crop].copy()

    s0_tile = _extract_stage0_tile(REP_SEED_DIR / "stage0_v4" / "stage0_v4_classes_half1.png")
    wn_slice = wn_z[64, 20:108, 20:108]
    d2_slice = z_103[64, 20:108, 20:108]
    c1_fail_slice = z_106[64, 20:108, 20:108]
    img_106_3d = mpimg.imread(str(OUT_TMP / "fig5_phys_collapsed_106.png"))
    img_106_crop, _, _ = _autocrop_with_white_pad(img_106_3d, pad_lr=35, pad_top=35, pad_bot=35)

    evo_tiles = [
        (0.022, wn_slice, "gray", C_BORDER,
         "第 0 步: 白噪声球" if is_zh else "Step 0: White Noise",
         "128³ 高斯冷启动" if is_zh else "128³ Gaussian sphere"),
        (0.123, s0_tile, "gray", C_TEAL,
         "Stage 0 (k≤8)" if is_zh else "Stage 0 (k≤8)",
         "52 kDa 支撑居中" if is_zh else "52 kDa 2D support"),
        (0.224, p1_slice, "gray", C_SLATE,
         "Phase 1 (600 步)" if is_zh else "Phase 1 (600 steps)",
         "纯 C1 初模成型" if is_zh else "Pure-C1 envelope"),
        (0.325, p2_slice, "gray", C_AMBER,
         "Pass 2 (6.0 Å C1)" if is_zh else "Pass 2 (6.0 Å C1)",
         "FSC_6Å = 0.654 (胜出)" if is_zh else "FSC_6Å = 0.654 (win)"),
        (0.426, d2_slice, "gray", C_NAVY,
         "Phase 3 终态 D2 (#103)" if is_zh else "Phase 3 D2 (#103)",
         "2.570 Å · CC = 0.783" if not is_zh else "2.570 Å · CC = 0.783"),
    ]
    for idx_t, (xl, arr, cm, ec_col, ttl, sub) in enumerate(evo_tiles):
        ax_t = fig.add_axes([xl, 0.145, 0.084, 0.215])
        lo_v, hi_v = np.percentile(arr, [1.0, 99.5])
        ax_t.imshow(arr, cmap=cm, vmin=lo_v, vmax=hi_v, interpolation="bilinear")
        ax_t.set_xticks([])
        ax_t.set_yticks([])
        for sp in ax_t.spines.values():
            sp.set_edgecolor(ec_col)
            sp.set_linewidth(1.5 if idx_t == 4 else 1.15)
        ax_t.set_title(ttl, fontsize=7.0, fontweight="bold", color=(C_NAVY if idx_t == 4 else C_TEXT), pad=4)
        ax_t.set_xlabel(sub, fontsize=6.45, fontweight=("bold" if idx_t >= 3 else "normal"),
                        color=(C_TEAL if idx_t == 3 else (C_NAVY if idx_t == 4 else C_MUTED)), labelpad=3)
        if idx_t < 4:
            fig.text(xl + 0.093, 0.252, "→", ha="center", va="center", fontsize=11.0, fontweight="bold", color=C_NAVY)

    # Negative Control Box on the right of Panel D (drawn on ax_bg so child Axes render ON TOP!)
    fail_box = mpatches.FancyBboxPatch(
        (0.525, 0.105), 0.130, 0.286,
        boxstyle="round,pad=0.0,rounding_size=0.010",
        transform=ax_bg.transAxes, facecolor=C_PILL_WARN, edgecolor=C_CORAL, linewidth=1.2, zorder=1,
    )
    ax_bg.add_patch(fail_box)
    fig.text(
        0.590, 0.382,
        "唯一失败 #106 (C1 塌缩)" if is_zh else "Single Failure #106 (C1)",
        ha="center", va="top", fontsize=7.1, fontweight="bold", color=C_CORAL,
    )
    ax_f2d = fig.add_axes([0.532, 0.165, 0.054, 0.185])
    lo_f, hi_f = np.percentile(c1_fail_slice, [1.0, 99.5])
    ax_f2d.imshow(c1_fail_slice, cmap="gray", vmin=lo_f, vmax=hi_f, interpolation="bilinear")
    ax_f2d.set_xticks([])
    ax_f2d.set_yticks([])
    for sp in ax_f2d.spines.values():
        sp.set_edgecolor(C_CORAL)
        sp.set_linewidth(1.1)
    ax_f2d.set_xlabel("XY 切片" if is_zh else "XY slice", fontsize=6.1, color=C_CORAL, fontweight="bold", labelpad=2)

    ax_f3d = fig.add_axes([0.593, 0.165, 0.055, 0.185])
    ax_f3d.imshow(img_106_crop)
    ax_f3d.axis("off")
    ax_f3d.text(0.5, -0.06, "3D 碎裂团块" if is_zh else "3D blobs", transform=ax_f3d.transAxes,
                ha="center", va="top", fontsize=6.1, color=C_CORAL, fontweight="bold")

    fig.text(
        0.590, 0.114,
        "FSC_6Å=0.465 · CC=0.174",
        ha="center", va="bottom", fontsize=6.25, fontweight="bold", color=C_CORAL,
    )

    pill_d = mpatches.FancyBboxPatch(
        (0.022, 0.054), 0.633, 0.036,
        boxstyle="round,pad=0.0,rounding_size=0.006",
        transform=ax_bg.transAxes, facecolor=C_PILL_OK, edgecolor="none", zorder=1,
    )
    ax_bg.add_patch(pill_d)
    fig.text(
        0.338, 0.072,
        ("双起点物理机制: 按纯 C1 Pass 2 (6.0 Å) 半图 FSC 择优 (max) 自然淘汰多团块碎裂初模 (#106)，随后经 0.10 旋转对称门限盲筛锁定 D2"
         if is_zh else
         "Physical selection: picking max pure-C1 Pass-2 half-map FSC_6Å rejects fragmented C1 minima (#106) prior to the 0.10 point-group gate"),
        ha="center", va="center", fontsize=6.95, fontweight="bold", color=C_TEAL,
    )

    # =========================================================================
    # PANEL E (Bottom-Right): High-Contour Bicyclic Indole Ring (Chain A Trp92)
    # =========================================================================
    ax_e = fig.add_axes([0.674, 0.088, 0.306, 0.312])
    img_e_raw = mpimg.imread(str(OUT_TMP / "fig5_phys_trp92_103.png"))
    img_e, xe0, ye0 = _autocrop_with_white_pad(img_e_raw, pad_lr=170, pad_top=45, pad_bot=115)
    ax_e.imshow(img_e)
    ax_e.axis("off")
    fig.text(0.677, 0.418, "E.", fontsize=11.0, fontweight="bold", color=C_NAVY, va="top")
    fig.text(
        0.696, 0.418,
        "高阈值双环吲哚与主链羰基特写（A 链 Trp92，5.8σ）" if is_zh else "High-Contour Bicyclic Indole & Carbonyl Fit (Trp92, 5.8σ)",
        fontsize=10.0, fontweight="bold", color=C_TEXT, va="top",
    )
    anE = anchors["E"]
    _draw_scalebar(ax_e, img_e.shape, anE["ring"][2], 5.0, "Å", x_frac=0.06, y_frac=0.945)
    _draw_callout(ax_e, _pt(anE, "ring", xe0, ye0), (0.85, 0.88),
                  "Trp92\n(双环吲哚)" if is_zh else "Trp92\n(bicyclic indole)", C_AMBER)
    _draw_callout(ax_e, _pt(anE, "co", xe0, ye0), (0.14, 0.84),
                  "Trp92 C=O\n(5.8σ 羰基突起)" if is_zh else "Trp92 C=O\n(5.8σ bulge)", C_CORAL)
    _draw_callout(ax_e, _pt(anE, "ne1", xe0, ye0), (0.84, 0.20),
                  "吲哚 NE1" if is_zh else "Indole NE1", C_NAVY)
    fig.text(
        0.827, 0.052,
        (f"$4\\times$ 傅里叶透明网格（$5.8\\sigma$，仅显示上采样） | "
         f"Trp92 CC = {trp92['local_cc']:.3f} ({trp92['ring_mean_z']:.1f}$\\sigma$) | 56 芳香族中位 CC = {fit['arom_median_cc']:.3f}"
         if is_zh else
         f"$4\\times$ Fourier mesh ($5.8\\sigma$, display upsampling only) | "
         f"Trp92 CC = {trp92['local_cc']:.3f} ({trp92['ring_mean_z']:.1f}$\\sigma$) | 56-aromatics med. CC = {fit['arom_median_cc']:.3f}"),
        ha="center", va="bottom", fontsize=7.25, color=C_MUTED,
    )

    # Footer disclaimer
    fig.text(
        0.5, 0.011,
        ("公开数据集 EMPIAR-10335 原始微图局部与未居中单颗粒仅做显示低通滤波（图 A 标注*）；重构全程零 STAR 原点、零姿态、零参考图、零对称先验输入（仅输入 52 kDa 分子量支撑）。\n"
         "子图 C、E 的 4× 傅里叶等值网格仅用于显示上采样；刚体对接 PDB 6J6K 四聚体全程 0 原子坐标移动（代表性中位种子 #103，原生手性 +1）。"
         if is_zh else
         "Public EMPIAR-10335 raw micrograph cutout and uncentered particle patches in (A*) are low-pass filtered for visualization only; reconstruction uses zero STAR origins, poses, reference maps, or symmetry priors (scalar 52 kDa support prior only).\n"
         "4× Fourier isomeshes in (C, E) are for display upsampling only; PDB 6J6K tetramer is rigidly docked with 0 atoms moved (representative median Seed #103, native hand +1)."),
        ha="center", va="bottom", fontsize=6.9, style="italic", color=C_MUTED, linespacing=1.32,
    )

    out_png = OUT_TMP / f"fig5_v023_10335_physical_{lang}.png"
    fig.savefig(out_png, dpi=260, facecolor=C_BG)
    if lang == "en":
        out_jpg = OUT_TMP / "fig_v023_10335_blind_pdb_validation.jpg"
        Image.open(out_png).convert("RGB").save(out_jpg, quality=95, subsampling=0)
    plt.close(fig)
    print(f"[DONE] Saved {out_png} ({out_png.stat().st_size / 1024:.1f} KB)", flush=True)
    return out_png


def main() -> int:
    assets = _prepare_seed103_and_106_assets(OUT_TMP)
    meta_json = OUT_TMP / "fig5_phys_anchors.json"
    if "--compose-only" in sys.argv and meta_json.exists():
        anchors = json.loads(meta_json.read_text(encoding="utf-8"))
    else:
        anchors = render_pymol_physical_panels(OUT_TMP)
    raw_data = _load_micrograph_and_particles(assets["apix"])
    for lang in ("en", "zh"):
        compose_physical_figure(lang, anchors, assets, raw_data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
