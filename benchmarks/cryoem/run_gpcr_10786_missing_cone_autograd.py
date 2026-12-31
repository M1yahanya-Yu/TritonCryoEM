"""Experimental Class A GPCR (EMPIAR-10786) preferred-orientation 65-deg missing-cone
regularized reconstruction and continuous heterogeneity benchmark via Triton autograd."""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import time

import mrcfile
import numpy as np
import torch

from benchmarks.cryoem import empiar10786_blind_io as iog
from benchmarks.cryoem._gpcr_10786_missing_cone_ops import (
    APIX,
    ATOM_COVALENT_SIGMA_A,
    BLIND_DIR,
    COMPACT_DIR,
    D,
    D0,
    DATA,
    DEMO_A_CONE_DEG,
    DEMO_A_EVAL_HI_A,
    DEMO_A_EVAL_LO_A,
    DEMO_A_RECON_RES_A,
    DEMO_B1_RES_A,
    DEMO_B2_RES_A,
    FOV,
    GPCR_DIR,
    HINGE_SIGMA_SWEEP_DEG,
    LBFGS_HISTORY,
    LBFGS_ITERS,
    MICELLE_BAND_A,
    OLS_CAL_LO_A,
    PDB_7RMI,
    TV_LOG10_GRID,
    WIENER_LOG10_GRID,
    _bandlimit_real_3d,
    _blind_gradient_scale,
    _build_aligned_prot_and_mic_masks,
    _calibrate_pdb_to_v1_fourier_ols,
    _clear,
    _corr,
    _crop_rfft3,
    _dominant_viewing_axis_h1,
    _downsample_320_to_128,
    _estimate_acquisition_noise_var_ctf2,
    _exact_atomic_rfft3,
    _fit_marginal_3dva_lbfgs,
    _half_to_real,
    _huber_tv_3d,
    _indep_disk_2d,
    _load_v3_registration,
    _parse_7rmi_chains,
    _project_chunked,
    _read_dense_subset,
    _real_to_half,
    _recenter_disk_observations,
    _res_to_shell_floor,
    _rotated_conical_fsc_3d,
    _save_mrc,
    _spd_cholesky_solve_and_logdet,
    _sync,
    _tm_topview_axis,
    _warp_7rmi_vol_to_v3,
)
from triton_cryoem.ab_initio import evaluate_ctf
from triton_cryoem.autograd import (
    backproject_2d_to_3d,
    build_micelle_basis,
    micelle_deflate_residual,
    project_3d_to_2d,
)
from triton_cryoem.micelle import AnnularMicelleDeflator


def run_demo_a_topview(
    st1: iog.Stream, pol1: dict, view_axis: torch.Tensor,
    out_dir: pathlib.Path, device: torch.device,
    *, n_train: int = 4096, cone_deg: float = DEMO_A_CONE_DEG,
) -> dict:
    """Demo A: Real GPCR Dominant Preferred Side-View Orientation (<=25 deg, 65-deg Missing Cone).

    The viewing axis is the Half-1 dominant experimental viewing direction (top eigenvector of
    Half-1 viewing covariance, ~89 deg from the 7-TM helix axis, reflecting natural GPCR lying-flat
    preferred orientation). Half-2 files (`polished_half2.pt`, `st2`, `mask.mrc`, `emd_24572`,
    `validation_summary.json`, atomic `7RMI`) are NOT opened until AFTER all reconstructions are
    frozen and written to disk (R2-P0-10).
    """
    r_cut = _res_to_shell_floor(DEMO_A_RECON_RES_A)
    r_eval_lo = FOV / DEMO_A_EVAL_LO_A
    r_eval_hi = min(FOV / DEMO_A_EVAL_HI_A, float(r_cut))
    print(f"\n[Demo A] Real GPCR Preferred Side-View 65-deg Missing Cone (N={n_train}, recon={DEMO_A_RECON_RES_A} A/r={r_cut}, eval=[{DEMO_A_EVAL_LO_A},{DEMO_A_EVAL_HI_A}] A)", flush=True)

    # Half-1 dominant preferred viewing axis selects preferred-orientation subset only (zero Half-2/PDB access)
    vz1 = pol1["R"].float()[:, :, 2]
    cos1 = (vz1 @ view_axis).abs().numpy()
    cos_thr = math.cos(math.radians(cone_deg))
    cos_ortho = math.cos(math.radians(90.0 - cone_deg))
    cone_pool = np.where(cos1 >= cos_thr)[0]
    h1_ortho_pool = np.where(cos1 <= cos_ortho)[0]
    idx_tr = np.random.default_rng(10786701).choice(cone_pool, size=min(n_train, len(cone_pool)), replace=False)
    idx_h1o = np.random.default_rng(10786702).choice(h1_ortho_pool, size=min(1024, len(h1_ortho_pool)), replace=False)

    def _load_set(st, pol, idx):
        obs = _read_dense_subset(st, idx, device)
        R = pol["R"][idx].float().to(device).contiguous()
        S = (pol["S"][idx].float() * (D / D0)).to(device).contiguous()
        C = pol["C"][idx].clone().float().to(device).contiguous()
        C[:, 6] *= D0 / D
        return obs, R, S, C

    obs_tr, R_tr, S_tr, C_tr = _load_set(st1, pol1, idx_tr)
    obs_h1o, R_h1o, S_h1o, C_h1o = _load_set(st1, pol1, idx_h1o)

    disk, xx, yy, sh = _indep_disk_2d(r_cut, device)
    r2_2d = (xx * xx + yy * yy).double()
    # Exact continuous physical evaluation band [FOV/35.0, FOV/7.5] (R2-P0-06)
    eval_band_2d = disk & (r2_2d >= r_eval_lo * r_eval_lo) & (r2_2d <= r_eval_hi * r_eval_hi)

    def _side_cc(V_est, obs_s, R_s, S_s, C_s) -> float:
        pred_s = _project_chunked(V_est, R_s, C_s, S_s, r_cut)
        a, b = pred_s[:, eval_band_2d], obs_s[:, eval_band_2d]
        num = float((a.real * b.real + a.imag * b.imag).sum().item())
        den = float(torch.sqrt(a.abs().square().sum() * b.abs().square().sum()).item())
        return num / den if den > 0.0 else float("nan")

    with torch.no_grad():
        # Exact training-only NNLS CTF^2 acquisition noise variance (zero V1_128, zero outer-shell overflow!)
        var_sh = _estimate_acquisition_noise_var_ctf2(obs_tr, C_tr, r_cut)
        w_pix = torch.zeros((D, D // 2 + 1), device=device, dtype=torch.float32)
        w_pix[disk] = var_sh[sh[disk]].reciprocal()
        w_pix = w_pix / w_pix.sum()

        # Training-only unweighted diagonal pilot solely for initial starting point & blind scale calibration
        g_num, g_den = backproject_2d_to_3d(obs_tr, R_tr, ctf_params=C_tr, shifts=S_tr, fourier_radius_cutoff=r_cut, acc_dtype=torch.float64, return_weights=True)
        k3 = (torch.fft.fftfreq(D, device=device) * D).round().float()
        kz3, ky3, kx3 = torch.meshgrid(k3, k3, torch.arange(D // 2 + 1, device=device, dtype=torch.float32), indexing="ij")
        in_ball = (kz3 * kz3 + ky3 * ky3 + kx3 * kx3) <= float(r_cut * r_cut)
        den_med = float(torch.median(g_den[in_ball & (g_den > 0)]).item())
        v_pilot = _half_to_real(torch.where(in_ball, g_num / (g_den + den_med), torch.zeros_like(g_num)).to(torch.complex64)).float()

        huber_eps = _blind_gradient_scale(v_pilot)
        p0 = _project_chunked(_real_to_half(v_pilot), R_tr, C_tr, S_tr, r_cut)
        e_sig = float((w_pix[None] * p0.abs().square()).sum().item()) / float(len(obs_tr))
        tv0 = float(_huber_tv_3d(v_pilot, eps=huber_eps).item()) / float(D * D * D)
        l2_0 = float(v_pilot.square().mean().item())
        tv_unit_scale = e_sig / tv0
        l2_unit_scale = e_sig / l2_0

    def _run_lbfgs(reg_mode: str, lam: float, *, v_start: torch.Tensor, acc_dtype: torch.dtype) -> tuple[torch.Tensor, dict]:
        """Optimize exact observation-space noise-weighted likelihood + quadratic L2 (Wiener) or Huber-TV."""
        v = v_start.detach().clone().requires_grad_(True)
        opt = torch.optim.LBFGS([v], lr=1.0, max_iter=LBFGS_ITERS, history_size=LBFGS_HISTORY, line_search_fn="strong_wolfe")
        evals = [0]
        n_b = float(len(obs_tr))
        weights = w_pix

        def _eval_obj(v_cur: torch.Tensor) -> float:
            with torch.no_grad():
                V_h = _real_to_half(v_cur)
                tot_d = 0.0
                for i0 in range(0, len(obs_tr), 512):
                    i1 = min(len(obs_tr), i0 + 512)
                    pc = project_3d_to_2d(V_h, R_tr[i0:i1], ctf_params=C_tr[i0:i1], shifts=S_tr[i0:i1], fourier_radius_cutoff=r_cut, acc_dtype=acc_dtype)
                    dc = pc - obs_tr[i0:i1]
                    tot_d += float((weights[None] * (dc.real.square() + dc.imag.square())).sum().item()) / n_b
                if reg_mode == "wiener_l2":
                    reg_v = lam * float(v_cur.square().mean().item())
                else:
                    reg_v = lam * float(_huber_tv_3d(v_cur, eps=huber_eps).item()) / float(D * D * D)
                return tot_d + reg_v

        init_loss = _eval_obj(v)
        _sync()
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()

        def closure():
            opt.zero_grad()
            evals[0] += 1
            V_h = _real_to_half(v)
            tot_d = 0.0
            for i0 in range(0, len(obs_tr), 512):
                i1 = min(len(obs_tr), i0 + 512)
                pc = project_3d_to_2d(V_h, R_tr[i0:i1], ctf_params=C_tr[i0:i1], shifts=S_tr[i0:i1], fourier_radius_cutoff=r_cut, acc_dtype=acc_dtype)
                dc = pc - obs_tr[i0:i1]
                lc = (weights[None] * (dc.real.square() + dc.imag.square())).sum() / n_b
                tot_d += float(lc.item())
                lc.backward(retain_graph=(i1 < len(obs_tr)))
            if reg_mode == "wiener_l2":
                reg = lam * v.square().mean()
            else:
                reg = lam * (_huber_tv_3d(v, eps=huber_eps) / float(D * D * D))
            reg.backward()
            return torch.tensor(tot_d + float(reg.item()), device=device, dtype=torch.float32)

        opt.step(closure)
        _sync()
        wall_s = round(time.perf_counter() - t0, 3)
        peak_mib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
        final_loss = _eval_obj(v)
        return v.detach(), {
            "wall_s": wall_s,
            "peak_alloc_mib": peak_mib,
            "closure_evals": evals[0],
            "init_loss": round(init_loss, 6),
            "final_loss": round(final_loss, 6),
        }

    # Warmup kernels once before CV/timing
    _w = v_pilot.detach().clone().requires_grad_(True)
    ((w_pix[None] * (project_3d_to_2d(_real_to_half(_w), R_tr[:64], ctf_params=C_tr[:64], shifts=S_tr[:64], fourier_radius_cutoff=r_cut) - obs_tr[:64]).abs().square()).sum()).backward()
    _sync()

    # 1. Symmetric Half-1 CV for EXACT observation-space noise-weighted Wiener/Tikhonov baseline (R2-P0-08)
    wiener_cv = []
    best_lam_w, best_w_cc, v_wiener = None, -math.inf, None
    for log10_w in WIENER_LOG10_GRID:
        lw = l2_unit_scale * (10.0 ** log10_w)
        vw, _ = _run_lbfgs("wiener_l2", lw, v_start=v_pilot, acc_dtype=torch.float32)
        cc_o = _side_cc(_real_to_half(vw), obs_h1o, R_h1o, S_h1o, C_h1o)
        wiener_cv.append({"log10_weight": log10_w, "lam_l2": lw, "h1_ortho_cc": round(cc_o, 5)})
        if math.isfinite(cc_o) and cc_o > best_w_cc:
            best_w_cc, best_lam_w, v_wiener = cc_o, lw, vw
    if best_lam_w is None or v_wiener is None:
        raise RuntimeError("Wiener Half-1 CV failed to produce a finite candidate")
    print(f"  [Wiener Exact-W H1 CV] selected lam_l2={best_lam_w:.3e} (H1 ortho CC={best_w_cc:.5f})", flush=True)

    # 2. Symmetric Half-1 CV for L-BFGS+Huber-TV with IDENTICAL LBFGS_ITERS=32 & start v_pilot
    tv_cv = []
    best_lam_tv, best_tv_cc = None, -math.inf
    for log10_w in TV_LOG10_GRID:
        ltv = tv_unit_scale * (10.0 ** log10_w)
        vc, _ = _run_lbfgs("huber_tv", ltv, v_start=v_pilot, acc_dtype=torch.float32)
        cc_o = _side_cc(_real_to_half(vc), obs_h1o, R_h1o, S_h1o, C_h1o)
        tv_cv.append({"log10_weight": log10_w, "lam_tv": ltv, "h1_ortho_cc": round(cc_o, 5)})
        if math.isfinite(cc_o) and cc_o > best_tv_cc:
            best_tv_cc, best_lam_tv = cc_o, ltv
    if best_lam_tv is None:
        raise RuntimeError("Huber-TV Half-1 CV failed to produce a finite candidate")
    print(f"  [Huber-TV H1 CV] selected lam_tv={best_lam_tv:.3e} (H1 ortho CC={best_tv_cc:.5f})", flush=True)

    # Final timed runs (all starting identically from training-only v_pilot, BEFORE touching Half-2!)
    v_w_fin, sw_fin = _run_lbfgs("wiener_l2", best_lam_w, v_start=v_pilot, acc_dtype=torch.float64)
    v32, s32 = _run_lbfgs("huber_tv", best_lam_tv, v_start=v_pilot, acc_dtype=torch.float32)
    v64, s64 = _run_lbfgs("huber_tv", best_lam_tv, v_start=v_pilot, acc_dtype=torch.float64)

    _save_mrc(out_dir / "demo_a_7tm_wiener_exactW.mrc", v_w_fin)
    _save_mrc(out_dir / "demo_a_7tm_csr_fp32.mrc", v32)
    _save_mrc(out_dir / "demo_a_7tm_op8_fp64.mrc", v64)

    # --- STRICT POST-FIT EVALUATION ONLY: open Half-2, 7RMI registration, masks, and EMD-24572 strictly HERE (R2-P0-10) ---
    pol2 = torch.load(BLIND_DIR / "polished_half2.pt", map_location="cpu", weights_only=False)
    st2 = iog.Stream(COMPACT_DIR, BLIND_DIR, 1)
    if not st2.row_ids.equal(pol2["ids"]):
        raise RuntimeError("Half-2 compact stream row_ids mismatch with polished_half2.pt")
    vz2 = pol2["R"].float()[:, :, 2]
    cos2 = (vz2 @ view_axis).abs().numpy()
    h2_ortho_pool = np.where(cos2 <= cos_ortho)[0]
    idx_h2o = np.random.default_rng(10786703).choice(h2_ortho_pool, size=min(1024, len(h2_ortho_pool)), replace=False)
    obs_h2o, R_h2o, S_h2o, C_h2o = _load_set(st2, pol2, idx_h2o)

    V2_128 = _crop_rfft3(pol2["V"], D).to(device)
    v_h2 = _half_to_real(V2_128)
    chains_v3 = _parse_7rmi_chains()
    mask_map, mask_prot, _ = _build_aligned_prot_and_mic_masks(chains_v3, DEMO_A_EVAL_HI_A, device)
    emd_128 = None
    if (GPCR_DIR / "emd_24572.map").exists():
        with mrcfile.open(str(GPCR_DIR / "emd_24572.map"), permissive=True) as m:
            emd_7r = _downsample_320_to_128(m.data, is_mask=False).to(device)
        emd_128 = _warp_7rmi_vol_to_v3(emd_7r)

    tm_axis_v3 = _tm_topview_axis(chains_v3)
    angle_to_tm_deg = round(math.degrees(math.acos(min(1.0, abs(float((view_axis @ tm_axis_v3).item()))))), 2)

    def _eval(v_est: torch.Tensor) -> dict:
        with torch.no_grad():
            Ve = _real_to_half(v_est)
            fsc = _rotated_conical_fsc_3d(Ve, V2_128, view_axis, r_cut, cone_deg=cone_deg)
            out = {
                "cc_map_mask_vs_half2": round(_corr(v_est, v_h2, mask_map), 4),
                "cc_prot_mask_vs_half2": round(_corr(v_est, v_h2, mask_prot), 4),
                "cc_heldout_h2_ortho": round(_side_cc(Ve, obs_h2o, R_h2o, S_h2o, C_h2o), 5),
                "mean_cone_fsc": fsc["mean_cone_fsc"],
                "mean_samp_fsc": fsc["mean_samp_fsc"],
                "mean_all_fsc": fsc["mean_all_fsc"],
                "valid_cone_shells": fsc["valid_cone_shells_in_band"],
                "res05_cone_A": fsc["res05_cone_A"],
                "res05_all_A": fsc["res05_all_A"],
            }
            if emd_128 is not None:
                out["cc_map_mask_vs_emd24572"] = round(_corr(v_est, emd_128, mask_map), 4)
                out["cc_prot_mask_vs_emd24572"] = round(_corr(v_est, emd_128, mask_prot), 4)
            return out

    h2_ref_ortho_cc = round(_side_cc(V2_128, obs_h2o, R_h2o, S_h2o, C_h2o), 5)
    m_w = {**sw_fin, **_eval(v_w_fin)}
    m32 = {**s32, **_eval(v32)}
    m64 = {**s64, **_eval(v64)}
    for nm, mm in [("Wiener (ExactW)", m_w), ("CSR FP32", m32), ("Op-8 FP64", m64)]:
        print(f"  {nm:16s}: CC_prot_H2={mm['cc_prot_mask_vs_half2']} | CC_map_H2={mm['cc_map_mask_vs_half2']} | CC_EMD={mm.get('cc_map_mask_vs_emd24572')} | cone_FSC={mm['mean_cone_fsc']} | ortho_CC={mm['cc_heldout_h2_ortho']} | wall={mm.get('wall_s', 0)}s", flush=True)
    print(f"  {'H2 Ref Bench':16s}: ortho_CC={h2_ref_ortho_cc} | angle(view_axis, 7TM)={angle_to_tm_deg} deg", flush=True)
    del pol2, st2
    return {
        "sampling_design_note": "Half-1 dominant preferred side-view axis (<=25 deg, 65 deg missing cone, ~89 deg from 7-TM helix axis); Half-2 and aligned evaluation references opened strictly post-fit.",
        "view_axis_v3": [round(x, 4) for x in view_axis.tolist()],
        "angle_view_axis_to_7tm_deg": angle_to_tm_deg,
        "recon_res_A": DEMO_A_RECON_RES_A,
        "eval_band_A": [DEMO_A_EVAL_LO_A, DEMO_A_EVAL_HI_A],
        "huber_eps_blind": round(huber_eps, 6),
        "cone_pool_h1": int(len(cone_pool)),
        "n_train": int(len(idx_tr)),
        "h2_ref_ortho_cc_benchmark": h2_ref_ortho_cc,
        "wiener_h1_cv": wiener_cv,
        "tv_h1_cv": tv_cv,
        "wiener_exactW": m_w,
        "csr_fp32": m32,
        "op8_fp64": m64,
    }


def run_demo_b1_full_real_3dva(
    st1: iog.Stream, st2: iog.Stream, pol1: dict, pol2: dict,
    device: torch.device, *, k_modes: int = 2,
) -> dict:
    """Pure real GPCR full-stack (29,963/half) 12.0 A split-half 3DVA with exact Gaussian marginal NLL."""
    r_cut = _res_to_shell_floor(DEMO_B1_RES_A)
    print(f"\n[Demo B1] Pure Real GPCR Full-Stack (N={st1.N}/half, {DEMO_B1_RES_A} A/r={r_cut}, K={k_modes}, full-batch L-BFGS)", flush=True)
    disk, xx, yy, sh = _indep_disk_2d(r_cut, device)
    kx_al, ky_al = xx[disk].contiguous(), yy[disk].contiguous()
    sh_al = sh[disk]
    J = int(disk.sum().item())

    def _prep_full(st, pol):
        N = st.N
        V_self = _crop_rfft3(pol["V"], D).to(device)
        R = pol["R"].float().to(device).contiguous()
        S = (pol["S"].float() * (D / D0)).to(device).contiguous()
        C = pol["C"].clone().float().to(device).contiguous()
        C[:, 6] *= D0 / D

        k = st.count_for_radius(D // 2 - 2)
        x = st.tbl["kx"][:k].long()
        y = st.tbl["ky"][:k].long()
        idx_flat = ((y % D) * (D // 2 + 1) + x).to(device)
        pos = torch.where((x == 0) & (y > 0))[0]
        neg_idx = (((-y[pos]) % D) * (D // 2 + 1)).to(device)
        pos = pos.to(device)

        res_disk = torch.empty((N, J), dtype=torch.complex64, device=device)
        var_acc = torch.zeros((D,), device=device, dtype=torch.float64)
        cnt_acc = torch.zeros((D,), device=device, dtype=torch.float64)
        with torch.no_grad():
            for i0 in range(0, N, 2048):
                i1 = min(N, i0 + 2048)
                b = st.read_compact_batch(i0, i1, k, device)
                tmp = torch.zeros((i1 - i0, D * (D // 2 + 1)), dtype=torch.complex64, device=device)
                tmp.index_copy_(1, idx_flat, b)
                tmp.index_copy_(1, neg_idx, b.index_select(1, pos).conj_physical())
                tmp[:, 0] = 0
                obs_b = tmp.view(-1, D, D // 2 + 1)[:, disk]
                obs_b_c = _recenter_disk_observations(obs_b, S[i0:i1], kx_al, ky_al)
                base_b = project_3d_to_2d(V_self, R[i0:i1], ctf_params=C[i0:i1], shifts=None, fourier_radius_cutoff=r_cut)[:, disk]
                d_b = obs_b_c - base_b
                res_disk[i0:i1] = d_b
                d2 = d_b.to(torch.complex128).abs().square()
                var_acc.scatter_add_(0, sh_al, d2.sum(dim=0))
                cnt_acc.scatter_add_(0, sh_al, torch.full((J,), 2.0 * (i1 - i0), dtype=torch.float64, device=device))
            valid = cnt_acc > 0
            var_sh = torch.full((D,), float("nan"), dtype=torch.float64, device=device)
            var_sh[valid] = var_acc[valid] / cnt_acc[valid]
            if not (torch.isfinite(var_sh[valid]).all() and (var_sh[valid] > 0).all()):
                raise RuntimeError("Invalid B1 effective residual shell variance")
            var_sh = var_sh.float()
            w_al = var_sh[sh_al].reciprocal()
            sqrt_w = w_al.sqrt()
            defl = AnnularMicelleDeflator(V_self, kx_al, ky_al, w_al, d0=D, fov=FOV, band_A=MICELLE_BAND_A)
            r_raw = res_disk * sqrt_w[None, :]
            r_defl = torch.empty_like(r_raw)
            for i0 in range(0, N, 4096):
                i1 = min(N, i0 + 4096)
                qr, qi, _ = build_micelle_basis(defl, C[i0:i1], sqrt_weights=sqrt_w, dtype=torch.float32)
                r_defl[i0:i1] = micelle_deflate_residual(r_raw[i0:i1], defl, C[i0:i1], basis=(qr, qi), sqrt_weights=sqrt_w)
        return dict(V_self=V_self, R=R, C=C, sqrt_w=sqrt_w, defl=defl, r_raw=r_raw, r_defl=r_defl)

    h1 = _prep_full(st1, pol1)
    h2 = _prep_full(st2, pol2)

    fitted = {}
    for arm, use_d in [("plain_l2", False), ("micelle_deflated", True)]:
        r1 = h1["r_defl"] if use_d else h1["r_raw"]
        r2 = h2["r_defl"] if use_d else h2["r_raw"]
        U1, _, st_1 = _fit_marginal_3dva_lbfgs(r1, h1["R"], h1["C"], h1["sqrt_w"], disk, h1["defl"], k_modes=k_modes, r_cut=r_cut, use_deflation=use_d, seed=801)
        U2, _, st_2 = _fit_marginal_3dva_lbfgs(r2, h2["R"], h2["C"], h2["sqrt_w"], disk, h2["defl"], k_modes=k_modes, r_cut=r_cut, use_deflation=use_d, seed=802)
        fitted[arm] = (U1, U2, st_1, st_2)

    null_U2s = []
    for rep_i in range(4):
        perm = torch.randperm(len(h2["R"]), generator=torch.Generator(device=device).manual_seed(900 + rep_i), device=device)
        U2n, _, _ = _fit_marginal_3dva_lbfgs(h2["r_defl"], h2["R"][perm], h2["C"], h2["sqrt_w"], disk, h2["defl"], k_modes=k_modes, r_cut=r_cut, use_deflation=True, seed=802)
        null_U2s.append(U2n)

    # --- Post-fit evaluation ONLY (aligned native `c1_blind_v3` masks) ---
    chains_v3 = _parse_7rmi_chains()
    _, mask_prot, mask_mic = _build_aligned_prot_and_mic_masks(chains_v3, DEMO_B1_RES_A, device)
    mp = mask_prot >= 0.5
    v_prot = float(mask_prot.sum().item())
    v_mic = float(mask_mic.sum().item())

    def _subspace_sv(Ua: torch.Tensor, Ub: torch.Tensor) -> list[float]:
        Qa, _ = torch.linalg.qr(Ua[:, mp].T.detach().cpu().double())
        Qb, _ = torch.linalg.qr(Ub[:, mp].T.detach().cpu().double())
        return [round(float(x), 4) for x in torch.linalg.svdvals(Qa.T @ Qb).tolist()]

    out = {
        "res_A": DEMO_B1_RES_A,
        "r_cut": r_cut,
        "k_modes": k_modes,
        "exact_marginal_nll_tau": 1.0,
        "eval_mask_voxels": {"prot": int(v_prot), "micelle_halo": int(v_mic)},
    }
    for arm, (U1, U2, st_1, st_2) in fitted.items():
        with torch.no_grad():
            ep1, em1 = float((U1.square() * mask_prot[None]).sum()), float((U1.square() * mask_mic[None]).sum())
            ep2, em2 = float((U2.square() * mask_prot[None]).sum()), float((U2.square() * mask_mic[None]).sum())
            sv = _subspace_sv(U1, U2)
        out[arm] = {
            "stats_h1": st_1,
            "stats_h2": st_2,
            "e_prot_over_e_mic": [round(ep1 / em1, 4) if em1 > 0 else None, round(ep2 / em2, 4) if em2 > 0 else None],
            "mean_density_prot_over_mic": [
                round((ep1 / v_prot) / (em1 / v_mic), 4) if em1 > 0 else None,
                round((ep2 / v_prot) / (em2 / v_mic), 4) if em2 > 0 else None,
            ],
            "split_half_prot_sv": sv,
        }
        print(f"  [B1 {arm:16s}] E_prot/E_mic={out[arm]['e_prot_over_e_mic']} | dens_prot/mic={out[arm]['mean_density_prot_over_mic']} | sv={sv} | wall={st_1['wall_s']}+{st_2['wall_s']}s", flush=True)

    U1_defl = fitted["micelle_deflated"][0]
    null_svs = [_subspace_sv(U1_defl, Un) for Un in null_U2s]
    out["exploratory_orientation_perm_null_4reps_sv"] = null_svs
    out["exploratory_orientation_perm_null_sv_mean"] = [round(float(np.mean([r[k] for r in null_svs])), 4) for k in range(k_modes)]
    print(f"  [B1 perm_null (4x)   ] mean_sv={out['exploratory_orientation_perm_null_sv_mean']} | reps={null_svs}", flush=True)
    del h1, h2, fitted, null_U2s
    _clear()
    return out


@torch.no_grad()
def _exact_nonlinear_hinge_2d_slices(
    g_xyz_A: np.ndarray,
    pivot_A: np.ndarray,
    hinge_ax: np.ndarray,
    thetas_rad: np.ndarray,
    R: torch.Tensor,
    C: torch.Tensor,
    kx_al: torch.Tensor,
    ky_al: torch.Tensor,
    alpha_ols: float,
    device: torch.device,
) -> torch.Tensor:
    """Exact continuous atomic Fourier Slice Theorem for per-particle nonlinear rigid rotation theta_i.

    Constructs rotated coordinates directly as `g0_vox + delta_rot / APIX` for exact zero-angle cancellation.
    """
    N = len(thetas_rad)
    J = len(kx_al)
    box_center_A = 0.5 * FOV
    g_rel = torch.from_numpy((g_xyz_A - pivot_A[None, :]).astype(np.float32)).to(device)
    g0_vox = torch.from_numpy(((g_xyz_A - box_center_A) / APIX).astype(np.float32)).to(device)
    ax_t = torch.from_numpy(hinge_ax.astype(np.float32)).to(device)
    K_mat = torch.tensor(
        [[0.0, -ax_t[2], ax_t[1]], [ax_t[2], 0.0, -ax_t[0]], [-ax_t[1], ax_t[0], 0.0]],
        device=device, dtype=torch.float32,
    )
    K2_mat = K_mat @ K_mat

    coords = torch.stack((kx_al, ky_al), dim=-1).float()
    r2_2d = kx_al.float().square() + ky_al.float().square()
    sigma_vox = ATOM_COVALENT_SIGMA_A / APIX
    gauss_2d = torch.exp(-0.5 * (2.0 * math.pi * sigma_vox / float(D)) ** 2 * r2_2d)
    k_xy_scale = (-2.0 * math.pi / float(D)) * coords

    th_t = torch.from_numpy(thetas_rad.astype(np.float32)).to(device)
    out = torch.empty((N, J), device=device, dtype=torch.complex64)
    for i0 in range(0, N, 64):
        i1 = min(N, i0 + 64)
        B = i1 - i0
        th_b = th_t[i0:i1]
        # Exact displacement delta_R = sin(th)*K + (1 - cos(th))*K^2 -> exact 0 at th == 0!
        dR = torch.sin(th_b)[:, None, None] * K_mat[None] + (1.0 - torch.cos(th_b))[:, None, None] * K2_mat[None]
        g_rot_vox = g0_vox[None, :, :] + torch.einsum("bij,aj->bai", dR, g_rel) / float(APIX)
        R_xy = R[i0:i1, :, :2].transpose(1, 2)
        xy_rot = torch.einsum("bdk,bak->bad", R_xy, g_rot_vox)
        xy_0 = torch.einsum("bdk,ak->bad", R_xy, g0_vox)
        acc_re = torch.zeros((B, J), device=device, dtype=torch.float32)
        acc_im = torch.zeros((B, J), device=device, dtype=torch.float32)
        n_atoms = g0_vox.shape[0]
        for a0 in range(0, n_atoms, 512):
            a1 = min(n_atoms, a0 + 512)
            ph_r = torch.einsum("jd,bad->bja", k_xy_scale, xy_rot[:, a0:a1, :])
            ph_0 = torch.einsum("jd,bad->bja", k_xy_scale, xy_0[:, a0:a1, :])
            acc_re += (torch.cos(ph_r) - torch.cos(ph_0)).sum(dim=-1)
            acc_im += (torch.sin(ph_r) - torch.sin(ph_0)).sum(dim=-1)
        ctf_b = evaluate_ctf(C[i0:i1], coords, D).float()
        fac = alpha_ols * ctf_b * gauss_2d[None, :]
        out[i0:i1] = torch.complex(fac * acc_re, fac * acc_im)
    return out


def run_demo_b2_real_bg_spikein(
    st1: iog.Stream, pol1: dict, chains: dict[str, np.ndarray],
    out_dir: pathlib.Path, device: torch.device,
    *, n_particles: int = 4096,
) -> dict:
    """Real GPCR + Real Micelle Bg + Exact Nonlinear 7RMI G-Protein Rigid Hinge Sweep (Fourier-Band OLS)."""
    r_cut = _res_to_shell_floor(DEMO_B2_RES_A)
    r_hi_phys = FOV / DEMO_B2_RES_A
    print(f"\n[Demo B2] Real GPCR + Real Micelle Bg + Exact Nonlinear 7RMI Hinge Sweep sigma={HINGE_SIGMA_SWEEP_DEG} deg (N={n_particles}, {DEMO_B2_RES_A} A/r={r_cut})", flush=True)

    idx = np.random.default_rng(10786801).choice(st1.N, size=min(n_particles, st1.N), replace=False)
    obs = _read_dense_subset(st1, idx, device)
    R = pol1["R"][idx].float().to(device).contiguous()
    S = (pol1["S"][idx].float() * (D / D0)).to(device).contiguous()
    C = pol1["C"][idx].clone().float().to(device).contiguous()
    C[:, 6] *= D0 / D
    V1_128 = _crop_rfft3(pol1["V"], D).to(device)

    disk, xx, yy, sh = _indep_disk_2d(r_cut, device)
    kx_al, ky_al = xx[disk].contiguous(), yy[disk].contiguous()
    sh_al = sh[disk]

    # --- Synthetic Experiment Generator Construction (strictly external to blind recovery!) ---
    all_xyz = np.concatenate(list(chains.values()), axis=0)
    g_xyz = np.concatenate([chains[c] for c in ("A", "B", "G")], axis=0)
    pivot = 0.5 * (chains["R"].mean(0) + chains["A"].mean(0))
    vec_rg = chains["A"].mean(0) - chains["R"].mean(0)
    vec_rg /= np.linalg.norm(vec_rg)
    tm_ax = _tm_topview_axis(chains).numpy().astype(np.float64)
    if np.linalg.matrix_rank(np.stack([vec_rg, tm_ax])) < 2:
        raise RuntimeError("Degenerate hinge axis: receptor-G-protein vector collinear with TM axis")
    hinge_ax = np.cross(vec_rg, tm_ax)
    hinge_ax /= np.linalg.norm(hinge_ax)

    # Exact physical Fourier-band OLS calibration strictly inside [15.0, 8.3] A (R2-P0-06)
    V_pdb_static = _exact_atomic_rfft3(all_xyz, r_hi_phys, device)
    alpha_ols, band_fsc = _calibrate_pdb_to_v1_fourier_ols(V_pdb_static, V1_128, OLS_CAL_LO_A, DEMO_B2_RES_A)

    K_np = np.array([[0.0, -hinge_ax[2], hinge_ax[1]], [hinge_ax[2], 0.0, -hinge_ax[0]], [-hinge_ax[1], hinge_ax[0], 0.0]])
    def _rot_np(rad): return np.eye(3) + math.sin(rad) * K_np + (1.0 - math.cos(rad)) * (K_np @ K_np)
    dth = math.radians(0.5)
    V_tan = (
        _exact_atomic_rfft3((g_xyz - pivot) @ _rot_np(+dth).T + pivot, float(r_cut), device)
        - _exact_atomic_rfft3((g_xyz - pivot) @ _rot_np(-dth).T + pivot, float(r_cut), device)
    ) * (alpha_ols / (2.0 * dth))
    u_tangent_ref = _half_to_real(V_tan).float()

    with torch.no_grad():
        obs_c_disk = _recenter_disk_observations(obs[:, disk], S, kx_al, ky_al)
        base_c = _project_chunked(V1_128, R, C, None, r_cut)[:, disk]
        res_bg_disk = obs_c_disk - base_c
        d2 = res_bg_disk.to(torch.complex128).abs().square()
        var_acc = torch.zeros((D,), device=device, dtype=torch.float64)
        cnt_acc = torch.zeros((D,), device=device, dtype=torch.float64)
        var_acc.scatter_add_(0, sh_al, d2.sum(dim=0))
        cnt_acc.scatter_add_(0, sh_al, torch.full((len(sh_al),), 2.0 * len(idx), dtype=torch.float64, device=device))
        valid = cnt_acc > 0
        var_sh = torch.full((D,), float("nan"), dtype=torch.float64, device=device)
        var_sh[valid] = var_acc[valid] / cnt_acc[valid]
        if not (torch.isfinite(var_sh[valid]).all() and (var_sh[valid] > 0).all()):
            raise RuntimeError("Invalid B2 effective residual shell variance")
        var_sh = var_sh.float()
        w_al = var_sh[sh_al].reciprocal()
        sqrt_w = w_al.sqrt()

        defl = AnnularMicelleDeflator(V1_128, kx_al, ky_al, w_al, d0=D, fov=FOV, band_A=MICELLE_BAND_A)
        q_re, q_im, _ = build_micelle_basis(defl, C, sqrt_weights=sqrt_w, dtype=torch.float32)

        r_real_bg = res_bg_disk * sqrt_w[None, :]
        r_real_defl = micelle_deflate_residual(r_real_bg, defl, C, basis=(q_re, q_im), sqrt_weights=sqrt_w)
        mic_removed_frac = 1.0 - float(r_real_defl.abs().square().sum().item() / r_real_bg.abs().square().sum().item())
        bg_rms = float(torch.sqrt(r_real_bg.abs().square().sum(dim=-1).mean()).item())

        g_z = torch.Generator().manual_seed(10786802)
        z_true = torch.randn((len(idx),), generator=g_z, dtype=torch.float32).to(device)

    print(
        f"  [B2 Calib] Exact Fourier-band [{OLS_CAL_LO_A},{DEMO_B2_RES_A}] A OLS: alpha={alpha_ols:.5f}, band_FSC={band_fsc:.4f} "
        f"| Pi_n (centered) strips {100*mic_removed_frac:.2f}% real residual",
        flush=True,
    )

    raw_results = {}
    for sig_deg in HINGE_SIGMA_SWEEP_DEG:
        thetas_rad = (math.radians(sig_deg) * z_true).cpu().numpy()
        delta_2d = _exact_nonlinear_hinge_2d_slices(
            g_xyz, pivot, hinge_ax, thetas_rad, R, C, kx_al, ky_al, alpha_ols, device,
        )
        r_spike = r_real_bg + delta_2d * sqrt_w[None, :]
        sig_rms = float(torch.sqrt((delta_2d * sqrt_w[None, :]).abs().square().sum(dim=-1).mean()).item())
        with torch.no_grad():
            r_spike_defl = micelle_deflate_residual(r_spike, defl, C, basis=(q_re, q_im), sqrt_weights=sqrt_w)

        U_plain, z_plain, st_plain = _fit_marginal_3dva_lbfgs(
            r_spike, R, C, sqrt_w, disk, defl, k_modes=1, r_cut=r_cut, use_deflation=False, seed=10786899,
        )
        U_defl, z_defl, st_defl = _fit_marginal_3dva_lbfgs(
            r_spike_defl, R, C, sqrt_w, disk, defl, k_modes=1, r_cut=r_cut, use_deflation=True, seed=10786899,
        )
        raw_results[sig_deg] = (sig_rms / bg_rms, U_plain[0], z_plain[:, 0], st_plain, U_defl[0], z_defl[:, 0], st_defl)
        if sig_deg == 3.0:
            _save_mrc(out_dir / "demo_b2_u_tangent_ref.mrc", u_tangent_ref)
            _save_mrc(out_dir / "demo_b2_plain_sigma3deg.mrc", U_plain[0])
            _save_mrc(out_dir / "demo_b2_defl_sigma3deg.mrc", U_defl[0])

    # --- Post-fit evaluation ONLY (aligned native `c1_blind_v3` atomic half-max protein mask) ---
    _, mask_prot, _ = _build_aligned_prot_and_mic_masks(chains, DEMO_B2_RES_A, device)

    sweep_out = {}
    for sig_deg, (snr_ratio, u_p, z_p, st_p, u_d, z_d, st_d) in raw_results.items():
        plain_m = {
            **st_p,
            "z_corr": round(abs(_corr(z_p, z_true)), 4),
            "mode_cc_full": round(abs(_corr(u_p, u_tangent_ref)), 4),
            "mode_cc_protein_mask": round(abs(_corr(u_p, u_tangent_ref, mask_prot)), 4),
        }
        defl_m = {
            **st_d,
            "z_corr": round(abs(_corr(z_d, z_true)), 4),
            "mode_cc_full": round(abs(_corr(u_d, u_tangent_ref)), 4),
            "mode_cc_protein_mask": round(abs(_corr(u_d, u_tangent_ref, mask_prot)), 4),
        }
        sweep_out[f"sigma_{sig_deg:.1f}deg"] = {
            "sigma_theta_deg": sig_deg,
            "physical_sig_rms_over_bg_rms": round(snr_ratio, 5),
            "plain_l2": plain_m,
            "micelle_deflated": defl_m,
        }
        print(
            f"  [B2 sigma={sig_deg:.1f} deg | sig/bg={snr_ratio:.4f}] "
            f"Plain: |r|={plain_m['z_corr']}, CC_prot={plain_m['mode_cc_protein_mask']} | "
            f"Pi_n: |r|={defl_m['z_corr']}, CC_prot={defl_m['mode_cc_protein_mask']}",
            flush=True,
        )

    return {
        "generator_note": "Synthetic continuous atomic nonlinear rigid hinge calibrated via [15.0, 8.3] A OLS; recovery is strictly blind linear Gaussian marginal 3DVA.",
        "n_particles": int(len(idx)),
        "res_A": DEMO_B2_RES_A,
        "r_cut": r_cut,
        "ols_band_A": [OLS_CAL_LO_A, DEMO_B2_RES_A],
        "ols_scale_alpha": round(alpha_ols, 6),
        "ols_band_fsc": round(band_fsc, 4),
        "latent_prior": "exact i.i.d. N(0, 1), exact Gaussian marginal NLL (tau=1.0)",
        "real_bg_micelle_energy_removed_pct": round(100.0 * mic_removed_frac, 3),
        "physical_angle_sweep": sweep_out,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, default=DATA / "overnight_20261229" / "track2_v4_clean_gpcr")
    ap.add_argument("--only", choices=("all", "a", "b1", "b2"), default="all")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    out_json = args.out / f"track2_v4_{args.only}_results.json"

    t0 = time.perf_counter()
    device = torch.device("cuda")
    print(f"=== Track 2 v4 (Astra-Audited Zero-Magic): Real GPCR Autograd Suite on {torch.cuda.get_device_name(device)} ===", flush=True)

    pol1 = torch.load(BLIND_DIR / "polished_half1.pt", map_location="cpu", weights_only=False)
    st1 = iog.Stream(COMPACT_DIR, BLIND_DIR, 0)
    if not st1.row_ids.equal(pol1["ids"]):
        raise RuntimeError("Half-1 compact stream row_ids mismatch with polished_half1.pt")

    rep: dict = {
        "requested": args.only,
        "complete": False,
        "device": torch.cuda.get_device_name(device),
        "dataset": "EMPIAR-10786 (NK1R-miniGs/q70 Class A GPCR)",
    }
    if args.only in ("all", "a"):
        # Half-2 and aligned 7RMI/EMD references are NOT opened here; loaded strictly post-fit inside run_demo_a_topview!
        view_axis = _dominant_viewing_axis_h1(pol1["R"])
        rep["demo_a_preferred_sideview_missing_cone"] = run_demo_a_topview(st1, pol1, view_axis, args.out, device)
        _clear()
    if args.only in ("all", "b1"):
        pol2 = torch.load(BLIND_DIR / "polished_half2.pt", map_location="cpu", weights_only=False)
        st2 = iog.Stream(COMPACT_DIR, BLIND_DIR, 1)
        if not st2.row_ids.equal(pol2["ids"]):
            raise RuntimeError("Half-2 compact stream row_ids mismatch with polished_half2.pt")
        rep["demo_b1_full_real_3dva_12A"] = run_demo_b1_full_real_3dva(st1, st2, pol1, pol2, device)
        del pol2, st2
        _clear()
    if args.only in ("all", "b2"):
        chains = _parse_7rmi_chains()
        rep["demo_b2_real_bg_7rmi_hinge_sweep"] = run_demo_b2_real_bg_spikein(st1, pol1, chains, args.out, device)
        _clear()

    rep["complete"] = True
    rep["total_wall_s"] = round(time.perf_counter() - t0, 2)
    out_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\n[Track 2 v4 DONE] Saved {out_json} in {rep['total_wall_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
