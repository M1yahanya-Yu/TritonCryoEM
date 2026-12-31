"""Universal Stage 0 v4 Centering Driver (Repo float32/complex64 Standard).

Directly reuses tested primitives from `stage0b_universal` (`N_TRAIN_CAP`, `EM_ITERS`, `EVAL_CHUNK`,
`COARSE_STEP_PX`, `FINE_STEP_PX`, `_clear`, `_solve_finite_grid_eb_sigma`),
`exp_direction_a` (`make_shift_grid`, `templates_to_cartesian_2d`, `_save_2d_mosaic`), and
`triton_cryoem` (`evaluate_ctf`, `protein_diameter_angstrom`), using the repository's standard
`float32` / `complex64` GPU precision throughout.
"""
from __future__ import annotations

import heapq
import json
import math
import pathlib
import time

import numpy as np
import torch

from triton_cryoem._polar_stage0_primitives import (
    COARSE_STEP_PX,
    EM_ITERS,
    EVAL_CHUNK,
    FINE_STEP_PX,
    N_TRAIN_CAP,
    _clear,
    _save_2d_mosaic,
    _solve_finite_grid_eb_sigma,
    make_shift_grid,
    templates_to_cartesian_2d,
)
from triton_cryoem.ab_initio import evaluate_ctf
from triton_cryoem.protein_size import protein_diameter_angstrom
from triton_cryoem.harmonic_stage0 import (
    F32_TINY,
    Stage0V4State,
    _checked_shell_ids,
    _knot_signal_tau,
    _require_real_tensor,
    _validate_obs_ctf,
    _validate_shifts,
    _validate_variances,
    analytic_bessel_disk_overlap,
    fit_unexplained_signal_var_mle,
    init_split_templates_from_data,
    run_harmonic_em_block_v4,
    shell_disk_indep_mask_2d,
)

VAL_FRAC_DENOM = 8  # Canonical 1/8 internal held-out validation denominator


def _checked_stage0_stack(
    obs: torch.Tensor,
    ct: torch.Tensor,
    shifts: torch.Tensor | None = None,
) -> int:
    if not isinstance(obs, torch.Tensor) or not torch.is_complex(obs) or obs.ndim != 3 or obs.shape[0] < 1:
        raise ValueError("Invalid observation stack")
    n, d, width = obs.shape
    if d < 4 or d % 2 or width != d // 2 + 1 or not bool(torch.isfinite(obs).all()):
        raise ValueError("Invalid or non-finite rFFT observation stack")
    ct32 = _require_real_tensor(ct, "ct", 2)
    if ct32.shape != (n, 9) or ct.device != obs.device:
        raise ValueError("CTF stack shape or device mismatch")
    valid_ct = (ct32[:, 3] > 0.0) & (ct32[:, 6] > 0.0) & (ct32[:, 5] >= 0.0) & (ct32[:, 5] <= 1.0) & (ct32[:, 7] >= 0.0)
    if not bool(valid_ct.all()):
        raise ValueError("Invalid physical CTF parameters")
    if shifts is not None:
        _validate_shifts(shifts)
        if shifts.shape != (n, 2):
            raise ValueError("Posterior shift shape mismatch")
    return int(d)


def solve_eb_shift_sigma_v4(grid_yx: torch.Tensor, target_r2: float) -> float:
    r2 = _validate_shifts(grid_yx).detach().cpu()
    if not math.isfinite(target_r2) or target_r2 < 0.0:
        raise ValueError("Invalid posterior second moment")
    rmax = float(r2.max().item())
    if target_r2 > rmax * 1.0001:
        raise ValueError("EB moment outside lattice support")
    return float(_solve_finite_grid_eb_sigma(grid_yx, target_r2))


def _select_candidate(
    candidates: list[tuple[str, Stage0V4State, int]],
) -> tuple[str, Stage0V4State, int]:
    if not candidates:
        raise RuntimeError("Empty candidate ladder")
    for _, st, _ in candidates:
        if not math.isfinite(st.val_excess_logp):
            raise RuntimeError("Non-finite validation score")
    best_i = max(range(len(candidates)), key=lambda i: (float(candidates[i][1].val_excess_logp), -i))
    return candidates[best_i]


def _solve_2param_profile_mle_shell(
    a_flat: torch.Tensor,
    p_flat: torch.Tensor,
    rel_obj_tol: float = 1.0e-7,
    max_splits: int = 512,
) -> tuple[float, float, bool]:
    """2-parameter profile MLE for Y_i ~ CN(0, nu + a_i tau) on a rank-2 shell."""
    a_d = _require_real_tensor(a_flat, "a_flat", 1).double()
    p_d = _require_real_tensor(p_flat, "p_flat", 1).double()
    if a_d.shape != p_d.shape or not bool((a_d >= 0.0).all() and (p_d >= 0.0).all()):
        raise ValueError("Invalid squared CTF or observed shell power")
    p_mean = float(p_d.mean().item())
    if not (math.isfinite(p_mean) and p_mean > F32_TINY):
        raise ValueError("Observed shell mean power must be finite and positive")

    if float((p_d.max() - p_d.min()).item()) == 0.0:
        return float(p_d[0].item()), 0.0, False
    if float(a_d.max().item()) == 0.0:
        return p_mean, 0.0, False

    a_mean = float(a_d.mean().item())
    b = a_d / a_mean
    q = p_d / p_mean
    zero_b = a_d == 0.0
    has_zero_b = bool(zero_b.any())
    n_tot = int(len(a_d))

    if has_zero_b:
        pos_b = ~zero_b
        if not bool((p_d[zero_b] > 0.0).any()):
            return 0.0, float((p_d[pos_b] / a_d[pos_b]).mean().item()), True
        s0_q = float(q[zero_b].sum().item())
        n0 = int(zero_b.sum().item())
        c0 = float(torch.log(b[pos_b]).sum().item()) / float(n_tot) + math.log(s0_q / float(n_tot))
        exp_arg = c0 / (1.0 - float(n0) / float(n_tot))
        z_min = 1.0 if exp_arg >= 0.0 else min(1.0, max(math.exp(max(exp_arg, -700.0)), 1e-30))
        b_min_pos = float(b[pos_b].min().item())
    else:
        z_min = 0.0
        b_min_pos = float(b.min().item())
    x_scale = 1.0 / float(b.max().item())

    def _ab_x(xv: float) -> tuple[float, float, float]:
        inv_v = 1.0 / (1.0 + b * xv)
        q_inv = q * inv_v
        s_v = float(q_inv.mean().item())
        return float(torch.log1p(b * xv).mean().item()), math.log(s_v), -float((q_inv * b * inv_v).mean().item()) / s_v

    def _ab_z(zv: float) -> tuple[float, float, float]:
        v = zv + b
        inv_v = 1.0 / v
        sc = float(inv_v.max().item())
        w = inv_v / sc
        s_n = float((q * w).mean().item())
        return float(torch.log(v).mean().item()), math.log(s_n) + math.log(sc), -(float((q * w.square()).mean().item()) / s_n) * sc

    def _grad_x(xv: float) -> float:
        inv_v = 1.0 / (1.0 + b * xv)
        q_inv = q * inv_v
        return float((b * inv_v).mean().item()) - float((q_inv * b * inv_v).sum().item()) / float(q_inv.sum().item())

    def _grad_z(zv: float) -> float:
        inv_v = 1.0 / (zv + b)
        sc = float(inv_v.max().item())
        w = inv_v / sc
        return float(inv_v.mean().item()) - (float((q * w.square()).sum().item()) / float((q * w).sum().item())) * sc

    def _profile_lower_bound(lo: float, hi: float, alo: float, ahi: float, mid: float, bm: float, bpm: float) -> float:
        original = min(alo + bm + bpm * (lo - mid), ahi + bm + bpm * (hi - mid))
        slope = (1.0 + mid) * bpm + 1.0
        n_lo = alo + bm + math.log1p(mid) - math.log1p(lo) + slope * ((lo - mid) / (1.0 + lo))
        n_hi = ahi + bm + math.log1p(mid) - math.log1p(hi) + slope * ((hi - mid) / (1.0 + hi))
        normalized = min(n_lo, n_hi)
        return original if not math.isfinite(normalized) else max(original, normalized)

    def _box_x(lo: float, hi: float, alo: float, ahi: float):
        mid = (math.exp(0.5 * (math.log(lo + x_scale) + math.log(hi + x_scale))) - x_scale) if (hi - lo > 4.0 * (lo + x_scale)) else (lo + 0.5 * (hi - lo))
        if not (lo < mid < hi):
            mid = lo + 0.5 * (hi - lo)
        am, bm, bpm = _ab_x(mid)
        return _profile_lower_bound(lo, hi, alo, ahi, mid, bm, bpm), mid, am, am + bm

    def _box_z(lo: float, hi: float, alo: float, ahi: float):
        if lo > 0.0 and hi > 4.0 * lo:
            mid = math.exp(0.5 * (math.log(lo) + math.log(hi)))
        elif lo == 0.0 and hi > 4.0 * b_min_pos:
            mid = math.exp(0.5 * (math.log(b_min_pos) + math.log(hi)))
        else:
            mid = lo + 0.5 * (hi - lo)
        if not (lo < mid < hi):
            mid = lo + 0.5 * (hi - lo)
        am, bm, bpm = _ab_z(mid)
        return _profile_lower_bound(lo, hi, alo, ahi, mid, bm, bpm), mid, am, am + bm

    best_mode, best_param, best_obj, best_box = "x", 0.0, 0.0, (0.0, 1.0)
    a_x1, b_x1, _ = _ab_x(1.0)
    if a_x1 + b_x1 < best_obj:
        best_param, best_obj = 1.0, a_x1 + b_x1

    if not has_zero_b:
        az0, bz0, _ = _ab_z(0.0)
        phi0 = az0 + bz0
        if _grad_z(0.0) < 0.0:
            zp = min(0.25 * b_min_pos, 1.0)
            for _ in range(32):
                azp, bzp, _ = _ab_z(zp)
                if azp + bzp < min(best_obj, phi0):
                    best_mode, best_param, best_obj, best_box = "z", zp, azp + bzp, (0.0, zp)
                    break
                zp *= 0.5
        elif phi0 < best_obj:
            best_mode, best_param, best_obj, best_box = "z", 0.0, phi0, (0.0, 1.0)

    heap: list[tuple] = []
    lb_x, mx, amx, fmx = _box_x(0.0, 1.0, 0.0, a_x1)
    if fmx < best_obj:
        best_mode, best_param, best_obj, best_box = "x", mx, fmx, (0.0, 1.0)
    heapq.heappush(heap, (lb_x, 0, 0.0, 1.0, 0.0, a_x1, mx, amx))

    if z_min < 1.0:
        az_lo, bz_lo, _ = _ab_z(z_min)
        if z_min > 0.0 and az_lo + bz_lo < best_obj:
            best_mode, best_param, best_obj, best_box = "z", z_min, az_lo + bz_lo, (z_min, 1.0)
        az1, _, _ = _ab_z(1.0)
        lb_z, mz, amz, fmz = _box_z(z_min, 1.0, az_lo, az1)
        if fmz < best_obj:
            best_mode, best_param, best_obj, best_box = "z", mz, fmz, (z_min, 1.0)
        heapq.heappush(heap, (lb_z, 1, z_min, 1.0, az_lo, az1, mz, amz))

    for _ in range(max_splits):
        if not heap:
            break
        lb_cur, mode_id, lo_v, hi_v, al_v, ah_v, mid_v, am_v = heapq.heappop(heap)
        if lb_cur >= best_obj - rel_obj_tol * max(1.0, abs(best_obj)) or not (lo_v < mid_v < hi_v):
            break
        bfn, mname = (_box_x, "x") if mode_id == 0 else (_box_z, "z")
        for slo, shi, sal, sah in ((lo_v, mid_v, al_v, am_v), (mid_v, hi_v, am_v, ah_v)):
            lbs, ms, ams, fms = bfn(slo, shi, sal, sah)
            if fms < best_obj:
                best_mode, best_param, best_obj, best_box = mname, ms, fms, (slo, shi)
            if lbs < best_obj - rel_obj_tol * max(1.0, abs(best_obj)):
                heapq.heappush(heap, (lbs, mode_id, slo, shi, sal, sah, ms, ams))

    lo_p, hi_p = best_box
    g_fn, ab_fn, lo_bound = (_grad_x, _ab_x, 0.0) if best_mode == "x" else (_grad_z, _ab_z, z_min)
    if lo_bound < best_param < 1.0 and g_fn(lo_p) <= 0.0 <= g_fn(hi_p):
        for _ in range(32):
            mp = 0.5 * (lo_p + hi_p)
            if g_fn(mp) <= 0.0:
                lo_p = mp
            else:
                hi_p = mp
        cp = 0.5 * (lo_p + hi_p)
        acp, bcp, _ = ab_fn(cp)
        if acp + bcp <= best_obj:
            best_param = cp

    if best_mode == "z" and best_param == 0.0:
        return 0.0, float((p_d / a_d).mean().item()), True
    if best_mode == "x":
        nu_hat = p_mean * float((q / (1.0 + b * best_param)).mean().item())
        tau_hat = 0.0 if best_param == 0.0 else (best_param * nu_hat) / a_mean
    else:
        h_val = p_mean * float((q / (best_param + b)).mean().item())
        nu_hat = best_param * h_val
        tau_hat = h_val / a_mean
    if nu_hat <= F32_TINY:
        return 0.0, float(tau_hat), True
    return float(nu_hat), float(tau_hat), False


@torch.no_grad()
def fit_shell_calibration_v4(
    y_train: torch.Tensor,
    ctf_train: torch.Tensor,
    shells: torch.Tensor,
    d: int,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Training-only shell noise (nu_k) and signal (tau_k) calibration returning float32 vectors."""
    if type(d) is not int or d < 4 or d % 2 != 0:
        raise ValueError(f"Invalid box size d={d}")
    dev = y_train.device
    n_shells = d // 2 + 1
    _, ctf_32, c2_all, p_all = _validate_obs_ctf(y_train, ctf_train)
    shells = _checked_shell_ids(shells, int(y_train.shape[1]), d // 2)
    uniq_sh = sorted(int(v) for v in torch.unique(shells).tolist())

    nu_map: dict[int, float] = {}
    tau_map: dict[int, float] = {}
    p_mean_map: dict[int, float] = {}
    identifiable_anchors: list[int] = []
    zero_ctf_anchors: list[int] = []
    extrapolated_shells: list[int] = []
    rank_deficient_shells: list[int] = []

    for k in uniq_sh:
        mask = shells == k
        a_k = c2_all[:, mask].reshape(-1)
        p_k = p_all[:, mask].reshape(-1)
        p_mean = float(p_k.mean().item())
        if not (math.isfinite(p_mean) and p_mean > F32_TINY):
            raise ValueError(f"Training power on shell {k} must be positive")
        p_mean_map[k] = p_mean

        a_min, a_max = float(a_k.min().item()), float(a_k.max().item())
        if a_max == 0.0:
            nu_map[k], tau_map[k] = p_mean, 0.0
            identifiable_anchors.append(k)
            zero_ctf_anchors.append(k)
        elif (a_max - a_min) <= 1.0e-6 * a_max:
            rank_deficient_shells.append(k)
            extrapolated_shells.append(k)
        else:
            nu_k, tau_k, is_deg = _solve_2param_profile_mle_shell(a_k, p_k)
            if not is_deg:
                nu_map[k], tau_map[k] = nu_k, tau_k
                identifiable_anchors.append(k)
            else:
                extrapolated_shells.append(k)

    if not identifiable_anchors:
        raise ValueError("No shell yielded an identifiable positive noise variance in training calibration")

    nu_tensor = torch.ones((n_shells,), device=dev, dtype=torch.float32)
    tau_tensor = torch.zeros((n_shells,), device=dev, dtype=torch.float32)
    for k in identifiable_anchors:
        nu_tensor[k], tau_tensor[k] = nu_map[k], tau_map[k]
    for k in extrapolated_shells:
        k_near = min(identifiable_anchors, key=lambda kp: (abs(kp - k), kp))
        nu_tensor[k] = min(float(nu_map[k_near]), p_mean_map[k])

    if extrapolated_shells:
        sub_mask = torch.isin(shells, torch.tensor(extrapolated_shells, device=dev, dtype=shells.dtype))
        tau_sub = fit_unexplained_signal_var_mle(p_all[:, sub_mask], ctf_32[:, sub_mask], shells[sub_mask], nu_tensor)
        for k in extrapolated_shells:
            tau_tensor[k] = float(tau_sub[k].item())

    for k in range(n_shells):
        if k not in uniq_sh:
            k_near = min(uniq_sh, key=lambda kp: (abs(kp - k), kp))
            nu_tensor[k], tau_tensor[k] = nu_tensor[k_near], tau_tensor[k_near]

    _validate_variances(nu_tensor, signal_shell=tau_tensor)
    diag = {
        "training_particles": int(y_train.shape[0]),
        "identifiable_anchors": identifiable_anchors,
        "zero_ctf_anchors": zero_ctf_anchors,
        "rank_deficient_shells": rank_deficient_shells,
        "extrapolated_shells": extrapolated_shells,
        "noise_by_shell": [round(float(nu_tensor[k].item()), 6) for k in uniq_sh],
        "signal_by_shell": [round(float(tau_tensor[k].item()), 6) for k in uniq_sh],
    }
    return nu_tensor, tau_tensor, diag


def init_radial_prior_rms_template(
    r_knots: torch.Tensor,
    support_radius_px: float,
    d: int,
    signal_shell: torch.Tensor,
) -> tuple[torch.Tensor, bool]:
    if not (math.isfinite(support_radius_px) and 0.0 < support_radius_px <= 0.5 * float(d)):
        raise ValueError(f"Invalid support_radius_px={support_radius_px} for D={d}")
    tau_r = _knot_signal_tau(r_knots, signal_shell)
    k_np = _require_real_tensor(r_knots, "r_knots", 1).detach().cpu().double().numpy()
    g0_diag = np.diag(analytic_bessel_disk_overlap((2.0 * math.pi * support_radius_px / float(d)) * k_np, 0))
    amp = np.sqrt(tau_r.detach().cpu().double().numpy()) * np.sqrt(np.maximum(g0_diag, 0.0))
    t0 = torch.from_numpy(amp.astype(np.float32)).to(device=r_knots.device).to(torch.complex64)
    return t0.reshape(1, len(r_knots), 1), bool(np.all(amp == 0.0))


def _gls_ctf_avg_spectrum_internal(
    obs: torch.Tensor,
    ct: torch.Tensor,
    shifts: torch.Tensor | None,
    noise_shell: torch.Tensor,
    rho_shell: torch.Tensor,
    k_lo: int,
    k_hi: int,
    signal_shell: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    d = _checked_stage0_stack(obs, ct, shifts)
    if type(k_lo) is not int or type(k_hi) is not int or not 1 <= k_lo <= k_hi < d // 2:
        raise ValueError("Invalid GLS frequency band")
    dev = obs.device
    ky = (torch.fft.fftfreq(d, device=dev) * d).round().float()
    kx = torch.arange(d // 2 + 1, device=dev, dtype=torch.float32)
    yy, xx = torch.meshgrid(ky, kx, indexing="ij")
    sh = torch.sqrt(xx * xx + yy * yy).round().long()
    valid = (sh >= k_lo) & (sh <= k_hi) & (2 * xx < d) & (2 * yy.abs() < d) & ((xx > 0) | (yy > 0))
    iy, ix = torch.nonzero(valid, as_tuple=True)
    ky_j, kx_j, sh_j = yy[iy, ix], xx[iy, ix], sh[iy, ix]
    _validate_variances(noise_shell, signal_shell=signal_shell, rho_shell=rho_shell, shells_used=torch.unique(sh_j))
    shifts32 = None if shifts is None else shifts.float().to(device=dev)

    coords = torch.stack((kx_j, ky_j), dim=-1)
    nu_j = noise_shell[sh_j].float().to(device=dev)[None, :]
    rho_j = rho_shell[sh_j].float().to(device=dev)[None, :]
    acc_num = torch.zeros((len(iy),), device=dev, dtype=torch.complex64)
    acc_info = torch.zeros((len(iy),), device=dev, dtype=torch.float32)
    for lo in range(0, len(obs), 1024):
        hi = min(len(obs), lo + 1024)
        c = evaluate_ctf(ct[lo:hi].float(), coords, d).float()
        y, _, c2, _ = _validate_obs_ctf(obs[lo:hi, iy, ix], c)
        if shifts32 is not None:
            s = shifts32[lo:hi]
            ph = (2.0 * math.pi / d) * (s[:, 0:1] * ky_j[None, :] + s[:, 1:2] * kx_j[None, :])
            y = y * torch.polar(torch.ones_like(ph), ph)
        inv_v = 1.0 / (nu_j + c2 * rho_j)
        acc_num += ((c * inv_v) * y).sum(dim=0)
        acc_info += (c2 * inv_v).sum(dim=0)

    pos = acc_info > 0.0
    if not bool(pos.any()):
        raise RuntimeError("Zero CTF Fisher information across all alignment frequencies")
    info_pos = acc_info[pos]
    w_j: torch.Tensor | None = None
    if signal_shell is not None:
        sig_j = signal_shell[sh_j[pos]].float().to(device=dev)
        w_j = torch.where(sig_j > 0.0, (sig_j * info_pos) / (1.0 + sig_j * info_pos), torch.zeros_like(sig_j))
    return acc_num[pos] / info_pos, 1.0 / info_pos, ky_j[pos], kx_j[pos], sh_j[pos], w_j


@torch.no_grad()
def inversion_symmetric_center_alignment(
    obs: torch.Tensor,
    ct: torch.Tensor,
    shifts: torch.Tensor,
    signal_shell: torch.Tensor,
    noise_shell: torch.Tensor,
    rho_shell: torch.Tensor,
    *,
    search_half_span_px: float,
    k_lo: int,
    k_hi: int,
    return_weights: bool = False,
) -> tuple[np.ndarray, float | None, float | None] | tuple[np.ndarray, float | None, float | None, torch.Tensor]:
    """Within-half GLS/Wiener ensemble center alignment in float32."""
    d = _checked_stage0_stack(obs, ct, shifts)
    if type(k_lo) is not int or type(k_hi) is not int or not 1 <= k_lo <= k_hi < d // 2:
        raise ValueError("Invalid GLS frequency band")
    dev = obs.device
    ky_g = (torch.fft.fftfreq(d, device=dev) * d).round().float()
    kx_g = torch.arange(d // 2 + 1, device=dev, dtype=torch.float32)
    yy_g, xx_g = torch.meshgrid(ky_g, kx_g, indexing="ij")
    sh_g = torch.sqrt(xx_g * xx_g + yy_g * yy_g).round().long()
    sh_band = sh_g[(sh_g >= k_lo) & (sh_g <= k_hi) & (2 * xx_g < d) & (2 * yy_g.abs() < d) & ((xx_g > 0) | (yy_g > 0))]

    _validate_variances(noise_shell, signal_shell=signal_shell, rho_shell=rho_shell, shells_used=torch.unique(sh_band))
    if not bool((signal_shell[sh_band].float() > 0.0).any()):
        z_off = np.zeros((2,), dtype=np.float32)
        w0 = torch.zeros((0,), device=dev, dtype=torch.float32)
        return (z_off, None, None, w0) if return_weights else (z_off, None, None)

    avg, _, ky_j, kx_j, _, w_j = _gls_ctf_avg_spectrum_internal(
        obs, ct, shifts, noise_shell, rho_shell, k_lo=k_lo, k_hi=k_hi, signal_shell=signal_shell
    )
    assert w_j is not None
    active_m = (w_j > 0.0) & ((avg.real != 0.0) | (avg.imag != 0.0))
    if not bool(active_m.any()):
        raise RuntimeError("Zero ensemble Fourier energy in center alignment")
    avg_act, w_act, ky_act, kx_act = avg[active_m], w_j[active_m], ky_j[active_m], kx_j[active_m]

    directions = torch.stack((ky_act, kx_act), dim=-1)
    design = (torch.sqrt(w_act) * avg_act.abs())[:, None] * directions
    if int(torch.linalg.matrix_rank(design).item()) < 2:
        raise RuntimeError("Unidentifiable 2D ensemble center")

    wa_sum = float((w_act * (avg_act.real.square() + avg_act.imag.square())).sum().item())

    def _eval(c_yx: torch.Tensor) -> tuple[torch.Tensor, float, float]:
        ph = (2.0 * math.pi / d) * (c_yx[:, 0:1] * ky_act[None, :] + c_yx[:, 1:2] * kx_act[None, :])
        re_rot = (avg_act[None, :] * torch.polar(torch.ones_like(ph), ph)).real
        rf = (w_act[None, :] * re_rot.square()).sum(dim=-1) / wa_sum
        env = (w_act[None, :] * re_rot).sum(dim=-1)
        valid = env > 0.0
        if not bool(valid.any()):
            raise RuntimeError("Positive-contrast center alignment failed")
        bi = int(torch.where(valid, rf, torch.full_like(rf, -float("inf"))).argmax().item())
        return c_yx[bi], float(rf[bi].item()), float(env[bi].item())

    n_c = 2 * max(1, int(math.ceil(search_half_span_px / COARSE_STEP_PX))) + 1
    g1 = torch.linspace(-search_half_span_px, search_half_span_px, n_c, device=dev, dtype=torch.float32)
    gy, gx = torch.meshgrid(g1, g1, indexing="ij")
    best_c, _, _ = _eval(torch.stack((gy.reshape(-1), gx.reshape(-1)), dim=-1))

    n_f = int(round(2.0 * COARSE_STEP_PX / FINE_STEP_PX)) + 1
    g2 = torch.linspace(-COARSE_STEP_PX, COARSE_STEP_PX, n_f, device=dev, dtype=torch.float32)
    ay = (best_c[0] + g2).clamp(-search_half_span_px, search_half_span_px)
    ax = (best_c[1] + g2).clamp(-search_half_span_px, search_half_span_px)
    gy2, gx2 = torch.meshgrid(ay, ax, indexing="ij")
    best_f, rf_f, env_f = _eval(torch.stack((gy2.reshape(-1), gx2.reshape(-1)), dim=-1))

    off_np = best_f.cpu().numpy().astype(np.float32, copy=False)
    return (off_np, rf_f, env_f, w_j) if return_weights else (off_np, rf_f, env_f)


def resolve_support_radius_px(
    d: int,
    *,
    diameter_A: float | None = None,
    mass_kda: float | None = None,
    pixel_size_A: float | None = None,
) -> tuple[float, str, float | None]:
    if diameter_A is not None and mass_kda is not None:
        raise ValueError("Specify at most one of diameter_A or mass_kda")
    if diameter_A is None and mass_kda is None:
        return float(d // 4), "size_free_box_quarter", None
    if pixel_size_A is None or not (math.isfinite(pixel_size_A) and pixel_size_A > 0.0):
        raise ValueError("pixel_size_A is required when diameter_A or mass_kda is supplied")
    diam = float(protein_diameter_angstrom(mass_kda)) if mass_kda is not None else float(diameter_A)
    mode = "size_informed_mass_kda" if mass_kda is not None else "size_informed_diameter_A"
    r_px = 0.5 * diam / float(pixel_size_A)
    if r_px >= 0.5 * float(d):
        raise ValueError(f"Physical support radius {r_px:.2f} px exceeds box half-width {0.5 * d:.1f} px")
    return r_px, mode, diam


@torch.no_grad()
def run_universal_stage0_v4_half(
    obs: torch.Tensor,
    ct: torch.Tensor,
    *,
    half_id: int,
    seed: int,
    diameter_A: float | None = None,
    mass_kda: float | None = None,
    pixel_size_A: float | None = None,
    out_folder: pathlib.Path | None = None,
) -> dict:
    """Run unified Stage 0 v4 strictly within one outer half-set in repo-standard float32/complex64."""
    t0 = time.perf_counter()
    d = _checked_stage0_stack(obs, ct)
    dev, n_tot = obs.device, int(obs.shape[0])
    if d < 32 or d % 32 != 0:
        raise ValueError(f"Box size D={d} must be a positive multiple of 32")

    support_r_px, size_mode, eff_diam_A = resolve_support_radius_px(
        d, diameter_A=diameter_A, mass_kda=mass_kda, pixel_size_A=pixel_size_A
    )
    extent_px = float(d // 4)
    sigma_init = float(d // 8)
    k_max, k_mid, k_lo_0a = d // 8, d // 16, d // 32
    step_px = float(d) / float(4 * k_max)

    ky_1d = (torch.fft.fftfreq(d, device=dev) * d).round().long()
    iy_k, ix_k, _, sh_k = shell_disk_indep_mask_2d(d, k_max, dev)
    ky_k, kx_k = ky_1d[iy_k], ix_k
    coords_k = torch.stack((kx_k, ky_k), dim=-1).float()

    gen = torch.Generator(device="cpu").manual_seed(seed * 2 + half_id)
    if n_tot > N_TRAIN_CAP:
        pool_idx = torch.randperm(n_tot, generator=gen)[:N_TRAIN_CAP].sort().values.to(dev)
    else:
        pool_idx = torch.arange(n_tot, device=dev)
    n_pool = int(len(pool_idx))
    n_val = max(1, n_pool // VAL_FRAC_DENOM)
    val_mask = torch.zeros((n_pool,), dtype=torch.bool)
    val_mask[torch.randperm(n_pool, generator=gen)[:n_val]] = True
    train_mask_dev = (~val_mask).to(dev)

    spec_pool = obs.index_select(0, pool_idx)[:, iy_k, ix_k].to(torch.complex64).contiguous()
    ctf_pool = evaluate_ctf(ct.index_select(0, pool_idx).float(), coords_k, d).float().contiguous()
    noise_k, signal_k, calib_diag = fit_shell_calibration_v4(spec_pool[train_mask_dev], ctf_pool[train_mask_dev], sh_k, d)

    r_knots_0a = torch.arange(1, k_lo_0a + 1, device=dev, dtype=torch.float32)
    r_knots_mid = torch.arange(1, k_mid + 1, device=dev, dtype=torch.float32)
    r_knots_full = torch.arange(1, k_max + 1, device=dev, dtype=torch.float32)
    t0_rad, t0_rad_is_zero = init_radial_prior_rms_template(r_knots_0a, support_r_px, d, signal_k)

    _, _, _, y_tr_sq = _validate_obs_ctf(spec_pool[train_mask_dev], ctf_pool[train_mask_dev])
    null_rho_k = fit_unexplained_signal_var_mle(y_tr_sq, ctf_pool[train_mask_dev], sh_k, noise_k)
    del y_tr_sq

    grid_coarse = make_shift_grid(extent_px, 2.0 * step_px, dev, circular=True)
    grid_fine = make_shift_grid(extent_px, step_px, dev, circular=True)

    st_0a1, _ = run_harmonic_em_block_v4(
        spec_pool, ctf_pool, ky_k, kx_k, noise_k, signal_k, null_rho_k, d,
        t_init=t0_rad, r_knots=r_knots_0a, class_prior=torch.ones(1, device=dev, dtype=torch.float32),
        k_max=k_lo_0a, max_m=0, n_angles=1, shifts=grid_coarse, sigma_prior_px=sigma_init,
        support_radius_px=support_r_px, iterations=EM_ITERS, batch_size=256, shift_chunk=256,
        gauge_fix=True, val_mask=val_mask, rho_init_shell=null_rho_k,
    )
    t_0a_mid_init, p_0a_mid_init = init_split_templates_from_data(
        spec_pool, ctf_pool, ky_k, kx_k, noise_k, signal_k, st_0a1.rho_shell, d,
        parent_state=st_0a1, new_knots=r_knots_mid, new_max_m=0, new_k=1, new_n_angles=1,
        support_radius_px=support_r_px, train_mask=train_mask_dev, gen=gen,
    )
    st_0a_mid, _ = run_harmonic_em_block_v4(
        spec_pool, ctf_pool, ky_k, kx_k, noise_k, signal_k, null_rho_k, d,
        t_init=t_0a_mid_init, r_knots=r_knots_mid, class_prior=p_0a_mid_init,
        k_max=k_mid, max_m=0, n_angles=1, shifts=grid_fine, sigma_prior_px=sigma_init,
        support_radius_px=support_r_px, iterations=EM_ITERS, batch_size=128, shift_chunk=256,
        gauge_fix=True, val_mask=val_mask, rho_init_shell=st_0a1.rho_shell,
    )
    sigma_prior = solve_eb_shift_sigma_v4(grid_fine, st_0a_mid.raw_second_moment_mean)

    candidates: list[tuple[str, Stage0V4State, int]] = []
    st_rad_mid, _ = run_harmonic_em_block_v4(
        spec_pool, ctf_pool, ky_k, kx_k, noise_k, signal_k, null_rho_k, d,
        t_init=st_0a_mid.t_crm, r_knots=r_knots_mid, class_prior=torch.ones(1, device=dev, dtype=torch.float32),
        k_max=k_mid, max_m=0, n_angles=1, shifts=grid_fine, sigma_prior_px=sigma_prior,
        support_radius_px=support_r_px, iterations=EM_ITERS, batch_size=128, shift_chunk=256,
        gauge_fix=True, val_mask=val_mask, rho_init_shell=st_0a_mid.rho_shell,
    )
    candidates.append(("radial_K1_M0_kmid", st_rad_mid, 1))

    # Direct principled parameterization of prepare_stage0b_repro10335.py's 4-block curriculum:
    #   K = 2^(b+1) -> [2, 4, 8, 16]
    #   M = 2*(b+1) -> [2, 4, 6, 8]
    #   k_max = uniform 4-step linear ramp from k_mid (D//16) to k_max (D//8) -> [8, 11, 13, 16] at D=128
    #   A = smallest power-of-two > 4*M (exact Nyquist anti-aliasing) -> [16, 32, 32, 64]
    k_ramp = [int(round(k_mid + (b * (k_max - k_mid)) / 3.0)) for b in range(4)]
    m_schedule = (2, 4, 6, 8)
    curriculum = []
    for b_idx, m_new in enumerate(m_schedule):
        k_new = 1 << (b_idx + 1)
        kmax_new = k_ramp[b_idx]
        n_ang = max(16, 1 << int(math.ceil(math.log2(float(4 * m_new + 1)))))
        curriculum.append((f"harm_K{k_new}_M{m_new}_k{kmax_new}", k_new, m_new, kmax_new, n_ang, 128, 256))

    st_parent = st_rad_mid
    for cname, k_new, m_new, kmax_new, n_ang, bsz, sc in curriculum:
        knots_new = torch.arange(1, kmax_new + 1, device=dev, dtype=torch.float32)
        t_init_b, p_init_b = init_split_templates_from_data(
            spec_pool, ctf_pool, ky_k, kx_k, noise_k, signal_k, st_parent.rho_shell, d,
            parent_state=st_parent, new_knots=knots_new, new_max_m=m_new, new_k=k_new, new_n_angles=n_ang,
            support_radius_px=support_r_px, train_mask=train_mask_dev, gen=gen,
        )
        st_b, _ = run_harmonic_em_block_v4(
            spec_pool, ctf_pool, ky_k, kx_k, noise_k, signal_k, null_rho_k, d,
            t_init=t_init_b, r_knots=knots_new, class_prior=p_init_b,
            k_max=kmax_new, max_m=m_new, n_angles=n_ang, shifts=grid_fine, sigma_prior_px=sigma_prior,
            support_radius_px=support_r_px, iterations=EM_ITERS, batch_size=bsz, shift_chunk=sc,
            gauge_fix=True, val_mask=val_mask, rho_init_shell=st_parent.rho_shell,
        )
        candidates.append((cname, st_b, n_ang))
        st_parent = st_b

    best_name, st_best, best_n_ang = _select_candidate(candidates)
    model_ladder_log = [
        {
            "name": nm,
            "K": int(st.t_crm.shape[0]),
            "M": int(st.max_m),
            "k_max": int(st.k_max),
            "train_full_logp": round(st.train_full_logp, 5),
            "val_full_logp": round(st.val_full_logp, 5),
            "train_excess_logp": round(st.train_excess_logp, 5),
            "val_excess_logp": round(st.val_excess_logp, 5),
            "pool_class_mi_nats": round(st.class_mi_nats, 5),
            "pool_shift_std_med_px": round(float(st.shift_std.median().item()), 4),
        }
        for nm, st, _ in candidates
    ]

    if out_folder is not None and d >= 72:
        out_folder.mkdir(parents=True, exist_ok=True)
        cls_2d = templates_to_cartesian_2d(
            st_best.t_crm, st_best.r_knots, d, k_max=float(st_best.k_max), class_offset_yx=st_best.class_offset_yx
        )
        _save_2d_mosaic(cls_2d, out_folder / f"stage0_v4_classes_half{half_id + 1}.png", f"Stage 0 v4 H{half_id + 1} ({best_name})")

    del spec_pool, ctf_pool
    _clear()

    k_best = int(st_best.t_crm.shape[0])
    rho_ref = st_best.rho_shell.detach().clone()
    if n_tot <= N_TRAIN_CAP:
        # All half-set particles were already evaluated in st_best with class_offset_yx applied (matches prepare_stage0b_repro10335.py)
        s_mean = st_best.shift_mean.detach().clone()
        s_mode = st_best.topk_shifts[:, 0, :].detach().clone()
        s_std = st_best.shift_std.detach().clone()
        p_cls = st_best.class_prob.detach().clone()
    else:
        s_mean = torch.empty((n_tot, 2), device=dev, dtype=torch.float32)
        s_mode = torch.empty_like(s_mean)
        s_std = torch.empty((n_tot,), device=dev, dtype=torch.float32)
        p_cls = torch.empty((n_tot, k_best), device=dev, dtype=torch.float32)
        t_ref = st_best.t_crm.detach().clone()
        p_ref = st_best.class_prior.detach().clone()
        off_ref = st_best.class_offset_yx.detach().clone()
        for lo in range(0, n_tot, EVAL_CHUNK):
            hi = min(n_tot, lo + EVAL_CHUNK)
            sp_c = obs[lo:hi, iy_k, ix_k].to(torch.complex64).contiguous()
            ct_c = evaluate_ctf(ct[lo:hi].float(), coords_k, d).float().contiguous()
            st_ev, _ = run_harmonic_em_block_v4(
                sp_c, ct_c, ky_k, kx_k, noise_k, signal_k, null_rho_k, d,
                t_init=t_ref.clone(), r_knots=st_best.r_knots, class_prior=p_ref.clone(),
                k_max=st_best.k_max, max_m=st_best.max_m, n_angles=best_n_ang, shifts=grid_fine,
                sigma_prior_px=sigma_prior, support_radius_px=support_r_px,
                iterations=1, batch_size=128, shift_chunk=256,
                gauge_fix=False, fixed_class_offset_yx=off_ref.clone(), fixed_rho_shell=rho_ref.clone(),
            )
            s_mean[lo:hi] = st_ev.shift_mean
            s_mode[lo:hi] = st_ev.topk_shifts[:, 0, :]
            s_std[lo:hi] = st_ev.shift_std
            p_cls[lo:hi] = st_ev.class_prob

    g_off, rf_align, _ = inversion_symmetric_center_alignment(
        obs, ct, s_mean, signal_k, noise_k, rho_ref, search_half_span_px=0.5 * extent_px, k_lo=1, k_hi=k_mid
    )
    g_t = torch.from_numpy(g_off).to(device=dev, dtype=torch.float32)
    s_mean_g = s_mean + g_t[None, :]
    s_mode_g = s_mode + g_t[None, :]

    cp_cpu = p_cls.cpu()
    cls_occ = cp_cpu.mean(dim=0)
    h_bar = float(torch.where(cls_occ > 0.0, -cls_occ * torch.log(cls_occ), torch.zeros_like(cls_occ)).sum().item())
    h_cond = float(torch.where(cp_cpu > 0.0, -cp_cpu * torch.log(cp_cpu), torch.zeros_like(cp_cpu)).sum(dim=1).mean().item())
    norm_raw, norm_g = s_mean.norm(dim=-1), s_mean_g.norm(dim=-1)
    diag = {
        "half_id": half_id,
        "N": n_tot,
        "n_pool": n_pool,
        "n_val": n_val,
        "size_mode": size_mode,
        "effective_diameter_A": None if eff_diam_A is None else round(eff_diam_A, 3),
        "support_radius_px": round(support_r_px, 3),
        "t0_rad_is_zero": t0_rad_is_zero,
        "selected_model": best_name,
        "selected_K": k_best,
        "selected_M": int(st_best.max_m),
        "selected_k_max": int(st_best.k_max),
        "wall_s": round(time.perf_counter() - t0, 2),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated(dev) / (1024 ** 3), 3) if dev.type == "cuda" else 0.0,
        "extent_px": extent_px,
        "step_px": step_px,
        "sigma_prior_eb_pre_gauge_px": None if math.isinf(sigma_prior) else round(sigma_prior, 3),
        "sigma_prior_is_uniform_disk": bool(math.isinf(sigma_prior)),
        "alignment_status": "skipped_zero_signal" if rf_align is None else "aligned",
        "center_align_yx_px": [round(float(g_off[0]), 4), round(float(g_off[1]), 4)],
        "real_frac_aligned": None if rf_align is None else round(rf_align, 5),
        "median_shift_px": round(float(norm_g.median().item()), 3),
        "p90_shift_px": round(float(torch.quantile(norm_g, 0.90).item()), 3),
        "pre_align_boundary_frac": round(float((norm_raw >= extent_px - step_px).float().mean().item()), 4),
        "median_sigma_px": round(float(s_std.median().item()), 3),
        "class_entropy_norm": round((h_bar / math.log(float(k_best))) if k_best > 1 else 1.0, 4),
        "class_mi_nats": round(max(0.0, h_bar - h_cond), 4),
        "model_ladder": model_ladder_log,
        "calib_diag": calib_diag,
    }
    print(
        f"  [Stage0v4 H{half_id + 1} | {size_mode} -> {best_name}] "
        f"{json.dumps({k: v for k, v in diag.items() if k not in ('model_ladder', 'calib_diag')})}",
        flush=True,
    )
    return {
        "S": s_mean_g.cpu(),
        "S_mean": s_mean_g.cpu(),
        "S_mode": s_mode_g.cpu(),
        "sigma": s_std.cpu(),
        "class_prob": cp_cpu,
        "diag": diag,
    }
