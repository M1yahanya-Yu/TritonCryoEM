"""Polar-harmonic 2D penalized-ECM engine in repo-standard float32 / complex64 precision."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from triton_cryoem._polar_stage0_primitives import (
    _hermitian_param_matrix,
    _normal_from_moments,
    _normal_moments,
    _rotate_yx,
    build_phase_table,
    build_radial_basis,
    enforce_hermitian_coeffs,
    make_shift_grid,
    pack_modes_fft,
    templates_to_cartesian_2d,
)
from triton_cryoem._harmonic_stage0_bessel import (
    EPS64,
    F32_TINY,
    _checked_independent_modes,
    _checked_knots,
    _checked_particle_mask,
    _checked_shell_ids,
    _class_frame_gauge,
    _class_frame_residual,
    _knot_signal_tau,
    _require_real_tensor,
    _solve_scalar_unexplained_var_shell,
    _solve_whitened_map,
    _validate_obs_ctf,
    _validate_shifts,
    _validate_variances,
    analytic_bessel_disk_overlap,
    build_fourier_bessel_prior_factor,
    fit_unexplained_signal_var_mle,
    shell_disk_indep_mask_2d,
)


@dataclass
class Stage0V4State:
    t_crm: torch.Tensor
    class_offset_yx: torch.Tensor
    rho_shell: torch.Tensor
    r_knots: torch.Tensor
    class_prior: torch.Tensor
    shift_mean: torch.Tensor
    raw_shift_mean: torch.Tensor
    shift_std: torch.Tensor
    raw_second_moment_mean: float
    class_prob: torch.Tensor
    class_map_angle_rad: torch.Tensor
    class_mi_nats: float
    topk_shifts: torch.Tensor
    topk_probs: torch.Tensor
    train_full_logp: float
    val_full_logp: float
    train_excess_logp: float
    val_excess_logp: float
    gauge_residual_max_px: float
    k_max: int
    max_m: int
    res_sq_tr: torch.Tensor | None = None


@torch.no_grad()
def init_split_templates_from_data(
    y_full_indep: torch.Tensor,
    ctf_full: torch.Tensor,
    ky_full: torch.Tensor,
    kx_full: torch.Tensor,
    noise_shell: torch.Tensor,
    signal_shell: torch.Tensor,
    rho_init_shell: torch.Tensor,
    d: int,
    *,
    parent_state: Stage0V4State,
    new_knots: torch.Tensor,
    new_max_m: int,
    new_k: int,
    new_n_angles: int,
    support_radius_px: float,
    train_mask: torch.Tensor,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Training-only random-partition point-pose initialization + on-device float32 whitened M-step."""
    device = y_full_indep.device
    y_all, ctf_all, _, _ = _validate_obs_ctf(y_full_indep, ctf_full)
    n_parent, n_j_full = int(y_all.shape[0]), int(y_all.shape[1])
    train_mask = _checked_particle_mask(train_mask, n_parent, device, "train_mask")
    tr_ids = torch.nonzero(train_mask, as_tuple=True)[0]
    if len(tr_ids) == 0:
        raise ValueError("Empty training set in init_split_templates_from_data")

    noise32 = _require_real_tensor(noise_shell, "noise_shell", 1).to(device=device)
    radii_full, shells_full = _checked_independent_modes(ky_full, kx_full, n_j_full, d, len(noise32))
    _validate_variances(noise32, signal_shell=signal_shell, rho_shell=rho_init_shell, shells_used=torch.unique(shells_full))
    tau_r = _knot_signal_tau(new_knots, signal_shell).to(device=device)
    _checked_knots(parent_state.r_knots, min(len(signal_shell), d // 2))

    k_old, _, n_m_old = parent_state.t_crm.shape
    m_old = (n_m_old - 1) // 2
    parent_cp = _require_real_tensor(parent_state.class_prior, "parent_state.class_prior", 1).to(device=device)
    s_checked = _require_real_tensor(parent_state.raw_shift_mean, "parent_state.raw_shift_mean", 2)
    p_checked = _require_real_tensor(parent_state.class_prob, "parent_state.class_prob", 2)
    a_checked = _require_real_tensor(parent_state.class_map_angle_rad, "parent_state.class_map_angle_rad", 2)
    if s_checked.shape != (n_parent, 2) or p_checked.shape != (n_parent, k_old) or a_checked.shape != (n_parent, k_old):
        raise ValueError("Parent state shape mismatch")

    n_r_new = len(new_knots)
    n_m_new = 2 * new_max_m + 1
    k_max_new = int(round(float(new_knots[-1].item())))
    if k_max_new >= d // 2:
        raise ValueError("k_max reaches or exceeds Nyquist")

    if new_k == k_old and new_max_m == m_old:
        b_interp = build_radial_basis(new_knots.to(device=device, dtype=torch.float32), parent_state.r_knots.to(device=device, dtype=torch.float32))
        b_interp[new_knots.to(device) > parent_state.r_knots.to(device)[-1]] = 0.0
        t_rad = torch.einsum("crm,sr->csm", parent_state.t_crm.to(torch.complex64), b_interp.to(torch.complex64))
        return enforce_hermitian_coeffs(t_rad), parent_cp.clone()

    if new_k % k_old != 0:
        raise ValueError(f"new_k={new_k} must be an integer multiple of k_old={k_old}")
    fanout = new_k // k_old

    active = (shells_full >= 1) & (shells_full <= k_max_new)
    shells = shells_full[active]
    y_tr = y_all.index_select(0, tr_ids)[:, active]
    ctf_tr = ctf_all.index_select(0, tr_ids)[:, active]
    c2_tr = ctf_tr.square()

    ky, kx, radii = ky_full[active], kx_full[active], radii_full[active]
    phi = torch.atan2(ky.float(), kx.float())
    rho_init32 = _require_real_tensor(rho_init_shell, "rho_init_shell", 1).to(device=device)
    inv_v = 1.0 / (noise32[shells][None, :] + c2_tr * rho_init32[shells][None, :])

    s_init = s_checked.to(device=device).index_select(0, tr_ids)
    arg_pos = (2.0 * math.pi / float(d)) * (s_init[:, 0:1] * ky.float()[None, :] + s_init[:, 1:2] * kx.float()[None, :])
    y_centered = y_tr * torch.polar(torch.ones_like(arg_pos), arg_pos)

    p_parent = p_checked.cpu().index_select(0, tr_ids.cpu())
    n_tr = len(tr_ids)
    child_choice = torch.randint(0, fanout, (n_tr,), generator=gen, device="cpu")
    w_child = torch.zeros((n_tr, new_k), dtype=torch.float32)
    for c_old in range(k_old):
        for f_i in range(fanout):
            w_child[:, c_old * fanout + f_i] = p_parent[:, c_old] * (child_choice == f_i).float()
    w_child = w_child.to(device)

    if m_old == 0:
        ang_idx = torch.randint(0, new_n_angles, (n_tr, new_k), generator=gen, device="cpu").to(device)
        alpha_ic = ang_idx.float() * (2.0 * math.pi / float(new_n_angles))
    else:
        alpha_ic = a_checked.to(device=device).index_select(0, tr_ids).repeat_interleave(fanout, dim=1)

    new_knots_32 = new_knots.to(device=device, dtype=torch.float32)
    b_rad = build_radial_basis(radii, new_knots_32).float()
    modes = torch.arange(-new_max_m, new_max_m + 1, device=device, dtype=torch.long)
    exp_m_conj = torch.polar(torch.ones((len(phi), n_m_new), device=device), -(phi[:, None] * modes[None, :].float()))
    dm_range = torch.arange(-2 * new_max_m, 2 * new_max_m + 1, device=device, dtype=torch.long)
    exp_dm_phi = torch.polar(torch.ones((len(phi), len(dm_range)), device=device), phi[:, None] * dm_range[None, :].float())
    dm_pair_idx = modes[:, None].neg() + modes[None, :] + 2 * new_max_m

    l_prior = build_fourier_bessel_prior_factor(new_knots_32, new_max_m, support_radius_px, d, tau_r)
    p_herm = _hermitian_param_matrix(n_r_new, new_max_m, device)
    dim = n_r_new * n_m_new
    cy_centered = y_centered * (ctf_tr * inv_v)
    c2v_tr = c2_tr * inv_v
    g_acc = torch.zeros((new_k, n_r_new, n_m_new), device=device, dtype=torch.complex128)
    m_cjd = torch.zeros((new_k, len(kx), len(dm_range)), device=device, dtype=torch.complex128)

    modes_f, dm_f = modes.float(), dm_range.float()
    for lo in range(0, n_tr, 256):
        hi = min(n_tr, lo + 256)
        wb, ab = w_child[lo:hi], alpha_ic[lo:hi]
        e_pos_m = torch.polar(torch.ones((hi - lo, new_k, n_m_new), device=device), ab[:, :, None] * modes_f[None, None, :])
        e_neg_dm = torch.polar(torch.ones((hi - lo, new_k, len(dm_range)), device=device), -ab[:, :, None] * dm_f[None, None, :])
        cz = torch.einsum("bj,bcm->cmj", cy_centered[lo:hi], wb[:, :, None] * e_pos_m).to(torch.complex128)
        g_acc += torch.einsum("cmj,jr,jm->crm", cz, b_rad.to(torch.complex128), exp_m_conj.to(torch.complex128))
        m_cjd += torch.einsum("bcd,bj->cjd", (wb[:, :, None] * e_neg_dm).to(torch.complex128), c2v_tr[lo:hi].to(torch.complex128))

    h_full = _normal_from_moments(m_cjd, b_rad.double(), exp_dm_phi.to(torch.complex128), dm_pair_idx)
    t_init = torch.empty((new_k, n_r_new, n_m_new), device=device, dtype=torch.complex64)
    for c in range(new_k):
        h_real = (p_herm.conj().T @ h_full[c] @ p_herm).real
        g_real = (p_herm.conj().T @ g_acc[c].reshape(dim)).real
        theta_c, _ = _solve_whitened_map(h_real, g_real, l_prior)
        t_init[c] = (p_herm.to(torch.complex64) @ theta_c.to(torch.complex64)).reshape(n_r_new, n_m_new)

    cls_mass = w_child.sum(dim=0)
    return enforce_hermitian_coeffs(t_init), (cls_mass + 1.0) / (cls_mass.sum() + float(new_k))


@torch.no_grad()
def run_harmonic_em_block_v4(
    y_full_indep: torch.Tensor,
    ctf_full: torch.Tensor,
    ky_full: torch.Tensor,
    kx_full: torch.Tensor,
    noise_shell: torch.Tensor,
    signal_shell: torch.Tensor,
    null_rho_shell: torch.Tensor,
    d: int,
    *,
    t_init: torch.Tensor,
    r_knots: torch.Tensor,
    class_prior: torch.Tensor,
    k_max: int,
    max_m: int,
    n_angles: int,
    shifts: torch.Tensor,
    sigma_prior_px: float,
    support_radius_px: float,
    iterations: int = 8,
    batch_size: int = 128,
    shift_chunk: int = 128,
    top_modes_keep: int = 4,
    gauge_fix: bool = True,
    val_mask: torch.Tensor | None = None,
    fixed_class_offset_yx: torch.Tensor | None = None,
    fixed_rho_shell: torch.Tensor | None = None,
    rho_init_shell: torch.Tensor | None = None,
) -> tuple[Stage0V4State, list[dict]]:
    """Run polar-harmonic 2D penalized ECM on device in repo-standard float32 / complex64."""
    device = y_full_indep.device
    y_all, ctf_all, c2_full, y2_full = _validate_obs_ctf(y_full_indep, ctf_full)
    n_all, n_j_full = int(y_all.shape[0]), int(y_all.shape[1])

    k_max_int = int(round(float(k_max)))
    if abs(float(k_max) - float(k_max_int)) > 0.0 or k_max_int < 1 or k_max_int >= d // 2:
        raise ValueError(f"Invalid k_max={k_max} for D={d}")
    if iterations < 1 or top_modes_keep < 1:
        raise ValueError("EM requires iterations >= 1 and top_modes_keep >= 1")
    min_angles = (4 * max_m) if iterations > 1 else (2 * max_m)
    if max_m > 0 and n_angles <= min_angles:
        raise ValueError(f"n_angles={n_angles} must exceed {min_angles}")

    r2_s = _validate_shifts(shifts).to(device=device)
    q_tot = int(shifts.shape[0])
    shifts_32 = shifts.float().to(device=device)

    noise32 = _require_real_tensor(noise_shell, "noise_shell", 1).to(device=device)
    radii_full, shells_full = _checked_independent_modes(ky_full, kx_full, n_j_full, d, len(noise32))
    active = (shells_full >= 1) & (shells_full <= k_max_int)
    if not bool(active.any()):
        raise ValueError(f"No active Fourier modes for k_max={k_max_int}")
    inactive = ~active

    uniq_sh_full = torch.unique(shells_full)
    _validate_variances(noise32, signal_shell=signal_shell, rho_shell=null_rho_shell, shells_used=uniq_sh_full)
    for opt_rho in (fixed_rho_shell, rho_init_shell):
        if opt_rho is not None:
            _validate_variances(noise32, rho_shell=opt_rho, shells_used=uniq_sh_full)
    tau_r = _knot_signal_tau(r_knots, signal_shell).to(device=device)
    null_rho32 = _require_real_tensor(null_rho_shell, "null_rho_shell", 1).to(device=device)

    y_32 = y_all[:, active].contiguous()
    ctf_32 = ctf_all[:, active].contiguous()
    c2_all = c2_full[:, active].contiguous()
    y2_all = y2_full[:, active].contiguous()
    ky = ky_full[active].contiguous()
    kx = kx_full[active].contiguous()
    radii = radii_full[active].contiguous()
    phi = torch.atan2(ky.float(), kx.float())
    shells = shells_full[active].contiguous()
    j_cnt = int(y_32.shape[1])

    inactive_lp_rows = torch.zeros((n_all,), device=device, dtype=torch.float32)
    if bool(inactive.any()):
        sh_in = shells_full[inactive]
        v_in = noise32[sh_in][None, :] + c2_full[:, inactive] * null_rho32[sh_in][None, :]
        inactive_lp_rows = (-(math.log(math.pi) + torch.log(v_in)) - y2_full[:, inactive] / v_in).sum(dim=1)

    r_knots_32 = _require_real_tensor(r_knots, "r_knots", 1).to(device=device)
    b_rad = build_radial_basis(radii, r_knots_32).float().contiguous()
    modes = torch.arange(-max_m, max_m + 1, device=device, dtype=torch.long)
    n_modes = 2 * max_m + 1
    exp_m = torch.polar(torch.ones((len(phi), n_modes), device=device), phi[:, None] * modes[None, :].float()).contiguous()
    phase_qj = build_phase_table(shifts_32, ky, kx, d).contiguous()
    phase_qj_conj = phase_qj.conj().contiguous()

    sigma_f = float(sigma_prior_px)
    if math.isnan(sigma_f) or sigma_f < 0.0:
        raise ValueError(f"Invalid sigma_prior_px={sigma_prior_px}")
    if math.isinf(sigma_f):
        log_shift_prior = torch.full((q_tot,), -math.log(float(q_tot)), device=device, dtype=torch.float32)
    elif sigma_f == 0.0:
        n_z = float((r2_s == 0.0).sum().item())
        log_shift_prior = torch.where(r2_s == 0.0, torch.full_like(r2_s, -math.log(n_z)), torch.full_like(r2_s, -float("inf")))
    else:
        raw_lsp = -0.5 * r2_s / (sigma_f * sigma_f)
        log_shift_prior = raw_lsp - torch.logsumexp(raw_lsp, dim=0)
    log_angle_prior = float(-math.log(float(n_angles)))

    ang = torch.arange(n_angles, device=device, dtype=torch.float32) * (2.0 * math.pi / float(n_angles))
    cs = torch.stack((ang.cos(), ang.sin()), dim=-1)

    if not isinstance(t_init, torch.Tensor) or t_init.ndim != 3 or t_init.shape[1:] != (len(r_knots_32), n_modes):
        raise ValueError("t_init must have shape (K, R, 2*max_m+1)")
    k_cls, n_r, _ = t_init.shape
    t_init_c64 = t_init.to(device=device, dtype=torch.complex64)
    if not bool(torch.isfinite(t_init_c64.real).all() and torch.isfinite(t_init_c64.imag).all()):
        raise ValueError("Non-finite t_init")
    t_crm = enforce_hermitian_coeffs(t_init_c64)

    cp = _require_real_tensor(class_prior, "class_prior", 1).detach().to(device=device).clone()
    if cp.shape != (k_cls,) or not bool((cp > 0.0).all()):
        raise ValueError("class_prior must be finite and strictly positive")
    cp = cp / cp.sum()

    fixed_offset: torch.Tensor | None = None
    if fixed_class_offset_yx is not None:
        fixed_offset = _require_real_tensor(fixed_class_offset_yx, "fixed_class_offset_yx", 2).detach().to(device=device)
        if fixed_offset.shape != (k_cls, 2):
            raise ValueError("Invalid fixed_class_offset_yx shape")

    rho_src = fixed_rho_shell if fixed_rho_shell is not None else (rho_init_shell if rho_init_shell is not None else null_rho32)
    rho_shell = _require_real_tensor(rho_src, "rho_shell", 1).detach().clone().to(device=device)
    dim = n_r * n_modes
    p_herm_64 = _hermitian_param_matrix(n_r, max_m, device)
    p_herm = p_herm_64.to(torch.complex64)
    l_prior = build_fourier_bessel_prior_factor(r_knots_32, max_m, support_radius_px, d, tau_r)

    train_mask = (
        torch.ones(n_all, device=device, dtype=torch.bool)
        if val_mask is None
        else ~_checked_particle_mask(val_mask, n_all, device, "val_mask")
    )
    train_ids = torch.nonzero(train_mask, as_tuple=True)[0]
    val_ids = torch.nonzero(~train_mask, as_tuple=True)[0]
    if len(train_ids) == 0:
        raise ValueError("Empty EM training set")
    n_train = int(len(train_ids))

    dm_range = torch.arange(-2 * max_m, 2 * max_m + 1, device=device, dtype=torch.long)
    dm_idx_fft = torch.remainder(dm_range, n_angles)
    dm_pair_idx = modes[:, None].neg() + modes[None, :] + 2 * max_m
    exp_dm_phi = torch.polar(torch.ones((len(phi), len(dm_range)), device=device), phi[:, None] * dm_range[None, :].float())
    modes_idx_fft = torch.remainder(modes, n_angles)

    null_rho_j = null_rho32[shells]
    v_j_nu = noise32[shells]
    v_null = v_j_nu[None, :] + c2_all * null_rho_j[None, :]
    null_active_lp_all = (-(math.log(math.pi) + torch.log(v_null)) - y2_all / v_null).sum(dim=1)
    res_sq_tr_out = torch.empty((n_train, j_cnt), device=device, dtype=torch.float32)
    tr_pos_map = torch.full((n_all,), -1, device=device, dtype=torch.long)
    tr_pos_map[train_ids] = torch.arange(n_train, device=device, dtype=torch.long)

    l_keep = min(top_modes_keep, q_tot)
    shift_mean = torch.zeros((n_all, 2), device=device, dtype=torch.float32)
    raw_shift_mean = torch.zeros((n_all, 2), device=device, dtype=torch.float32)
    shift_std = torch.zeros((n_all,), device=device, dtype=torch.float32)
    second = torch.zeros((n_all,), device=device, dtype=torch.float32)
    class_prob = torch.zeros((n_all, k_cls), device=device, dtype=torch.float32)
    class_map_angle_rad = torch.zeros((n_all, k_cls), device=device, dtype=torch.float32)
    topk_shifts = torch.zeros((n_all, l_keep, 2), device=device, dtype=torch.float32)
    topk_probs = torch.zeros((n_all, l_keep), device=device, dtype=torch.float32)
    rot_mean = torch.zeros((n_all, k_cls, 2), device=device, dtype=torch.float32)
    shift_dot = torch.zeros((n_all, k_cls, 2), device=device, dtype=torch.float32)
    mode_rot = torch.zeros((n_all, l_keep, k_cls, 2), device=device, dtype=torch.float32)
    history: list[dict] = []
    train_full_logp = val_full_logp = train_excess_logp = val_excess_logp = float("nan")
    gauge_max = raw_second_moment_mean = 0.0
    inv_sign = shifts_32.new_tensor([1.0, -1.0])

    def _template_eval(t_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        u_c = torch.einsum("crm,jr,jm->cmj", t_in, b_rad.to(torch.complex64), exp_m).contiguous()
        v_k = torch.fft.fft(pack_modes_fft(u_c.movedim(1, -1), modes, n_angles), dim=-1)
        v_a2 = (v_k.real.square() + v_k.imag.square()).contiguous()
        return u_c, v_a2

    for it in range(iterations):
        cp = cp / cp.sum()
        log_cls_prior = torch.log(cp)
        is_last = (it + 1 == iterations)

        rho_j = rho_shell[shells]
        v_ij = v_j_nu[None, :] + c2_all * rho_j[None, :]
        inv_v = 1.0 / v_ij
        c_inv_v = ctf_32 * inv_v
        wy_all = (y_32.conj() * c_inv_v).contiguous()
        cy_all = (y_32 * c_inv_v).contiguous()
        c2v_all = (c2_all * inv_v).contiguous()
        active_base_lp_all = -(math.log(math.pi) + torch.log(v_ij) + y2_all * inv_v).sum(dim=1)

        u_cmj, v_abs2 = _template_eval(t_crm)

        def _eval_chunk_logits(wy_b: torch.Tensor, eb_b: torch.Tensor, q0: int, q1: int) -> torch.Tensor:
            b_f, q_len = int(len(wy_b)), q1 - q0
            wy_ph = wy_b[:, None, :] * phase_qj[q0:q1][None, :, :]
            f_bqcm = torch.matmul(
                wy_ph.reshape(b_f * q_len, j_cnt),
                u_cmj.reshape(k_cls * n_modes, j_cnt).T,
            ).reshape(b_f, q_len, k_cls, n_modes).movedim(1, 2)
            cross = 2.0 * torch.fft.fft(pack_modes_fft(f_bqcm, modes, n_angles), dim=-1).real
            return (
                (cross - eb_b[:, :, None, :])
                + log_cls_prior[None, :, None, None]
                + log_shift_prior[None, None, q0:q1, None]
                + log_angle_prior
            )

        g_acc = torch.zeros((k_cls, n_r, n_modes), device=device, dtype=torch.complex128)
        m_cjd = torch.zeros((k_cls, j_cnt, len(dm_range)), device=device, dtype=torch.complex128)
        cls_mass = torch.zeros((k_cls,), device=device, dtype=torch.float32)
        s_ca_gauge = torch.zeros((k_cls, n_angles, 2), device=device, dtype=torch.float32)
        mass_ca_gauge = torch.zeros((k_cls, n_angles), device=device, dtype=torch.float32)
        offset_eval = fixed_offset if is_last else None

        # Accumulate scalar log-likelihood totals on GPU (zero per-particle .item() PCIe sync stalls!)
        train_full_gpu = torch.zeros((), device=device, dtype=torch.float64)
        val_full_gpu = torch.zeros((), device=device, dtype=torch.float64)
        train_ex_gpu = torch.zeros((), device=device, dtype=torch.float64)
        val_ex_gpu = torch.zeros((), device=device, dtype=torch.float64)
        raw_r2_tr_gpu = torch.zeros((), device=device, dtype=torch.float64)

        batch_id_list = [train_ids[lo : lo + batch_size] for lo in range(0, len(train_ids), batch_size)]
        if (is_last or val_mask is not None) and len(val_ids) > 0:
            batch_id_list.extend(val_ids[lo : lo + batch_size] for lo in range(0, len(val_ids), batch_size))

        for ids in batch_id_list:
            b = int(len(ids))
            wy_b = wy_all[ids]
            cy_b = cy_all[ids]
            c2v_b = c2v_all[ids]
            is_train_b = train_mask[ids]
            energy_bka = torch.einsum("bj,cja->bca", c2v_b, v_abs2)

            logz_b = torch.full((b,), -float("inf"), device=device, dtype=torch.float32)
            log_r_bca = torch.full((b, k_cls, n_angles), -float("inf"), device=device, dtype=torch.float32) if is_last else None
            for q0 in range(0, q_tot, shift_chunk):
                q1 = min(q_tot, q0 + shift_chunk)
                logits = _eval_chunk_logits(wy_b, energy_bka, q0, q1)
                logz_b = torch.logaddexp(logz_b, torch.logsumexp(logits.reshape(b, -1), dim=1))
                if log_r_bca is not None:
                    log_r_bca = torch.logaddexp(log_r_bca, torch.logsumexp(logits, dim=2))

            tr_pos = torch.nonzero(is_train_b, as_tuple=True)[0]
            va_pos = torch.nonzero(~is_train_b, as_tuple=True)[0]
            n_tr_b = int(len(tr_pos))
            r_bca = torch.zeros((b, k_cls, n_angles), device=device, dtype=torch.float32)
            p_bq = torch.zeros((b, q_tot), device=device, dtype=torch.float32)
            z_tr = torch.zeros((n_tr_b, k_cls, n_modes, j_cnt), device=device, dtype=torch.complex64) if n_tr_b > 0 else None
            rot_q = torch.empty((b, q_tot, k_cls, 2), device=device, dtype=torch.float32) if is_last else None
            s_tr_bcad = torch.zeros((n_tr_b, k_cls, n_angles, 2), device=device, dtype=torch.float32) if (is_last and n_tr_b > 0) else None

            for q0 in range(0, q_tot, shift_chunk):
                q1 = min(q_tot, q0 + shift_chunk)
                logits = _eval_chunk_logits(wy_b, energy_bka, q0, q1)
                resp = torch.exp(logits - logz_b[:, None, None, None])
                p_bq[:, q0:q1] = resp.sum(dim=(1, 3))
                r_bca += resp.sum(dim=2)
                if z_tr is not None:
                    resp_tr = resp.index_select(0, tr_pos)
                    w_modes = (torch.fft.ifft(resp_tr, dim=-1) * float(n_angles)).index_select(-1, modes_idx_fft)
                    z_tr += torch.einsum("bcqm,qj->bcmj", w_modes, phase_qj_conj[q0:q1])
                if is_last:
                    assert rot_q is not None
                    rot_q[:, q0:q1] = torch.einsum("bcqa,at->bqct", resp, cs)
                    if s_tr_bcad is not None:
                        s_tr_bcad += torch.einsum("bcqa,qd->bcad", resp.index_select(0, tr_pos), shifts_32[q0:q1])

            norm_raw = p_bq.sum(dim=1, keepdim=True)
            logz_full_b = logz_b + torch.log(norm_raw[:, 0].clamp_min(F32_TINY))
            active_lp_b = active_base_lp_all[ids] + logz_full_b
            full_lp_b = active_lp_b + inactive_lp_rows[ids]
            ex_lp_b = active_lp_b - null_active_lp_all[ids]
            if n_tr_b > 0:
                train_full_gpu += full_lp_b.index_select(0, tr_pos).double().sum()
                train_ex_gpu += ex_lp_b.index_select(0, tr_pos).double().sum()
            if val_mask is not None and len(va_pos) > 0:
                val_full_gpu += full_lp_b.index_select(0, va_pos).double().sum()
                val_ex_gpu += ex_lp_b.index_select(0, va_pos).double().sum()

            p_bq_norm = p_bq / norm_raw
            r_bca_norm = r_bca / norm_raw[:, :, None]
            s_mean_b = p_bq_norm @ shifts_32
            var_b = 0.5 * (p_bq_norm * (shifts_32[None, :, :] - s_mean_b[:, None, :]).square().sum(dim=-1)).sum(dim=1)
            shift_mean[ids] = s_mean_b
            raw_shift_mean[ids] = s_mean_b
            shift_std[ids] = var_b.clamp_min(0.0).sqrt()
            class_prob[ids] = r_bca_norm.sum(dim=2)

            if is_last:
                assert rot_q is not None and log_r_bca is not None
                class_map_angle_rad[ids] = log_r_bca.argmax(dim=2).float() * (2.0 * math.pi / float(n_angles))
                if n_tr_b > 0 and s_tr_bcad is not None and z_tr is not None:
                    r2_tr_b = p_bq_norm.index_select(0, tr_pos) @ r2_s
                    raw_r2_tr_gpu += r2_tr_b.double().sum()
                    norm_tr_b = norm_raw.index_select(0, tr_pos)
                    r_tr_last = r_bca_norm.index_select(0, tr_pos)
                    z_tr_last = z_tr / norm_tr_b[:, :, None, None]
                    mass_ca_gauge += r_tr_last.sum(dim=0)
                    s_ca_gauge += (s_tr_bcad / norm_tr_b[:, :, None, None]).sum(dim=0)
                    tr_ids_b = ids.index_select(0, tr_pos)
                    tr_slots = tr_pos_map[tr_ids_b]
                    y_tb, c_tb, y2_tb = y_32[tr_ids_b], ctf_32[tr_ids_b], y2_all[tr_ids_b]
                    cross_tb = 2.0 * c_tb * (y_tb.conj() * torch.einsum("bcmj,cmj->bj", z_tr_last.conj(), u_cmj)).real
                    t2_tb = c2_all[tr_ids_b] * torch.einsum("bca,cja->bj", r_tr_last, v_abs2)
                    res_sq_tr_out[tr_slots] = (y2_tb - cross_tb + t2_tb).clamp_min(0.0)

                rot_q_norm = rot_q / norm_raw[:, :, None, None]
                rot_mean[ids] = rot_q_norm.sum(1)
                shift_dot[ids] = _rotate_yx(shifts_32[None, :, None], rot_q_norm * inv_sign).sum(1)
                second[ids] = p_bq_norm @ r2_s

                p_work = p_bq_norm.clone()
                nms_r2 = (float(d) / (2.0 * float(k_max_int))) ** 2
                for li in range(l_keep):
                    top_s = shifts_32[p_work.argmax(dim=1)]
                    near = (shifts_32[None, :, :] - top_s[:, None, :]).square().sum(dim=-1) <= nms_r2
                    mode_mass = (p_work * near.float()).sum(dim=1)
                    denom = torch.where(mode_mass[:, None] > 0.0, mode_mass[:, None], torch.ones_like(mode_mass[:, None]))
                    topk_shifts[ids, li] = ((p_work * near.float())[:, :, None] * shifts_32[None, :, :]).sum(dim=1) / denom
                    topk_probs[ids, li] = mode_mass
                    mode_rot[ids, li] = torch.einsum("bq,bqct->bct", (near & (p_work > 0)).float(), rot_q_norm) / denom[:, :, None]
                    p_work = torch.where(near, torch.zeros_like(p_work), p_work)
            elif n_tr_b > 0 and z_tr is not None:
                r_tr_b = r_bca_norm.index_select(0, tr_pos)
                z_tr_norm = z_tr / norm_raw.index_select(0, tr_pos)[:, :, None, None]
                cls_mass += r_tr_b.sum(dim=(0, 2))
                cz_cmj = torch.einsum("bj,bcmj->cmj", cy_b.index_select(0, tr_pos), z_tr_norm).to(torch.complex128)
                g_acc += torch.einsum("cmj,jr,jm->crm", cz_cmj, b_rad.to(torch.complex128), exp_m.conj().to(torch.complex128))
                m_cjd += _normal_moments(r_tr_b.double(), c2v_b.index_select(0, tr_pos).double(), dm_idx_fft)

        train_full_logp = float(train_full_gpu.item()) / float(n_train)
        val_full_logp = (float(val_full_gpu.item()) / float(len(val_ids))) if len(val_ids) > 0 else float("nan")
        train_excess_logp = float(train_ex_gpu.item()) / float(n_train)
        val_excess_logp = (float(val_ex_gpu.item()) / float(len(val_ids))) if len(val_ids) > 0 else float("nan")

        if is_last:
            raw_second_moment_mean = float(raw_r2_tr_gpu.item()) / float(n_train)
            if fixed_rho_shell is None and iterations > 1:
                rho_shell = fit_unexplained_signal_var_mle(
                    res_sq_tr_out, ctf_32.index_select(0, train_ids), shells, noise32, rho_prev_shell=rho_shell
                )
            if offset_eval is not None:
                offset = offset_eval
                gauge_max = _class_frame_residual(s_ca_gauge, mass_ca_gauge, cs, offset_eval)
            else:
                offset, gauge_max = _class_frame_gauge(s_ca_gauge, mass_ca_gauge, cs, gauge_fix)
            shift_mean = shift_mean - _rotate_yx(offset, rot_mean).sum(1)
            topk_shifts = topk_shifts - _rotate_yx(offset, mode_rot).sum(2)
            topk_shifts = torch.where((topk_probs > 0)[..., None], topk_shifts, topk_shifts[:, :1])
            second_adj = second + class_prob @ offset.square().sum(-1) - 2.0 * (shift_dot * offset).sum((1, 2))
            shift_std = (0.5 * (second_adj - shift_mean.square().sum(-1))).clamp_min(0.0).sqrt()

            history.append(
                dict(
                    iter=it,
                    train_full_logp=round(train_full_logp, 5),
                    val_full_logp=round(val_full_logp, 5) if math.isfinite(val_full_logp) else None,
                    train_excess_logp=round(train_excess_logp, 5),
                    val_excess_logp=round(val_excess_logp, 5) if math.isfinite(val_excess_logp) else None,
                    gauge_max_px=round(gauge_max, 5),
                    offset_max_px=round(float(offset.norm(dim=-1).max().item()), 5),
                    shift_std_med=round(float(shift_std.median().item()), 4),
                )
            )
            break

        # M-step (matching harmonic_stage0.py lines 621-631): tiny [dim, dim] Cholesky -> complex64 templates
        h_full = _normal_from_moments(m_cjd, b_rad.double(), exp_dm_phi.to(torch.complex128), dm_pair_idx)
        t_next = torch.empty_like(t_crm)
        total_prior_pen = 0.0
        for c in range(k_cls):
            h_real = (p_herm_64.conj().T @ h_full[c] @ p_herm_64).real
            g_real = (p_herm_64.conj().T @ g_acc[c].reshape(dim)).real
            theta_c, pen_c = _solve_whitened_map(h_real, g_real, l_prior)
            total_prior_pen += pen_c
            t_next[c] = (p_herm @ theta_c.to(torch.complex64)).reshape(n_r, n_modes)
        t_new = enforce_hermitian_coeffs(t_next)
        p_cls_new = ((cls_mass + 1.0) / (cls_mass.sum() + float(k_cls))) if k_cls > 1 else torch.ones_like(cp)

        t_crm = t_new
        cp = p_cls_new
        history.append(
            dict(
                iter=it,
                train_full_logp=round(train_full_logp, 5),
                val_full_logp=round(val_full_logp, 5) if math.isfinite(val_full_logp) else None,
                train_excess_logp=round(train_excess_logp, 5),
                val_excess_logp=round(val_excess_logp, 5) if math.isfinite(val_excess_logp) else None,
                prior_penalty=float(total_prior_pen),
                rho_max=round(float(rho_shell[shells].max().item()), 6),
                shift_std_med=round(float(shift_std.median().item()), 4),
            )
        )

    cp = cp / cp.sum()
    p_bar = class_prob.mean(dim=0)
    h_bar = float(torch.where(p_bar > 0.0, -p_bar * torch.log(p_bar), torch.zeros_like(p_bar)).sum().item())
    h_cond = float(
        torch.where(class_prob > 0.0, -class_prob * torch.log(class_prob), torch.zeros_like(class_prob))
        .sum(dim=1)
        .mean()
        .item()
    )
    state = Stage0V4State(
        t_crm=t_crm,
        class_offset_yx=offset,
        rho_shell=rho_shell,
        r_knots=r_knots_32,
        class_prior=cp,
        shift_mean=shift_mean,
        raw_shift_mean=raw_shift_mean,
        shift_std=shift_std,
        raw_second_moment_mean=raw_second_moment_mean,
        class_prob=class_prob,
        class_map_angle_rad=class_map_angle_rad,
        class_mi_nats=max(0.0, h_bar - h_cond),
        topk_shifts=topk_shifts,
        topk_probs=topk_probs,
        train_full_logp=train_full_logp,
        val_full_logp=val_full_logp,
        train_excess_logp=train_excess_logp,
        val_excess_logp=val_excess_logp,
        gauge_residual_max_px=gauge_max,
        k_max=k_max_int,
        max_m=max_m,
        res_sq_tr=res_sq_tr_out,
    )
    return state, history
