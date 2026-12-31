"""Fourier-Bessel Lommel disk overlap, per-shell unexplained-signal variance MLE,
whitened MAP solver, and input validation helpers for Stage 0 2D centering."""
from __future__ import annotations

import heapq
import math

import numpy as np
from scipy.integrate import quad as scipy_quad
from scipy.special import jv as bessel_jv
import torch

from triton_cryoem._polar_stage0_primitives import _rotate_yx

F32_TINY = float(np.finfo(np.float32).tiny)
EPS64 = float(np.finfo(np.float64).eps)


def _checked_particle_mask(mask, n: int, device: torch.device, label: str) -> torch.Tensor:
    if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or mask.shape != (n,):
        raise ValueError(f"{label} must be a Boolean vector of length {n}")
    return mask.to(device=device)


def _require_real_tensor(x: torch.Tensor, name: str, ndim: int | None = None) -> torch.Tensor:
    if (
        not isinstance(x, torch.Tensor)
        or x.is_complex()
        or x.dtype == torch.bool
        or x.numel() == 0
        or (ndim is not None and x.ndim != ndim)
    ):
        raise ValueError(f"{name} must be a nonempty real tensor with the required shape")
    if not bool(torch.isfinite(x).all()):
        raise ValueError(f"Non-finite {name}")
    return x.float()


def _checked_shell_ids(shells: torch.Tensor, n_modes: int, n_shells: int) -> torch.Tensor:
    if (
        not isinstance(shells, torch.Tensor)
        or shells.dtype not in (torch.int32, torch.int64)
        or shells.shape != (n_modes,)
        or n_modes < 1
    ):
        raise ValueError("shells must be an integer vector matching the Fourier modes")
    if int(shells.min().item()) < 1 or int(shells.max().item()) >= n_shells:
        raise ValueError("shell index outside valid range")
    return shells.long()


def _checked_independent_modes(
    ky: torch.Tensor,
    kx: torch.Tensor,
    n_modes: int,
    d: int,
    n_shells: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if type(d) is not int or d < 4 or d % 2:
        raise ValueError("Invalid Fourier box size")
    for coord in (ky, kx):
        if not isinstance(coord, torch.Tensor) or coord.dtype not in (torch.int32, torch.int64) or coord.shape != (n_modes,):
            raise ValueError("Invalid Fourier coordinate vector")
    valid = (kx >= 0) & (kx < d // 2) & (ky > -(d // 2)) & (ky < d // 2) & ((kx > 0) | (ky > 0))
    if not bool(valid.all()):
        raise ValueError("Invalid independent Fourier coordinate")
    key = torch.remainder(ky.long(), d) * (d // 2 + 1) + kx.long()
    if torch.unique(key).numel() != n_modes:
        raise ValueError("Duplicate independent Fourier mode")
    radii = torch.sqrt(ky.float().square() + kx.float().square())
    shells = _checked_shell_ids(radii.round().long(), n_modes, min(n_shells, d // 2))
    return radii, shells


def _checked_knots(r_knots: torch.Tensor, n_shells: int) -> torch.Tensor:
    r = _require_real_tensor(r_knots, "r_knots", 1)
    if float(r.min().item()) <= 0.0:
        raise ValueError("r_knots must be positive")
    if r.numel() > 1:
        delta = torch.diff(r)
        if not bool((delta > 0.0).all()):
            raise ValueError("r_knots must be strictly increasing")
        if not torch.allclose(delta, delta[:1].expand_as(delta), rtol=1e-3, atol=0.0):
            raise ValueError("r_knots must be uniformly spaced")
    idx = r.round().long()
    if int(idx.min().item()) < 1 or int(idx.max().item()) >= n_shells:
        raise ValueError("r_knots shell index out of bounds")
    return idx


def _validate_obs_ctf(
    y: torch.Tensor,
    c: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if (
        not isinstance(y, torch.Tensor)
        or not isinstance(c, torch.Tensor)
        or y.ndim != 2
        or c.ndim != 2
        or y.shape != c.shape
        or y.shape[0] < 1
        or y.shape[1] < 1
    ):
        raise ValueError("Expected matching nonempty 2D (N, J) obs/ctf tensors")
    if not torch.is_complex(y) or torch.is_complex(c) or c.dtype == torch.bool:
        raise ValueError("Expected complex Fourier observations y and real CTF tensor c")
    c32 = _require_real_tensor(c, "c", 2)
    y32 = y.to(torch.complex64)
    if not bool(torch.isfinite(y32.real).all() and torch.isfinite(y32.imag).all()):
        raise ValueError("Non-finite observation input")
    c2 = c32.square()
    y2 = y32.real.square() + y32.imag.square()
    return y32, c32, c2, y2


def _validate_variances(
    noise_shell: torch.Tensor,
    signal_shell: torch.Tensor | None = None,
    rho_shell: torch.Tensor | None = None,
    shells_used: torch.Tensor | None = None,
) -> None:
    noise32 = _require_real_tensor(noise_shell, "noise_shell", 1)
    nu = noise32 if shells_used is None else noise32[shells_used.long()]
    if len(nu) > 0 and float(nu.min().item()) <= F32_TINY:
        raise ValueError("noise_shell must be strictly positive")
    for name, raw in (("signal_shell", signal_shell), ("rho_shell", rho_shell)):
        if raw is not None:
            arr = _require_real_tensor(raw, name, 1)
            if len(arr) != len(noise32):
                raise ValueError(f"{name} length mismatch against noise_shell")
            v = arr if shells_used is None else arr[shells_used.long()]
            if len(v) > 0 and float(v.min().item()) < 0.0:
                raise ValueError(f"{name} must be nonnegative")


def _validate_shifts(shifts: torch.Tensor) -> torch.Tensor:
    s32 = _require_real_tensor(shifts, "shifts", 2)
    if s32.shape[1] != 2:
        raise ValueError("shifts must be a nonempty (Q, 2) tensor")
    return s32.square().sum(dim=-1)


def _knot_signal_tau(r_knots: torch.Tensor, signal_shell: torch.Tensor) -> torch.Tensor:
    tau = _require_real_tensor(signal_shell, "signal_shell", 1)
    ids = _checked_knots(r_knots, len(tau))
    out = tau[ids]
    if not bool((out >= 0.0).all()):
        raise ValueError("signal_shell must be nonnegative")
    return out


def shell_disk_indep_mask_2d(
    d: int,
    k_max: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    k_max_int = int(k_max)
    if k_max_int < 1 or k_max_int >= d // 2:
        raise ValueError(f"k_max={k_max_int} must satisfy 1 <= k_max < D//2={d // 2}")
    ky = (torch.fft.fftfreq(d, device=device) * d).round().long()
    kx = torch.arange(d // 2 + 1, device=device, dtype=torch.long)
    yy, xx = torch.meshgrid(ky, kx, indexing="ij")
    rr = torch.sqrt(xx.float().square() + yy.float().square())
    sh = rr.round().long()
    mask = ((xx > 0) | (yy > 0)) & (xx < d // 2) & (yy.abs() < d // 2) & (sh >= 1) & (sh <= k_max_int)
    iy, ix = torch.nonzero(mask, as_tuple=True)
    return iy, ix, rr[iy, ix], sh[iy, ix]


def analytic_bessel_disk_overlap(a_vec: np.ndarray, m: int) -> np.ndarray:
    """Closed-form Lommel overlap matrix G_m(a_p, a_q) = 2 * int_0^1 J_m(a_p t) J_m(a_q t) t dt."""
    a = np.asarray(a_vec, dtype=np.float64)
    jm = bessel_jv(m, a)
    jp = bessel_jv(m + 1, a)
    jm1 = bessel_jv(m - 1, a)
    a2 = a * a
    num = 2.0 * (a[:, None] * jp[:, None] * jm[None, :] - a[None, :] * jm[:, None] * jp[None, :])
    den = a2[:, None] - a2[None, :]
    scale_ab = np.maximum(1.0, np.maximum(np.abs(a[:, None]), np.abs(a[None, :])))
    near_eq = np.abs(a[:, None] - a[None, :]) <= math.sqrt(EPS64) * scale_ab
    g = np.where(near_eq, 0.0, num / np.where(near_eq, 1.0, den))
    np.fill_diagonal(g, jm * jm - jm1 * jp)
    off_near = near_eq & (~np.eye(len(a), dtype=bool))
    if np.any(off_near):
        for p, q in zip(*np.nonzero(np.triu(off_near, k=1))):
            ap, aq = float(a[p]), float(a[q])
            val, _ = scipy_quad(
                lambda t: 2.0 * float(bessel_jv(m, ap * t)) * float(bessel_jv(m, aq * t)) * t,
                0.0, 1.0, epsabs=1e-12, epsrel=1e-12, limit=128,
            )
            g[p, q] = g[q, p] = val
    return 0.5 * (g + g.T)


def build_fourier_bessel_prior_factor(
    r_knots: torch.Tensor,
    max_m: int,
    support_radius_px: float,
    d: int,
    tau_r: torch.Tensor,
) -> torch.Tensor:
    """Return float32 square-root factor L_0 [dim, dim] of disk-derived Fourier-Bessel prior covariance."""
    if not (math.isfinite(support_radius_px) and 0.0 < support_radius_px <= 0.5 * float(d)):
        raise ValueError(f"Invalid support_radius_px={support_radius_px} for D={d}")
    if max_m < 0:
        raise ValueError(f"max_m must be non-negative, got {max_m}")
    _checked_knots(r_knots, d // 2)
    tau32 = _require_real_tensor(tau_r, "tau_r", 1)
    if tau32.shape != r_knots.shape or not bool((tau32 >= 0.0).all()):
        raise ValueError("tau_r must be nonnegative and match r_knots")
    k_np = r_knots.detach().cpu().double().numpy()
    tau_np = tau32.detach().cpu().double().numpy()
    n_r = len(k_np)
    dim = n_r * (2 * max_m + 1)
    a_vec = (2.0 * math.pi * support_radius_px / float(d)) * k_np
    sqrt_tau = np.sqrt(tau_np)
    l_mat = np.zeros((dim, dim), dtype=np.float64)

    def _psd_sqrt(k_mat: np.ndarray) -> np.ndarray:
        evals, evecs = np.linalg.eigh(0.5 * (k_mat + k_mat.T))
        return evecs * np.sqrt(np.maximum(evals, 0.0))[None, :]

    l_mat[:n_r, :n_r] = sqrt_tau[:, None] * _psd_sqrt(analytic_bessel_disk_overlap(a_vec, 0))
    for m in range(1, max_m + 1):
        lm = (sqrt_tau[:, None] / math.sqrt(2.0)) * _psd_sqrt(analytic_bessel_disk_overlap(a_vec, m))
        re_idx = n_r + 2 * (m - 1) * n_r + 2 * np.arange(n_r)
        l_mat[np.ix_(re_idx, re_idx)] = lm
        l_mat[np.ix_(re_idx + 1, re_idx + 1)] = lm
    return torch.from_numpy(l_mat).to(device=r_knots.device, dtype=torch.float64)


def _solve_scalar_unexplained_var_shell(
    a_flat: torch.Tensor,
    r_flat: torch.Tensor,
    nu: float,
    rho_prev: float | None = None,
    rel_obj_tol: float = 1.0e-7,
    max_splits: int = 512,
) -> float:
    """1D constrained MLE minimizing sum_i (log(nu + a_i rho) + R_i / (nu + a_i rho)) over rho >= 0."""
    if not (math.isfinite(nu) and nu > F32_TINY):
        raise ValueError(f"nu={nu} must be finite and strictly positive")
    a_all = _require_real_tensor(a_flat, "a_flat", 1).double()
    r_all = _require_real_tensor(r_flat, "r_flat", 1).double()
    if a_all.shape != r_all.shape:
        raise ValueError("Squared CTF/power shape mismatch")
    nz = a_all > 0.0
    if not bool(nz.any()):
        return 0.0
    a, r = a_all[nz], r_all[nz]
    a_min, a_max = float(a.min().item()), float(a.max().item())
    if (a_max - a_min) <= 1.0e-7 * a_max:
        r_bar = float(r.mean().item())
        return 0.0 if r_bar <= nu else (r_bar - nu) / float(a.mean().item())

    excess = (r - nu).clamp_min(0.0)
    if not bool((excess > 0.0).any()):
        return 0.0
    u_phys = float((excess / a).max().item())
    if not math.isfinite(u_phys) or u_phys <= 0.0:
        return 0.0

    b = a / a_max
    q = r / nu
    x_u = (a_max * u_phys) / nu

    def _eval_fg(xv: float) -> tuple[float, float, float, float, float]:
        inv_v = 1.0 / (1.0 + b * xv)
        q_inv = q * inv_v
        a_obj = float(torch.log1p(b * xv).mean().item())
        b_obj = float(q_inv.mean().item())
        a_g = float((b * inv_v).mean().item())
        b_g = float((q_inv * b * inv_v).mean().item())
        return a_obj, b_obj, -b_g, a_g, b_g

    a0, b0, _, ag0, bg0 = _eval_fg(0.0)
    au, bu, _, agu, bgu = _eval_fg(x_u)
    best_x, best_f, best_box = 0.0, a0 + b0, (0.0, x_u)
    if au + bu < best_f:
        best_x, best_f = x_u, au + bu
    if rho_prev is not None and math.isfinite(rho_prev) and rho_prev > 0.0:
        xp = (a_max * float(rho_prev)) / nu
        if 0.0 < xp < x_u:
            ap, bp, _, _, _ = _eval_fg(xp)
            if ap + bp < best_f:
                best_x, best_f = xp, ap + bp

    def _make_node(lo: float, hi: float, alo: float, ahi: float, ag_l: float, bg_l: float, ag_h: float, bg_h: float):
        if ag_h > bg_l * (1.0 + 1e-12) or ag_l * (1.0 + 1e-12) < bg_h:
            return None
        mid = (math.exp(0.5 * (math.log1p(lo) + math.log1p(hi))) - 1.0) if (hi - lo > 4.0 * (lo + 1.0)) else (lo + 0.5 * (hi - lo))
        if not (lo < mid < hi):
            mid = lo + 0.5 * (hi - lo)
        am, bm, bpm, agm, bgm = _eval_fg(mid)
        lb = min(alo + bm + bpm * (lo - mid), ahi + bm + bpm * (hi - mid))
        return lb, lo, hi, alo, ahi, ag_l, bg_l, ag_h, bg_h, mid, am, am + bm, agm, bgm

    heap: list[tuple] = []
    n0 = _make_node(0.0, x_u, a0, au, ag0, bg0, agu, bgu)
    if n0 is not None:
        if n0[11] < best_f:
            best_x, best_f, best_box = n0[9], n0[11], (0.0, x_u)
        heapq.heappush(heap, n0)

    for _ in range(max_splits):
        if not heap:
            break
        node = heapq.heappop(heap)
        lb, lo, hi, alo, ahi, ag_l, bg_l, ag_h, bg_h, mid, am, _, agm, bgm = node
        if lb >= best_f - rel_obj_tol * max(1.0, abs(best_f)) or not (lo < mid < hi):
            break
        for sub in (
            _make_node(lo, mid, alo, am, ag_l, bg_l, agm, bgm),
            _make_node(mid, hi, am, ahi, agm, bgm, ag_h, bg_h),
        ):
            if sub is not None:
                if sub[11] < best_f:
                    best_x, best_f, best_box = sub[9], sub[11], (sub[1], sub[2])
                if sub[0] < best_f - rel_obj_tol * max(1.0, abs(best_f)):
                    heapq.heappush(heap, sub)

    if 0.0 < best_x < x_u:
        lo_b, hi_b = best_box
        _, _, _, ag_l, bg_l = _eval_fg(lo_b)
        _, _, _, ag_h, bg_h = _eval_fg(hi_b)
        if (ag_l - bg_l) <= 0.0 <= (ag_h - bg_h):
            for _ in range(32):
                mb = 0.5 * (lo_b + hi_b)
                _, _, _, ag_m, bg_m = _eval_fg(mb)
                if (ag_m - bg_m) <= 0.0:
                    lo_b = mb
                else:
                    hi_b = mb
            best_x = 0.5 * (lo_b + hi_b)
    return float((best_x * nu) / a_max)


@torch.no_grad()
def fit_unexplained_signal_var_mle(
    res_sq_tr: torch.Tensor,
    ctf_tr: torch.Tensor,
    shells: torch.Tensor,
    noise_shell: torch.Tensor,
    rho_prev_shell: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-shell 1D constrained MLE for unexplained-signal variance rho_k >= 0 (returning float32)."""
    c32 = _require_real_tensor(ctf_tr, "ctf_tr", 2)
    r_all = _require_real_tensor(res_sq_tr, "res_sq_tr", 2)
    if r_all.shape != c32.shape or not bool((r_all >= 0.0).all()):
        raise ValueError("Invalid residual/CTF tensors in fit_unexplained_signal_var_mle")
    noise32 = _require_real_tensor(noise_shell, "noise_shell", 1)
    shells = _checked_shell_ids(shells, c32.shape[1], len(noise32))
    c2_all = c32.square()
    uniq_sh = torch.unique(shells)
    _validate_variances(noise32, rho_shell=rho_prev_shell, shells_used=uniq_sh)
    rho_prev32 = None if rho_prev_shell is None else _require_real_tensor(rho_prev_shell, "rho_prev_shell", 1)
    rho_out = torch.zeros((len(noise32),), device=noise_shell.device, dtype=torch.float32)
    for k_val in uniq_sh.tolist():
        k = int(k_val)
        mask = shells == k
        nu = float(noise32[k].item())
        rp = None if rho_prev32 is None else float(rho_prev32[k].item())
        rho_out[k] = _solve_scalar_unexplained_var_shell(c2_all[:, mask].reshape(-1), r_all[:, mask].reshape(-1), nu, rho_prev=rp)
    return rho_out


def _class_frame_residual(s_ca: torch.Tensor, mass_ca: torch.Tensor, cs: torch.Tensor, offset: torch.Tensor) -> float:
    inv = cs * cs.new_tensor([1.0, -1.0])
    mass_raw = mass_ca.sum(1, keepdim=True)
    adjusted = s_ca - mass_ca[..., None] * _rotate_yx(offset[:, None], cs)
    safe_m = torch.where(mass_raw > 0.0, mass_raw, torch.ones_like(mass_raw))
    residual = torch.where(mass_raw > 0.0, _rotate_yx(adjusted, inv).sum(1) / safe_m, torch.zeros_like(offset))
    return float(residual.norm(dim=-1).max().item())


def _class_frame_gauge(
    s_ca: torch.Tensor,
    mass_ca: torch.Tensor,
    cs: torch.Tensor,
    enabled: bool = True,
) -> tuple[torch.Tensor, float]:
    inv = cs * cs.new_tensor([1.0, -1.0])
    mass_raw = mass_ca.sum(1, keepdim=True)
    if enabled:
        safe_mass = torch.where(mass_raw > 0.0, mass_raw, torch.ones_like(mass_raw))
        offset = torch.where(mass_raw > 0.0, _rotate_yx(s_ca, inv).sum(1) / safe_mass, torch.zeros_like(s_ca[:, 0]))
    else:
        offset = torch.zeros_like(s_ca[:, 0])
    return offset, _class_frame_residual(s_ca, mass_ca, cs, offset)


def _solve_whitened_map(
    h_real: torch.Tensor,
    g_real: torch.Tensor,
    l_prior: torch.Tensor,
    *,
    v_scale: float = 1.0,
) -> tuple[torch.Tensor, float]:
    """Solve tiny [dim, dim] (v_scale I + 2 L_0^T H L_0) u = 2 L_0^T g matching harmonic_stage0.py."""
    if not (math.isfinite(v_scale) and v_scale > 0.0):
        raise ValueError(f"Invalid v_scale={v_scale}")
    if (
        not isinstance(h_real, torch.Tensor)
        or not isinstance(g_real, torch.Tensor)
        or not isinstance(l_prior, torch.Tensor)
        or h_real.ndim != 2
        or g_real.ndim != 1
        or l_prior.ndim != 2
        or not bool(torch.isfinite(h_real).all() and torch.isfinite(g_real).all() and torch.isfinite(l_prior).all())
    ):
        raise ValueError("Invalid whitened MAP tensors")
    h = h_real.double()
    g = g_real.to(device=h.device, dtype=torch.float64)
    l = l_prior.to(device=h.device, dtype=torch.float64)
    n = len(g)
    if h.shape != (n, n) or l.shape[0] != n:
        raise ValueError("Whitened MAP matrix/vector shape mismatch")

    h_sym = 0.5 * (h + h.T)
    h_scale = float(h_sym.norm().item())
    if h_scale > 0.0:
        min_eig = float(torch.linalg.eigvalsh(h_sym).min().item())
        if min_eig < -1.0e-5 * max(1.0, h_scale):
            raise ValueError("Materially indefinite MAP normal matrix")

    m_dim = int(l.shape[1])
    a_mat = float(v_scale) * torch.eye(m_dim, device=h.device, dtype=torch.float64) + 2.0 * (l.T @ h_sym @ l)
    a_mat = 0.5 * (a_mat + a_mat.T)
    b_vec = 2.0 * (l.T @ g)

    chol, info = torch.linalg.cholesky_ex(a_mat)
    if int(info.item()) == 0:
        u = torch.cholesky_solve(b_vec[:, None], chol).squeeze(-1)
    else:
        evals, evecs = torch.linalg.eigh(a_mat)
        u = evecs @ ((evecs.T @ b_vec) / evals.clamp_min(float(v_scale)))

    theta = (l @ u).float()
    penalty = 0.5 * float(u.square().sum().item())
    return theta, penalty
