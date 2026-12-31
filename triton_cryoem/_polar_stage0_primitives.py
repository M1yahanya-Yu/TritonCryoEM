"""Polar-harmonic 2D basis, Hermitian parameterization, finite-grid EB moment solver,
and stdlib PNG mosaic helpers for half-set-isolated Stage 0 2D centering."""
from __future__ import annotations

import gc
import math
from pathlib import Path

import numpy as np
import torch

# Canonical power-of-two computational parameters (identical across all datasets)
N_TRAIN_CAP = 8192      # 2^13 training pool cap
EM_ITERS = 8            # 2^3 uniform EM iterations per block
EVAL_CHUNK = 4096       # 2^12 streaming chunk size for frozen full-stack E-step
COARSE_STEP_PX = 0.5    # 2^-1 px coarse center alignment lattice
FINE_STEP_PX = 0.0625   # 2^-4 px fine dyadic center alignment lattice


def _clear() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _solve_finite_grid_eb_sigma(grid_yx: torch.Tensor, target_r2: float) -> float:
    """Exact one-step finite-grid Empirical Bayes variance solver on discrete lattice `grid_yx`.

    Solves E_{p_v}[||g||^2] = target_r2 where p_v(g) proportional to exp(-||g||^2 / (2 * v)).
    Boundary cases:
      - target_r2 == 0.0       -> sigma = 0.0 (point mass at origin)
      - target_r2 >= unif_r2   -> sigma = math.inf (exact uniform prior on finite disk)
    """
    r2 = grid_yx.double().square().sum(dim=-1)
    if not bool((r2 == 0.0).any()) or not bool((r2 > 0.0).any()):
        raise ValueError("Shift lattice must contain the origin and at least one nonzero radius")
    unif_r2 = float(r2.mean().item())
    max_r2 = float(r2.max().item())
    if not math.isfinite(target_r2) or target_r2 < 0.0:
        raise ValueError(f"Invalid posterior second moment: {target_r2}")
    if target_r2 == 0.0:
        return 0.0
    if target_r2 >= unif_r2:
        return math.inf

    nz = r2[r2 > 0.0]
    min_step_r2 = float(nz.min().item())
    lo_logv = math.log(min_step_r2 / 64.0)
    hi_logv = math.log(max_r2 * 64.0)

    def _mean_r2(logv: float) -> float:
        v = math.exp(logv)
        logits = -0.5 * r2 / v
        w = torch.softmax(logits, dim=0)
        return float((w * r2).sum().item())

    # Adaptive bracketing with explicit verification before bisection (zero silent failure!)
    for _ in range(64):
        if _mean_r2(lo_logv) <= target_r2:
            break
        lo_logv -= 4.0
    for _ in range(64):
        if _mean_r2(hi_logv) >= target_r2:
            break
        hi_logv += 4.0
    f_lo, f_hi = _mean_r2(lo_logv), _mean_r2(hi_logv)
    if not (f_lo <= target_r2 <= f_hi):
        raise RuntimeError(f"Failed to bracket finite-grid EB moment: target={target_r2}, f_lo={f_lo}, f_hi={f_hi}")

    for _ in range(64):
        mid = 0.5 * (lo_logv + hi_logv)
        if _mean_r2(mid) < target_r2:
            lo_logv = mid
        else:
            hi_logv = mid
    return math.sqrt(math.exp(0.5 * (lo_logv + hi_logv)))


def build_radial_basis(radii: torch.Tensor, r_knots: torch.Tensor) -> torch.Tensor:
    """Piecewise-linear hat basis B_rad[J, R] on radial knots r_knots [R] (e.g. 1..k_max)."""
    r_knots = r_knots.to(device=radii.device, dtype=radii.dtype)
    n_r = len(r_knots)
    if n_r == 1:
        return torch.ones((len(radii), 1), device=radii.device, dtype=radii.dtype)
    step = (r_knots[1] - r_knots[0]).item()
    diff = (radii[:, None] - r_knots[None, :]).abs() / step
    b = (1.0 - diff).clamp_min(0.0)
    # Clamp outer values smoothly to nearest endpoint knot
    below = radii < r_knots[0]
    above = radii > r_knots[-1]
    if bool(below.any()):
        b[below, 0] = 1.0
    if bool(above.any()):
        b[above, -1] = 1.0
    return b


def make_shift_grid(extent_px: float, step_px: float, device: torch.device, circular: bool = False) -> torch.Tensor:
    """Return [Q, 2] shift grid in (dy, dx) detector pixels."""
    n = int(round(extent_px / step_px))
    axis = torch.arange(-n, n + 1, device=device, dtype=torch.float32) * float(step_px)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    grid = torch.stack((yy.reshape(-1), xx.reshape(-1)), dim=-1)
    if circular:
        grid = grid[grid.square().sum(dim=-1) <= (extent_px + 1e-4) ** 2]
    return grid.contiguous()


def build_phase_table(shifts: torch.Tensor, ky: torch.Tensor, kx: torch.Tensor, d: int) -> torch.Tensor:
    """Return phase[Q, J] = exp(-i * 2*pi/D * (s_y * ky + s_x * kx)) in complex64."""
    s64 = shifts.double()
    arg = -(2.0 * math.pi / float(d)) * (s64[:, 0:1] * ky.double()[None, :] + s64[:, 1:2] * kx.double()[None, :])
    return torch.complex(torch.cos(arg), torch.sin(arg)).to(torch.complex64)


def _hermitian_param_matrix(n_r: int, max_m: int, device: torch.device) -> torch.Tensor:
    """Linear map P_herm [R*(2M+1), R*(2M+1)] (complex128) from real params theta to complex t_{r,m}.

    Ordering of complex indices: u = r * (2M+1) + (m + M) for m in [-M..+M].
    Real param ordering:
      - m=0: r in [0..R-1] -> real t_{r,0}
      - m=1..M: for each r, (re, im) -> t_{r,m} = re + i*im, t_{r,-m} = (-1)^m (re - i*im).
    """
    n_modes = 2 * max_m + 1
    dim = n_r * n_modes
    p = torch.zeros((dim, dim), device=device, dtype=torch.complex128)
    col = 0
    for r in range(n_r):
        p[r * n_modes + max_m, col] = 1.0 + 0.0j
        col += 1
    for m in range(1, max_m + 1):
        sgn = -1.0 if (m % 2 == 1) else 1.0
        for r in range(n_r):
            idx_pos = r * n_modes + (max_m + m)
            idx_neg = r * n_modes + (max_m - m)
            p[idx_pos, col] = 1.0 + 0.0j
            p[idx_neg, col] = sgn + 0.0j
            col += 1
            p[idx_pos, col] = 0.0 + 1.0j
            p[idx_neg, col] = 0.0 - sgn * 1.0j
            col += 1
    return p


def enforce_hermitian_coeffs(t_crm: torch.Tensor) -> torch.Tensor:
    """Project [K, R, 2M+1] harmonic coefficients onto exact real-image Hermitian subspace."""
    max_m = (t_crm.shape[-1] - 1) // 2
    out = t_crm.clone()
    out[:, :, max_m] = out[:, :, max_m].real.to(out.dtype)
    for m in range(1, max_m + 1):
        sgn = -1.0 if (m % 2 == 1) else 1.0
        pos = out[:, :, max_m + m]
        neg = out[:, :, max_m - m]
        avg = 0.5 * (pos + sgn * neg.conj())
        out[:, :, max_m + m] = avg
        out[:, :, max_m - m] = sgn * avg.conj()
    return out


def pack_modes_fft(x: torch.Tensor, modes: torch.Tensor, n_angles: int) -> torch.Tensor:
    """Pack trailing harmonic axis (modes -M..+M) into length-A FFT buffer."""
    out = x.new_zeros((*x.shape[:-1], n_angles))
    idx = torch.remainder(modes, n_angles)
    out.index_copy_(-1, idx, x)
    return out


def templates_to_cartesian_2d(
    t_crm: torch.Tensor,
    r_knots: torch.Tensor,
    d: int,
    k_max: float,
    *,
    class_offset_yx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Evaluate polar harmonic templates [K, R, 2M+1] onto 2D rFFT grid [K, D, D//2+1]."""
    device = t_crm.device
    k_cls, n_r, n_modes = t_crm.shape
    max_m = (n_modes - 1) // 2
    modes = torch.arange(-max_m, max_m + 1, device=device, dtype=torch.long)

    ky_1d = (torch.fft.fftfreq(d, device=device) * d).round()
    kx_1d = torch.arange(d // 2 + 1, device=device, dtype=ky_1d.dtype)
    yy, xx = torch.meshgrid(ky_1d, kx_1d, indexing="ij")
    rr = torch.sqrt(xx * xx + yy * yy)
    phi = torch.atan2(yy, xx)
    valid = (rr > 0.0) & (rr <= k_max) & (2*xx < d) & (2*yy.abs() < d)

    r_val = rr[valid]
    phi_val = phi[valid]
    b_rad = build_radial_basis(r_val, r_knots).to(t_crm.real.dtype)  # [J_all, R]
    exp_m = torch.exp(1j * (phi_val[:, None].double() * modes[None, :].double())).to(t_crm.dtype)  # [J_all, 2M+1]
    # t_cm_at_j = sum_r t_{c,r,m} b_r(k_j) -> [K, J_all, 2M+1]
    t_eval = torch.einsum("crm,jr,jm->cj", t_crm, b_rad.to(t_crm.dtype), exp_m)
    if class_offset_yx is not None:
        t_eval *= build_phase_table(class_offset_yx, yy[valid], xx[valid], d).to(t_eval.dtype)

    out = torch.zeros((k_cls, d, d // 2 + 1), device=device, dtype=t_crm.dtype)
    out[:, valid] = t_eval
    # Enforce exact Hermitian symmetry on kx == 0 column
    neg_y = (-torch.arange(d, device=device)) % d
    c0 = out[:, :, 0]
    out[:, :, 0] = 0.5 * (c0 + c0.index_select(1, neg_y).conj())
    out[:, 0, 0] = 0.0
    return out


def _rotate_yx(v: torch.Tensor, cs: torch.Tensor) -> torch.Tensor:
    """R_alpha in detector (y,x) order. cs holds (cos alpha,sin alpha)."""
    y, x = v.unbind(-1)
    c, s = cs.unbind(-1)
    return torch.stack((c*y + s*x, c*x - s*y), -1)


def _normal_moments(r_tr, c2v_b, dm_idx_fft):
    r_hat = torch.fft.fft(r_tr, dim=-1).index_select(-1, dm_idx_fft)
    return torch.einsum("bcd,bj->cjd", r_hat.to(torch.complex128), c2v_b.to(torch.complex128))


def _normal_from_moments(m_cjd, b_rad, exp_dm_phi, dm_pair_idx):
    # Phi* Phi contributes exp(+i (m'-m) phi) times FFT(r)[(m'-m) mod A].
    b = b_rad.to(torch.complex128)
    h = torch.einsum("cjd,jr,js->crsd", m_cjd * exp_dm_phi[None], b, b)
    dim = b.shape[1] * dm_pair_idx.shape[0]
    return h[:, :, :, dm_pair_idx].permute(0, 1, 3, 2, 4).reshape(len(h), dim, dim)


def _write_gray_png(img_u8: np.ndarray, path: Path) -> None:
    """Write a 2D uint8 grayscale array as PNG using stdlib only (no matplotlib/PIL dependency)."""
    import struct
    import zlib

    h, w = img_u8.shape
    raw_rows = b"".join(b"\x00" + img_u8[r].tobytes() for r in range(h))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw_rows, 6)) + _chunk(b"IEND", b"")
    path.write_bytes(png)


def _norm_tile_u8(arr: np.ndarray, scale_up: int = 3) -> np.ndarray:
    lo, hi = np.percentile(arr, [0.5, 99.5])
    u8 = np.clip((arr - lo) * 255.0 / max(float(hi - lo), 1e-12), 0.0, 255.0).astype(np.uint8)
    if scale_up > 1:
        u8 = np.repeat(np.repeat(u8, scale_up, axis=0), scale_up, axis=1)
    return u8


def _save_2d_mosaic(templates_2d: torch.Tensor, path: Path, title: str) -> None:
    del title
    k, d, _ = templates_2d.shape
    rho = torch.fft.fftshift(torch.fft.irfft2(templates_2d, s=(d, d)), dim=(-2, -1)).cpu().numpy()
    cols = min(4, k)
    rows = math.ceil(k / cols)
    c0, c1 = d // 2 - 36, d // 2 + 36
    tile_sz = (c1 - c0) * 3
    pad = 6
    canvas = np.full((rows * tile_sz + (rows + 1) * pad, cols * tile_sz + (cols + 1) * pad), 20, dtype=np.uint8)
    for i in range(k):
        r, c = divmod(i, cols)
        y0 = pad + r * (tile_sz + pad)
        x0 = pad + c * (tile_sz + pad)
        canvas[y0 : y0 + tile_sz, x0 : x0 + tile_sz] = _norm_tile_u8(rho[i, c0:c1, c0:c1], scale_up=3)
    _write_gray_png(canvas, path)
