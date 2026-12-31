"""Shared physical geometry, NNLS CTF^2 noise whitening, conical 3D FSC, and marginal 3DVA L-BFGS
primitives for experimental Class A GPCR (EMPIAR-10786) differentiable cryo-EM benchmarks."""
from __future__ import annotations

import gc
import json
import math
import os
import pathlib
import time

import mrcfile
import numpy as np
from scipy.ndimage import affine_transform
import torch
import torch.nn.functional as F

from benchmarks.cryoem import empiar10786_blind_io as iog
from triton_cryoem.ab_initio import evaluate_ctf
from triton_cryoem.autograd import (
    backproject_2d_to_3d,
    build_micelle_basis,
    micelle_deflate_residual,
    project_3d_to_2d,
)
from triton_cryoem.micelle import AnnularMicelleDeflator

DATA = pathlib.Path(os.environ.get("TRITON_CRYOEM_DATA_ROOT", r"F:\triton_cryoem_data"))


D = 128
D0 = 320
APIX_D0 = 0.835
FOV = D0 * APIX_D0  # 267.2 A
APIX = FOV / D      # 2.0875 A/px

# Physical resolution specifications (Angstroms)
DEMO_A_RECON_RES_A = 5.5       # High-res reconstruction cutoff
DEMO_A_EVAL_LO_A = 35.0        # Above low-frequency micelle/box envelope
DEMO_A_EVAL_HI_A = 7.5         # Secondary-structure / alpha-helix separation band
DEMO_A_CONE_DEG = 25.0         # Matches manuscript Fig. 7 missing-cone geometry (tilt <= 25 deg -> 65 deg missing cone)
DEMO_B1_RES_A = 12.0           # Full-stack exploratory 3DVA resolution
DEMO_B2_RES_A = 8.3            # Hinge-mode 3DVA resolution
OLS_CAL_LO_A = 15.0            # Lower edge of protein OLS band (strictly above 16-50 A micelle band)
ATOM_COVALENT_SIGMA_A = 1.5    # Standard heavy-atom covalent density width
MICELLE_BAND_A = (16.0, 50.0)  # Detergent LMNG/GDN/CHS annular band (physical acquisition prior)

# Canonical power-of-two optimization budgets & symmetric log-spaced CV grids
LBFGS_ITERS = 32               # 2^5 identical in CV and final runs
LBFGS_HISTORY = 16             # 2^4
WIENER_LOG10_GRID = (-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0)
TV_LOG10_GRID = (-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0)
# Dyadic physical angular dispersion sweep: +-1 sigma corresponds to +-1.5 deg, +-3.0 deg, +-6.0 deg
HINGE_SIGMA_SWEEP_DEG = (1.5, 3.0, 6.0)

COMPACT_DIR = DATA / "empiar10786_compact"
BLIND_DIR = DATA / "empiar10786_c1_blind_v3"
GPCR_DIR = DATA / "empiar10786_gpcr"
PDB_7RMI = GPCR_DIR / "_7rmi_registered.pdb"


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _clear() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _res_to_shell_floor(res_A: float) -> int:
    r = math.floor(FOV / res_A)
    if r < 1 or r > D // 2 - 2:
        raise ValueError(f"Resolution {res_A} A maps to invalid projector shell r={r} for D={D}")
    return r


def _real_to_half(v: torch.Tensor) -> torch.Tensor:
    return torch.fft.rfftn(torch.fft.fftshift(v, dim=(-3, -2, -1)), dim=(-3, -2, -1))


def _half_to_real(V: torch.Tensor) -> torch.Tensor:
    return torch.fft.fftshift(torch.fft.irfftn(V, s=(D, D, D)), dim=(-3, -2, -1))


def _spd_cholesky_solve_and_logdet(sys_m: torch.Tensor, rhs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact batched Cholesky factorization, solve, and log-determinant for small KxK SPD systems.

    Implemented with pure functional elementwise PyTorch ops in float64 (zero rocSOLVER batched
    Cholesky workspace calls, avoiding Windows ROCm rocSOLVER state corruption) with explicit
    strict-positivity verification on every Cholesky diagonal.
    """
    b_sz, k_dim, k_dim2 = sys_m.shape
    if k_dim != k_dim2 or rhs.shape != (b_sz, k_dim):
        raise ValueError(f"Expected sys_m [B, K, K] and rhs [B, K], got {tuple(sys_m.shape)} and {tuple(rhs.shape)}")
    m64 = sys_m.double()
    r64 = rhs.double()
    l_rows: list[list[torch.Tensor]] = []
    for i in range(k_dim):
        row_i: list[torch.Tensor] = []
        for j in range(i):
            s = m64[:, i, j]
            for p in range(j):
                s = s - row_i[p] * l_rows[j][p]
            row_i.append(s / l_rows[j][j])
        diag_sq = m64[:, i, i]
        for p in range(i):
            diag_sq = diag_sq - row_i[p].square()
        if not bool((torch.isfinite(diag_sq) & (diag_sq > 0.0)).all()):
            raise RuntimeError(f"Cholesky SPD check failed on diagonal {i}")
        row_i.append(torch.sqrt(diag_sq))
        l_rows.append(row_i)

    y_cols: list[torch.Tensor] = []
    for i in range(k_dim):
        s = r64[:, i]
        for p in range(i):
            s = s - l_rows[i][p] * y_cols[p]
        y_cols.append(s / l_rows[i][i])

    z_cols: list[torch.Tensor | None] = [None] * k_dim
    for i in range(k_dim - 1, -1, -1):
        s = y_cols[i]
        for p in range(i + 1, k_dim):
            z_p = z_cols[p]
            assert z_p is not None
            s = s - l_rows[p][i] * z_p
        z_cols[i] = s / l_rows[i][i]

    zh = torch.stack([z for z in z_cols if z is not None], dim=-1).to(rhs.dtype)
    logdet = (2.0 * sum(torch.log(l_rows[i][i]) for i in range(k_dim))).to(rhs.dtype)
    return zh, logdet


def _indep_disk_2d(r_cut: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent non-DC half-disk modes within exact Euclidean radius <= r_cut (each pair once)."""
    ky = (torch.fft.fftfreq(D, device=device) * D).round().long()
    kx = torch.arange(D // 2 + 1, device=device, dtype=torch.long)
    yy, xx = torch.meshgrid(ky, kx, indexing="ij")
    r2 = xx.square() + yy.square()
    disk = (r2 > 0) & (r2 <= r_cut * r_cut) & ((xx > 0) | ((xx == 0) & (yy > 0)))
    sh = r2.double().sqrt().round().long()
    return disk, xx, yy, sh


def _crop_rfft3(V320: torch.Tensor, d: int = D) -> torch.Tensor:
    d0 = V320.shape[0]
    h = d // 2
    idx = torch.tensor(list(range(0, h)) + list(range(d0 - h, d0)), dtype=torch.long)
    out = V320[idx][:, idx][:, :, : h + 1].clone()
    out[h, :, :] = 0
    out[:, h, :] = 0
    out[:, :, h] = 0
    return out


def _downsample_320_to_128(arr320: np.ndarray, *, is_mask: bool = False) -> torch.Tensor:
    t = torch.from_numpy(np.array(arr320, dtype=np.float32, copy=True))[None, None]
    out = F.interpolate(t, size=(D, D, D), mode="trilinear", align_corners=False)[0, 0]
    return out.clamp(0.0, 1.0) if is_mask else out


def _bandlimit_real_3d(v: torch.Tensor, r_cut: int) -> torch.Tensor:
    V = _real_to_half(v)
    k3 = (torch.fft.fftfreq(D, device=v.device) * D).round().float()
    kz, ky, kx = torch.meshgrid(k3, k3, torch.arange(D // 2 + 1, device=v.device, dtype=torch.float32), indexing="ij")
    mask = (kz * kz + ky * ky + kx * kx) <= float(r_cut * r_cut)
    return _half_to_real(V * mask)


def _read_dense_subset(st: iog.Stream, indices: np.ndarray, device: torch.device) -> torch.Tensor:
    k = st.count_for_radius(D // 2 - 2)  # Verified Band 0 compact boundary (r <= 62)
    x = st.tbl["kx"][:k].long()
    y = st.tbl["ky"][:k].long()
    if int(x.max().item()) >= D // 2 or int(y.abs().max().item()) >= D // 2:
        raise ValueError("Compact Band 0 storage exceeded D=128 rFFT grid bounds")
    idx_flat = ((y % D) * (D // 2 + 1) + x).to(device)
    pos = torch.where((x == 0) & (y > 0))[0]
    neg_idx = (((-y[pos]) % D) * (D // 2 + 1)).to(device)
    pos = pos.to(device)

    n = len(indices)
    out = torch.zeros((n, D, D // 2 + 1), dtype=torch.complex64, device=device)
    order = np.argsort(indices)
    sorted_idx = indices[order]
    ptr = 0
    for i0 in range(0, st.N, 1024):
        i1 = min(st.N, i0 + 1024)
        p_start = ptr
        while ptr < n and sorted_idx[ptr] < i1:
            ptr += 1
        if ptr == p_start:
            continue
        batch = st.read_compact_batch(i0, i1, k, device)
        local_rows = torch.from_numpy((sorted_idx[p_start:ptr] - i0).astype(np.int64)).to(device)
        sel_b = batch.index_select(0, local_rows)
        dst_rows = torch.from_numpy(order[p_start:ptr].astype(np.int64)).to(device)
        tmp = torch.zeros((len(local_rows), D * (D // 2 + 1)), dtype=torch.complex64, device=device)
        tmp.index_copy_(1, idx_flat, sel_b)
        tmp.index_copy_(1, neg_idx, sel_b.index_select(1, pos).conj_physical())
        tmp[:, 0] = 0
        out.index_copy_(0, dst_rows, tmp.view(-1, D, D // 2 + 1))
    return out


def _recenter_disk_observations(
    obs_disk: torch.Tensor,
    shifts: torch.Tensor,
    kx_al: torch.Tensor,
    ky_al: torch.Tensor,
) -> torch.Tensor:
    """Apply exact positive Fourier phase ramp exp(+i 2pi/D (S_y ky + S_x kx)) to recenter observations to origin."""
    ph = (2.0 * math.pi / float(D)) * (
        shifts[:, 0:1].double() * ky_al[None, :].double()
        + shifts[:, 1:2].double() * kx_al[None, :].double()
    )
    rot = torch.polar(torch.ones_like(ph), ph).to(torch.complex64)
    return obs_disk * rot


@torch.no_grad()
def _estimate_acquisition_noise_var_ctf2(
    obs: torch.Tensor,
    C: torch.Tensor,
    r_cut: int,
) -> torch.Tensor:
    """Exact training-only 2-parameter NNLS CTF^2 regression for per-quadrature noise variance sigma_r^2.

    Solves min_{a>=0, b>=0} sum (|Y|^2 - (a + b * CTF^2))^2 per shell strictly on independent non-DC
    modes inside Euclidean radius r <= r_cut. Raises explicitly on unidentifiable or zero-noise shells
    (zero ad-hoc fallbacks, zero `1e-30` clamps).
    """
    dev = obs.device
    disk, xx, yy, sh = _indep_disk_2d(r_cut, dev)
    kx_al, ky_al = xx[disk], yy[disk]
    sh_al = sh[disk]
    coords = torch.stack((kx_al, ky_al), dim=-1).float()
    n_tot = int(obs.shape[0])

    sum_1 = torch.zeros(D, dtype=torch.float64, device=dev)
    sum_x = torch.zeros(D, dtype=torch.float64, device=dev)
    sum_p = torch.zeros(D, dtype=torch.float64, device=dev)
    for i0 in range(0, n_tot, 2048):
        i1 = min(n_tot, i0 + 2048)
        y_b = obs[i0:i1, disk].to(torch.complex128)
        p_b = y_b.real.square() + y_b.imag.square()
        c2_b = evaluate_ctf(C[i0:i1], coords, D).double().square()
        nb = float(i1 - i0)
        sum_1.scatter_add_(0, sh_al, torch.full((len(sh_al),), nb, dtype=torch.float64, device=dev))
        sum_x.scatter_add_(0, sh_al, c2_b.sum(dim=0))
        sum_p.scatter_add_(0, sh_al, p_b.sum(dim=0))

    valid = sum_1 > 0
    mx = torch.zeros(D, dtype=torch.float64, device=dev)
    mp = torch.zeros(D, dtype=torch.float64, device=dev)
    mx[valid] = sum_x[valid] / sum_1[valid]
    mp[valid] = sum_p[valid] / sum_1[valid]

    # Second pass: exact centered sufficient statistics (prevents catastrophic cancellation in Var(x))
    s_dx2 = torch.zeros(D, dtype=torch.float64, device=dev)
    s_dxdp = torch.zeros(D, dtype=torch.float64, device=dev)
    s_xx = torch.zeros(D, dtype=torch.float64, device=dev)
    s_xp = torch.zeros(D, dtype=torch.float64, device=dev)
    mx_j = mx[sh_al]
    mp_j = mp[sh_al]
    for i0 in range(0, n_tot, 2048):
        i1 = min(n_tot, i0 + 2048)
        y_b = obs[i0:i1, disk].to(torch.complex128)
        p_b = y_b.real.square() + y_b.imag.square()
        c2_b = evaluate_ctf(C[i0:i1], coords, D).double().square()
        dx = c2_b - mx_j[None, :]
        dp = p_b - mp_j[None, :]
        s_dx2.scatter_add_(0, sh_al, dx.square().sum(dim=0))
        s_dxdp.scatter_add_(0, sh_al, (dx * dp).sum(dim=0))
        s_xx.scatter_add_(0, sh_al, c2_b.square().sum(dim=0))
        s_xp.scatter_add_(0, sh_al, (c2_b * p_b).sum(dim=0))

    if not bool((s_dx2[valid] > 0).all()):
        raise RuntimeError("Unidentifiable CTF^2 regression: zero CTF^2 variance on a valid shell")
    slope = torch.zeros(D, dtype=torch.float64, device=dev)
    slope[valid] = (s_dxdp[valid] / s_dx2[valid]).clamp_min(0.0)
    intercept = torch.zeros(D, dtype=torch.float64, device=dev)
    intercept[valid] = mp[valid] - slope[valid] * mx[valid]

    # Exact 2-parameter NNLS boundary check (R2-P0-07): if intercept <= 0, true NNLS has intercept = 0
    boundary = valid & (intercept <= 0.0)
    if bool(boundary.any()):
        slope[boundary] = s_xp[boundary] / s_xx[boundary]
        intercept[boundary] = 0.0
        bad_shells = torch.nonzero(boundary, as_tuple=True)[0].cpu().tolist()
        raise RuntimeError(f"Exact NNLS CTF^2 regression hit zero noise variance on shells {bad_shells}; cannot whiten")

    var_sh = torch.full((D,), float("nan"), dtype=torch.float64, device=dev)
    var_sh[valid] = 0.5 * intercept[valid]  # Exact per-quadrature (Re/Im) acquisition noise variance
    if not (torch.isfinite(var_sh[valid]).all() and (var_sh[valid] > 0).all()):
        raise RuntimeError("Invalid NNLS acquisition noise variance")
    return var_sh.float()


def _project_chunked(V: torch.Tensor, R: torch.Tensor, C: torch.Tensor, S: torch.Tensor | None, r_cut: int, *, acc_dtype=torch.float32, chunk: int = 512) -> torch.Tensor:
    outs = []
    for i0 in range(0, len(R), chunk):
        i1 = min(len(R), i0 + chunk)
        si = None if S is None else S[i0:i1]
        outs.append(project_3d_to_2d(V, R[i0:i1], ctf_params=C[i0:i1], shifts=si, fourier_radius_cutoff=r_cut, acc_dtype=acc_dtype))
    return torch.cat(outs, dim=0)


def _huber_tv_3d(v: torch.Tensor, eps: float) -> torch.Tensor:
    """Exact piecewise Huber total variation penalty."""
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"Invalid Huber transition eps={eps}")

    def _pen(d: torch.Tensor) -> torch.Tensor:
        a = d.abs()
        return torch.where(a <= eps, d.square() / (2.0 * eps), a - 0.5 * eps).sum()

    return _pen(v[:, :, 1:] - v[:, :, :-1]) + _pen(v[:, 1:, :] - v[:, :-1, :]) + _pen(v[1:, :, :] - v[:-1, :, :])


def _blind_gradient_scale(v: torch.Tensor) -> float:
    """Scale-invariant blind Huber transition = median positive 3D finite-difference magnitude (zero mask access)."""
    dx = v[:-1, :-1, 1:] - v[:-1, :-1, :-1]
    dy = v[:-1, 1:, :-1] - v[:-1, :-1, :-1]
    dz = v[1:, :-1, :-1] - v[:-1, :-1, :-1]
    gmag = torch.sqrt(dx.square() + dy.square() + dz.square())
    nz = gmag[gmag > 0]
    if nz.numel() == 0:
        raise RuntimeError("Degenerate flat pilot volume with zero gradients")
    val = float(nz.median().item())
    if not math.isfinite(val) or val <= 0.0:
        raise RuntimeError(f"Invalid blind gradient scale: {val}")
    return val


def _corr(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor | None = None) -> float:
    if mask is not None:
        w = mask.float()
        ws = float(w.sum().item())
        if ws <= 0.0:
            raise ValueError("Empty correlation mask")
        da = (a - (a * w).sum() / ws) * w.sqrt()
        db = (b - (b * w).sum() / ws) * w.sqrt()
    else:
        da = a - a.mean()
        db = b - b.mean()
    denom = float((da.norm() * db.norm()).item())
    if denom <= 0.0 or not math.isfinite(denom):
        return float("nan")
    return float((da * db).sum().item() / denom)


def _rotated_conical_fsc_3d(
    V_est: torch.Tensor,
    V_ref: torch.Tensor,
    axis_xyz: torch.Tensor,
    r_cut: int,
    *,
    cone_deg: float = DEMO_A_CONE_DEG,
    eval_lo_A: float = DEMO_A_EVAL_LO_A,
    eval_hi_A: float = DEMO_A_EVAL_HI_A,
) -> dict:
    """Conical 3D FSC along arbitrary unit viewing axis_xyz with exact sqrt(3) trilinear-stencil margin (R2-P0-09)."""
    dev = V_est.device
    u = (axis_xyz / axis_xyz.norm()).to(dev).float()
    k3 = (torch.fft.fftfreq(D, device=dev) * D).round().float()
    kz, ky, kx = torch.meshgrid(k3, k3, torch.arange(D // 2 + 1, device=dev, dtype=torch.float32), indexing="ij")
    kr = torch.sqrt(kz * kz + ky * ky + kx * kx)
    k_par = (kx * u[0] + ky * u[1] + kz * u[2]).abs()
    k_perp = torch.sqrt((kr * kr - k_par * k_par).clamp_min(0.0))
    sh = kr.round().long()
    m3 = torch.where((kx == 0) | (kx == D // 2), 1.0, 2.0)
    sin_c = math.sin(math.radians(cone_deg))
    cos_c = math.cos(math.radians(cone_deg))
    signed_dist = k_par * cos_c - k_perp * sin_c
    # Exact Euclidean half-support radius of 3D [-1, +1]^3 trilinear interpolation stencil is sqrt(3) voxels
    margin = math.sqrt(3.0)
    in_cone = (signed_dist > margin) & (kr <= float(r_cut))
    in_sampled = (signed_dist < -margin) & (kr <= float(r_cut))

    def _curve(region: torch.Tensor) -> tuple[list[float], float | None]:
        vals: list[float] = []
        for r in range(1, r_cut + 1):
            m = (sh == r) & region
            if not m.any():
                vals.append(float("nan"))
                continue
            w = m3[m]
            a, b = V_est[m], V_ref[m]
            den = float(torch.sqrt((w * a.abs().square()).sum() * (w * b.abs().square()).sum()).item())
            if den <= 0.0:
                vals.append(float("nan"))
                continue
            num = float((w * (a.real * b.real + a.imag * b.imag)).sum().item())
            vals.append(num / den)

        def _cross(thr: float) -> float | None:
            for i in range(1, len(vals)):
                p, c = vals[i - 1], vals[i]
                if not (math.isfinite(p) and math.isfinite(c)):
                    continue
                if p >= thr and c < thr:
                    rc = float(i) + (thr - p) / (c - p)
                    return round(FOV / rc, 3)
            return None

        return vals, _cross(0.5)

    # Unrestricted full-band curves for resolution crossings
    _, r05_all = _curve(kr <= float(r_cut))
    _, r05_cone = _curve(in_cone)
    # R3-P0-03: Exact continuous squared-radius physical band mask BEFORE shell correlation averaging
    r2_3d = kz.double().square() + ky.double().square() + kx.double().square()
    r_lo_phys = FOV / eval_lo_A
    r_hi_phys = min(FOV / eval_hi_A, float(r_cut))
    in_eval_band = (r2_3d >= r_lo_phys * r_lo_phys) & (r2_3d <= r_hi_phys * r_hi_phys)
    fsc_all_band, _ = _curve(in_eval_band)
    fsc_cone_band, _ = _curve(in_cone & in_eval_band)
    fsc_samp_band, _ = _curve(in_sampled & in_eval_band)
    cone_slice = [x for x in fsc_cone_band if math.isfinite(x)]
    samp_slice = [x for x in fsc_samp_band if math.isfinite(x)]
    all_slice = [x for x in fsc_all_band if math.isfinite(x)]
    return {
        "eval_band_A": [eval_lo_A, eval_hi_A],
        "eval_band_radii_exact": [round(r_lo_phys, 4), round(r_hi_phys, 4)],
        "boundary_margin_vox": round(margin, 4),
        "valid_cone_shells_in_band": len(cone_slice),
        "mean_cone_fsc": round(float(np.mean(cone_slice)), 4) if cone_slice else None,
        "mean_samp_fsc": round(float(np.mean(samp_slice)), 4) if samp_slice else None,
        "mean_all_fsc": round(float(np.mean(all_slice)), 4) if all_slice else None,
        "res05_cone_A": r05_cone,
        "res05_all_A": r05_all,
    }


def _load_v3_registration() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load exact archived rigid transform mapping 7RMI/EMD-24572 frame into native `c1_blind_v3` frame."""
    vs_path = BLIND_DIR / "validation" / "validation_summary.json"
    vs = json.loads(vs_path.read_text(encoding="utf-8"))
    if int(vs.get("hand", 0)) != 1:
        raise RuntimeError(f"Expected hand==1 in {vs_path}, got {vs.get('hand')}")
    r_zyx = np.asarray(vs["Rzyx"], dtype=np.float64)
    sh_zyx_320 = np.asarray(vs["sh_opt"], dtype=np.float64)
    if r_zyx.shape != (3, 3) or not np.allclose(r_zyx.T @ r_zyx, np.eye(3), atol=1e-5) or np.linalg.det(r_zyx) <= 0.0:
        raise RuntimeError("Invalid rigid rotation Rzyx in validation_summary.json")
    if sh_zyx_320.shape != (3,) or not np.isfinite(sh_zyx_320).all():
        raise RuntimeError("Invalid rigid shift sh_opt in validation_summary.json")
    p_swap = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    r_xyz = p_swap @ r_zyx @ p_swap
    sh_xyz_A = sh_zyx_320[::-1] * float(APIX_D0)
    return r_zyx, r_xyz, sh_zyx_320, sh_xyz_A


def _warp_7rmi_vol_to_v3(vol_128: torch.Tensor) -> torch.Tensor:
    """Warp a 128^3 volume from 7RMI/EMD-24572 frame into native `c1_blind_v3` frame."""
    r_zyx, _, sh_zyx_320, _ = _load_v3_registration()
    c128 = np.array([D / 2.0, D / 2.0, D / 2.0], dtype=np.float64)
    sh_128 = sh_zyx_320 * (float(D) / float(D0))
    off = c128 - r_zyx.T @ c128 + sh_128
    arr = vol_128.detach().cpu().float().numpy()
    warped = affine_transform(arr, r_zyx.T, offset=off, order=1, mode="constant", cval=0.0).astype(np.float32)
    return torch.from_numpy(warped).to(vol_128.device)


def _parse_7rmi_chains() -> dict[str, np.ndarray]:
    """Parse heavy atoms of PDB 7RMI and map coordinates directly into the native `c1_blind_v3` frame."""
    _, r_xyz, _, sh_xyz_A = _load_v3_registration()
    center_A = np.array([FOV / 2.0, FOV / 2.0, FOV / 2.0], dtype=np.float64)
    by_c: dict[str, list[list[float]]] = {}
    for ln in PDB_7RMI.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ln.startswith("ATOM  "):
            elem = ln[76:78].strip()
            name = ln[12:16].strip()
            if elem == "H" or (not elem and name.startswith("H")):
                continue
            by_c.setdefault(ln[21].strip(), []).append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
    chains = {}
    for ch, pts in by_c.items():
        xyz_7r = np.asarray(pts, dtype=np.float64)
        chains[ch] = (xyz_7r - center_A - sh_xyz_A) @ r_xyz.T + center_A
    missing = {"R", "A", "B", "G"}.difference(chains)
    if missing:
        raise ValueError(f"PDB 7RMI missing required chains: {sorted(missing)}")
    return chains


def _dominant_viewing_axis_h1(R_h1: torch.Tensor) -> torch.Tensor:
    """Principal preferred viewing axis of Half-1 particles (top eigenvector of viewing-direction covariance)."""
    vz = R_h1.float()[:, :, 2].cpu().numpy().astype(np.float64)
    _, evecs = np.linalg.eigh(vz.T @ vz / float(len(vz)))
    ax = evecs[:, -1]
    if ax[2] < 0.0:
        ax = -ax
    return torch.tensor(ax / np.linalg.norm(ax), dtype=torch.float32)


def _tm_topview_axis(chains: dict[str, np.ndarray]) -> torch.Tensor:
    pts = chains["R"]
    c = pts - pts.mean(0, keepdims=True)
    _, evecs = np.linalg.eigh(c.T @ c / len(c))
    ax = evecs[:, -1]
    if ax[2] < 0:
        ax = -ax
    return torch.tensor(ax, dtype=torch.float32)


@torch.no_grad()
def _build_aligned_prot_and_mic_masks(
    chains_v3: dict[str, np.ndarray],
    res_A: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Post-fit evaluation masks in native `c1_blind_v3` frame: full map mask, atomic half-max `mask_prot`, and disjoint `mask_mic`."""
    with mrcfile.open(str(BLIND_DIR / "postprocess" / "mask.mrc"), permissive=True) as m:
        mask_map = _downsample_320_to_128(m.data, is_mask=True).to(device)
    all_xyz = np.concatenate(list(chains_v3.values()), axis=0)
    v_pdb = _half_to_real(_exact_atomic_rfft3(all_xyz, FOV / res_A, device)).float()
    p_max = float(v_pdb.max().item())
    if not (math.isfinite(p_max) and p_max > 0.0):
        raise RuntimeError("Degenerate aligned atomic density while constructing evaluation masks")
    mask_map_bin = (mask_map >= 0.5).float()
    mask_prot = mask_map_bin * (v_pdb >= 0.5 * p_max).float()
    mask_mic = mask_map_bin - mask_prot
    if float(mask_prot.sum().item()) <= 0.0 or float(mask_mic.sum().item()) <= 0.0:
        raise RuntimeError("Empty post-fit protein or micelle evaluation mask")
    return mask_map, mask_prot, mask_mic


@torch.no_grad()
def _exact_atomic_rfft3(xyz_A: np.ndarray, r_hi_phys: float, device: torch.device) -> torch.Tensor:
    """Exact continuous atomic 3D Fourier structure factor inside exact Euclidean radius <= r_hi_phys."""
    vox_centered = torch.from_numpy((xyz_A / APIX - D / 2.0).astype(np.float64)).to(device)
    if bool((vox_centered.abs() > (D / 2.0)).any()):
        raise ValueError("Atomic coordinates fall outside the physical volume box")
    k3 = (torch.fft.fftfreq(D, device=device) * D).round().double()
    kz, ky, kx = torch.meshgrid(k3, k3, torch.arange(D // 2 + 1, device=device, dtype=torch.float64), indexing="ij")
    r2 = kz.square() + ky.square() + kx.square()
    in_ball = r2 <= float(r_hi_phys * r_hi_phys)
    iz, iy, ix = torch.nonzero(in_ball, as_tuple=True)
    k_vec = torch.stack((kx[in_ball], ky[in_ball], kz[in_ball]), dim=-1)
    sigma_vox = ATOM_COVALENT_SIGMA_A / APIX
    gauss = torch.exp(-0.5 * (2.0 * math.pi * sigma_vox / float(D)) ** 2 * r2[in_ball])

    M = len(iz)
    out_vals = torch.zeros((M,), device=device, dtype=torch.complex128)
    scale = -2.0 * math.pi / float(D)
    for m0 in range(0, M, 2048):
        m1 = min(M, m0 + 2048)
        ph = scale * (k_vec[m0:m1] @ vox_centered.T)
        out_vals[m0:m1] = gauss[m0:m1] * torch.complex(torch.cos(ph).sum(dim=1), torch.sin(ph).sum(dim=1))

    V = torch.zeros((D, D, D // 2 + 1), device=device, dtype=torch.complex64)
    V[iz, iy, ix] = out_vals.to(torch.complex64)
    return V


def _calibrate_pdb_to_v1_fourier_ols(
    V_pdb_static: torch.Tensor,
    V1_128: torch.Tensor,
    res_lo_A: float,
    res_hi_A: float,
) -> tuple[float, float]:
    """Exact physical Fourier-band OLS calibration strictly inside [FOV/res_lo_A, FOV/res_hi_A] (R2-P0-06)."""
    dev = V1_128.device
    k3 = (torch.fft.fftfreq(D, device=dev) * D).round().double()
    kz, ky, kx = torch.meshgrid(k3, k3, torch.arange(D // 2 + 1, device=dev, dtype=torch.float64), indexing="ij")
    r2 = kz.square() + ky.square() + kx.square()
    r_lo = FOV / res_lo_A
    r_hi = FOV / res_hi_A
    band = (r2 >= r_lo * r_lo) & (r2 <= r_hi * r_hi)
    m3 = torch.where((kx == 0) | (kx == D // 2), 1.0, 2.0).double()
    w = m3[band]
    a = V_pdb_static[band].to(torch.complex128)
    b = V1_128[band].to(torch.complex128)
    num = float((w * (a.real * b.real + a.imag * b.imag)).sum().item())
    den_a = float((w * a.abs().square()).sum().item())
    den_b = float((w * b.abs().square()).sum().item())
    if not (math.isfinite(den_a) and den_a > 0.0 and math.isfinite(den_b) and den_b > 0.0):
        raise RuntimeError("Degenerate Fourier-band OLS calibration")
    alpha = num / den_a
    fsc_band = num / math.sqrt(den_a * den_b)
    if not (math.isfinite(alpha) and alpha > 0.0):
        raise RuntimeError(f"Non-positive OLS amplitude calibration alpha={alpha} (band FSC={fsc_band:.4f})")
    return alpha, fsc_band


def _save_mrc(path: pathlib.Path, vol: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with mrcfile.new(str(path), overwrite=True) as m:
        m.set_data(vol.detach().cpu().float().numpy())
        m.voxel_size = (APIX, APIX, APIX)
        m.update_header_stats()


def _fit_marginal_3dva_lbfgs(
    r_tgt: torch.Tensor,
    R: torch.Tensor,
    C: torch.Tensor,
    sqrt_w: torch.Tensor,
    disk: torch.Tensor,
    defl: AnnularMicelleDeflator | None,
    *,
    k_modes: int,
    r_cut: int,
    use_deflation: bool,
    seed: int,
    max_iter: int = LBFGS_ITERS,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Strictly blind full-batch L-BFGS optimization of the exact Gaussian Marginal Negative Log-Likelihood.

    Unit-whitened random bandlimited initialization (`E[||s_0||^2] = 1` matching unit latent prior),
    parameter-independent `||r||^2` omitted from line-search closure and added back for reporting,
    Cholesky SPD verification, and exact NLL/posterior recomputation at accepted `U_clean`.
    """
    device = r_tgt.device
    N = int(r_tgt.shape[0])
    eye_k = torch.eye(k_modes, device=device, dtype=torch.float32)

    q_cache = None
    if use_deflation and defl is not None and N <= 4096:
        with torch.no_grad():
            q_cache = build_micelle_basis(defl, C, sqrt_weights=sqrt_w, dtype=torch.float32)[:2]

    # Unit-whitened random bandlimited initialization (strictly blind to ground truth and masks)
    g = torch.Generator().manual_seed(seed)
    u_init = torch.stack([_bandlimit_real_3d(torch.randn((D, D, D), generator=g).to(device), r_cut) for _ in range(k_modes)], dim=0)
    with torch.no_grad():
        s_probe = _project_chunked(_real_to_half(u_init[0]), R[:min(256, N)], C[:min(256, N)], None, r_cut, chunk=256)[:, disk] * sqrt_w[None, :]
        s_rms = float(torch.sqrt(s_probe.abs().square().sum(dim=-1).mean()).item())
        if not (math.isfinite(s_rms) and s_rms > 0.0):
            raise RuntimeError("Degenerate unit-whitened initialization probe")
        u_init = u_init / s_rms
        r_const = 0.5 * float(r_tgt.abs().square().sum(dim=-1).mean().item())
    del s_probe

    chunk_sz = 2048

    def _eval_nll_and_z(U_eval: torch.Tensor) -> tuple[float, torch.Tensor]:
        with torch.no_grad():
            V_m = [_real_to_half(_bandlimit_real_3d(U_eval[mi], r_cut)) for mi in range(k_modes)]
            z_out = torch.empty((N, k_modes), device=device, dtype=torch.float32)
            var_nll = 0.0
            for i0 in range(0, N, chunk_sz):
                i1 = min(N, i0 + chunk_sz)
                Rb, Cb, rb = R[i0:i1], C[i0:i1], r_tgt[i0:i1]
                if use_deflation and defl is not None:
                    qb = (q_cache[0][i0:i1], q_cache[1][i0:i1]) if q_cache is not None else build_micelle_basis(defl, Cb, sqrt_weights=sqrt_w, dtype=torch.float32)[:2]
                else:
                    qb = None
                S_list = []
                for Vm in V_m:
                    sm = project_3d_to_2d(Vm, Rb, ctf_params=Cb, shifts=None, fourier_radius_cutoff=r_cut)[:, disk] * sqrt_w[None, :]
                    if qb is not None:
                        sm = micelle_deflate_residual(sm, defl, Cb, basis=qb, sqrt_weights=sqrt_w)
                    S_list.append(sm)
                S_st = torch.stack(S_list, dim=-1)
                gram = torch.einsum("njk,njl->nkl", S_st.real, S_st.real) + torch.einsum("njk,njl->nkl", S_st.imag, S_st.imag)
                rhs = torch.einsum("njk,nj->nk", S_st.real, rb.real) + torch.einsum("njk,nj->nk", S_st.imag, rb.imag)
                sys_m = gram + eye_k[None]
                zh, logdet = _spd_cholesky_solve_and_logdet(sys_m, rhs)
                var_nll += 0.5 * float((-(rhs * zh).sum(dim=-1) + logdet).sum().item()) / float(N)
                z_out[i0:i1] = zh
            return r_const + var_nll, z_out

    init_nll, _ = _eval_nll_and_z(u_init)
    U = u_init.detach().clone().requires_grad_(True)
    opt = torch.optim.LBFGS([U], lr=1.0, max_iter=max_iter, history_size=LBFGS_HISTORY, line_search_fn="strong_wolfe")
    evals = [0]
    _sync()
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    def closure():
        opt.zero_grad()
        evals[0] += 1
        V_modes = [_real_to_half(_bandlimit_real_3d(U[mi], r_cut)) for mi in range(k_modes)]
        tot_var = 0.0
        for i0 in range(0, N, chunk_sz):
            i1 = min(N, i0 + chunk_sz)
            Rb, Cb, rb = R[i0:i1], C[i0:i1], r_tgt[i0:i1]
            if use_deflation and defl is not None:
                qb = (q_cache[0][i0:i1], q_cache[1][i0:i1]) if q_cache is not None else build_micelle_basis(defl, Cb, sqrt_weights=sqrt_w, dtype=torch.float32)[:2]
            else:
                qb = None
            S_list = []
            for Vm in V_modes:
                sm = project_3d_to_2d(Vm, Rb, ctf_params=Cb, shifts=None, fourier_radius_cutoff=r_cut)[:, disk] * sqrt_w[None, :]
                if qb is not None:
                    sm = micelle_deflate_residual(sm, defl, Cb, basis=qb, sqrt_weights=sqrt_w)
                S_list.append(sm)
            S_st = torch.stack(S_list, dim=-1)
            gram = torch.einsum("njk,njl->nkl", S_st.real, S_st.real) + torch.einsum("njk,njl->nkl", S_st.imag, S_st.imag)
            rhs = torch.einsum("njk,nj->nk", S_st.real, rb.real) + torch.einsum("njk,nj->nk", S_st.imag, rb.imag)
            sys_m = gram + eye_k[None]
            zh, logdet = _spd_cholesky_solve_and_logdet(sys_m, rhs)
            # Parameter-dependent part only inside closure to minimize cancellation during Strong Wolfe line search
            nll_b = 0.5 * (-(rhs * zh).sum(dim=-1) + logdet).sum() / float(N)
            tot_var += float(nll_b.item())
            nll_b.backward(retain_graph=(i1 < N))
        return torch.tensor(tot_var, device=device, dtype=torch.float32)

    opt.step(closure)
    _sync()
    wall_s = round(time.perf_counter() - t0, 3)
    peak_mib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)

    U_clean = torch.stack([_bandlimit_real_3d(U[mi].detach(), r_cut) for mi in range(k_modes)], dim=0)
    final_nll, z_final = _eval_nll_and_z(U_clean)
    return U_clean, z_final, {
        "wall_s": wall_s,
        "peak_alloc_mib": peak_mib,
        "closure_evals": evals[0],
        "init_nll": round(init_nll, 4),
        "final_nll": round(final_nll, 4),
    }
