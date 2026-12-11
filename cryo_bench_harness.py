#!/usr/bin/env python3
"""
cryo_bench_harness.py — Immutable Mathematical Verification & Benchmark Referee
===============================================================================
Follows SPEC.md (Step 2.1) strictly. Once validated in Step 2, this file's
SHA-256 hash is locked and MUST NOT be modified during kernel development.

Responsibilities:
1. Hard Check 1 (Operator Adjointness & Chiral Discrete Geometry Oracle):
   - Verifies <P V, Y>_{R,2} == <V, P* Y>_{R,3} (relative error < 1e-5) on:
     (a) Independent PyTorch FP64 (complex128) reference (target < 1e-12)
     (b) Independent PyTorch GPU FP32 (complex64) reference (< 1e-5)
     (c) Discovered Triton kernels (via triton_project & triton_mstep_backproject)
     (d) Optional warpem/torch-projectors (with SPEC.md §10.2 DC self-conjugate adapter)
   - Verifies 24-pose non-coplanar chiral 4-point signed-permutation SO(3) oracle
     (oriented volume determinant +26, SPEC.md §9.2) against direct spatial projection.
   - Verifies SPEC.md §8.3 cross-platform autotune config rules (ROCm waves_per_eu vs
     CUDA strict absence of waves_per_eu and num_stages containing {1, 2}).
2. Hard Check 2 (Asymmetric Chiral Multi-Gaussian Ellipsoid Closed-Loop at D=128 & D=192):
   - Synthesizes broadband asymmetric right-handed chiral triaxial multi-Gaussian molecule,
     N=1024 noisy astigmatic-CTF particles (SNR=0.2), and M=64 Super-Fibonacci SO(3) poses.
   - Verifies pose recovery accuracy, SO(3) geodesic angular error, chiral handedness
     discrimination (FSC vs GT >> FSC vs Mirror), and non-collapsing high-frequency 3D FSC.
3. Multi-Baseline Performance & Roofline Scorer:
   - Benchmarks PyTorch chunked baseline, optional torch_projectors, Triton V1, and Triton V2
     (plus CUDA/HIP Graph multi-iteration replay when supported).
   - Measures steady-state latency (torch.cuda.Event), compile/autotune overhead,
     Pose-Particles/s, Slices/s, effective bandwidth & % of measured DRAM/Cache peak,
     peak VRAM, SO(3) geodesic error, and 3D FSC (FSC_0.5 / FSC_0.143).
   - Exports benchmark_results_<gpu_tag>.json.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch


# =============================================================================
# 1. Mathematical Primitives & Independent PyTorch Reference (SPEC.md §2–§7)
# =============================================================================

def sha256_of_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def project_hermitian_3d(Z: torch.Tensor) -> torch.Tensor:
    """Orthogonal projection Pi_3 onto H_3 (SPEC.md §3.3)."""
    D = Z.shape[0]
    h = D // 2
    out = Z.clone()
    idx = torch.arange(D, device=Z.device)
    midx = (-idx) % D
    ZZ, YY = torch.meshgrid(midx, midx, indexing="ij")
    for c in (0, h):
        plane = Z[:, :, c]
        partner = plane[ZZ, YY].conj()
        out[:, :, c] = 0.5 * (plane + partner)
    return out.contiguous()


def project_hermitian_2d(Z: torch.Tensor) -> torch.Tensor:
    """Orthogonal projection Pi_2 onto H_2 (SPEC.md §3.3)."""
    D = Z.shape[-2]
    h = D // 2
    out = Z.clone()
    iy = torch.arange(D, device=Z.device)
    miy = (-iy) % D
    for c in (0, h):
        col = Z[..., :, c]
        partner = col[..., miy].conj()
        out[..., :, c] = 0.5 * (col + partner)
    return out.contiguous()


def hermitian_boundary_error_3d(Z: torch.Tensor) -> float:
    proj = project_hermitian_3d(Z)
    denom = float(torch.linalg.norm(proj.reshape(-1)).item())
    diff = float(torch.linalg.norm((Z - proj).reshape(-1)).item())
    return diff / max(denom, 1e-30)


def real_inner_2d(A: torch.Tensor, B: torch.Tensor) -> float:
    """Weighted real inner product <A, B>_{R,2} promoted to FP64 prior to reduction (SPEC.md §3.2, §9.1)."""
    D, H = A.shape[-2], A.shape[-1]
    h = D // 2
    Ar = torch.view_as_real(A.resolve_conj()).to(torch.float64)
    Br = torch.view_as_real(B.resolve_conj()).to(torch.float64)
    dot = Ar[..., 0] * Br[..., 0] + Ar[..., 1] * Br[..., 1]
    m = torch.full((H,), 2.0, dtype=torch.float64, device=A.device)
    m[0] = 1.0
    m[h] = 1.0
    return float((dot * m).sum().item())


def real_inner_3d(V: torch.Tensor, G: torch.Tensor) -> float:
    """Weighted real inner product <V, G>_{R,3} promoted to FP64 prior to reduction (SPEC.md §3.2, §9.1)."""
    D, H = V.shape[-2], V.shape[-1]
    h = D // 2
    Vr = torch.view_as_real(V.resolve_conj()).to(torch.float64)
    Gr = torch.view_as_real(G.resolve_conj()).to(torch.float64)
    dot = Vr[..., 0] * Gr[..., 0] + Vr[..., 1] * Gr[..., 1]
    m = torch.full((H,), 2.0, dtype=torch.float64, device=V.device)
    m[0] = 1.0
    m[h] = 1.0
    return float((dot * m).sum().item())


def rel_l2_error(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    diff = (candidate.to(torch.complex128) - reference.to(torch.complex128)).reshape(-1)
    ref = reference.to(torch.complex128).reshape(-1)
    return float((torch.linalg.norm(diff) / torch.clamp(torch.linalg.norm(ref), min=1e-30)).item())


def rel_l2_error_real(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    diff = (candidate.to(torch.float64) - reference.to(torch.float64)).reshape(-1)
    ref = reference.to(torch.float64).reshape(-1)
    return float((torch.linalg.norm(diff) / torch.clamp(torch.linalg.norm(ref), min=1e-30)).item())


def parse_radius_cutoff(D: int, fourier_radius_cutoff: float | int | None) -> int:
    h = D // 2
    if fourier_radius_cutoff is None:
        return h - 1
    if isinstance(fourier_radius_cutoff, bool) or not isinstance(fourier_radius_cutoff, (int, float)):
        raise TypeError(f"fourier_radius_cutoff must be int/float/None, got {type(fourier_radius_cutoff)}")
    if not math.isfinite(fourier_radius_cutoff) or float(fourier_radius_cutoff) != math.floor(float(fourier_radius_cutoff)):
        raise ValueError(f"fourier_radius_cutoff must be a finite integer value, got {fourier_radius_cutoff}")
    r = int(fourier_radius_cutoff)
    if r < 0 or r > h - 1:
        raise ValueError(f"fourier_radius_cutoff={r} out of valid range [0, {h - 1}]")
    return r


def build_omega_coords(D: int, r: int, device: torch.device | str):
    """Builds circular support Omega = {(iy, ix): ix^2 + s(iy)^2 <= r^2} (SPEC.md §2.1)."""
    h = D // 2
    H = h + 1
    iy = torch.arange(D, device=device, dtype=torch.int64)
    ix = torch.arange(H, device=device, dtype=torch.int64)
    ky_1d = torch.where(iy < h, iy, iy - D)
    KY, KX = torch.meshgrid(ky_1d, ix, indexing="ij")
    mask = (KX * KX + KY * KY) <= (r * r)
    flat_idx = torch.nonzero(mask.reshape(-1), as_tuple=False).squeeze(-1)
    kx = KX.reshape(-1)[flat_idx]
    ky = KY.reshape(-1)[flat_idx]
    m2 = torch.where((kx == 0) | (kx == h), 1.0, 2.0)
    # Independent source count |C|: kx > 0 or (kx == 0 and ky >= 0)
    c_mask = mask & ((KX > 0) | ((KX == 0) & (KY >= 0)))
    num_c = int(c_mask.sum().item())
    return mask, flat_idx, kx, ky, m2, num_c


def make_random_so3(num_poses: int, seed: int = 42, device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    A = torch.randn((num_poses, 3, 3), generator=g, dtype=torch.float64)
    Q, R = torch.linalg.qr(A)
    diag = torch.diagonal(R, dim1=-2, dim2=-1)
    signs = torch.where(diag >= 0, torch.ones_like(diag), -torch.ones_like(diag))
    Q = Q * signs.unsqueeze(-2)
    neg = torch.linalg.det(Q) < 0
    Q[neg, :, 0] *= -1.0
    return Q.to(device=device, dtype=dtype).contiguous()


def make_super_fibonacci_so3(
    num_poses: int,
    seed: int = 42,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Quasi-uniform Super-Fibonacci SO(3) sampling (Alexa, CVPR 2022) rotated by a
    deterministic random SO(3) basis. Returns (R_dtype, R_fp64).
    """
    Q0 = make_random_so3(1, seed=seed, device="cpu", dtype=torch.float64)[0]
    phi = math.sqrt(2.0)
    psi = 1.533751168755204288118041
    idx = torch.arange(num_poses, dtype=torch.float64) + 0.5
    s = idx / num_poses
    r1 = torch.sqrt(s)
    r2 = torch.sqrt(1.0 - s)
    alpha = 2.0 * math.pi * idx / phi
    beta = 2.0 * math.pi * idx / psi
    qx = r1 * torch.sin(alpha)
    qy = r1 * torch.cos(alpha)
    qz = r2 * torch.sin(beta)
    qw = r2 * torch.cos(beta)

    mats = torch.empty((num_poses, 3, 3), dtype=torch.float64)
    mats[:, 0, 0] = 1.0 - 2.0 * (qy * qy + qz * qz)
    mats[:, 0, 1] = 2.0 * (qx * qy - qz * qw)
    mats[:, 0, 2] = 2.0 * (qx * qz + qy * qw)
    mats[:, 1, 0] = 2.0 * (qx * qy + qz * qw)
    mats[:, 1, 1] = 1.0 - 2.0 * (qx * qx + qz * qz)
    mats[:, 1, 2] = 2.0 * (qy * qz - qx * qw)
    mats[:, 2, 0] = 2.0 * (qx * qz - qy * qw)
    mats[:, 2, 1] = 2.0 * (qy * qz + qx * qw)
    mats[:, 2, 2] = 1.0 - 2.0 * (qx * qx + qy * qy)
    mats_f64 = torch.matmul(Q0.unsqueeze(0), mats).contiguous()
    return mats_f64.to(device=device, dtype=dtype).contiguous(), mats_f64.to(device=device)


def make_24_signed_permutation_so3(device: str | torch.device = "cpu", dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Generates all 24 exact integer signed-permutation matrices in SO(3) (including I and Ry(+pi/2))."""
    perms = [
        (0, 1, 2), (0, 2, 1), (1, 0, 2),
        (1, 2, 0), (2, 0, 1), (2, 1, 0),
    ]
    mats = []
    for p in perms:
        for s0 in (-1.0, 1.0):
            for s1 in (-1.0, 1.0):
                for s2 in (-1.0, 1.0):
                    M = torch.zeros((3, 3), dtype=torch.float64)
                    M[0, p[0]] = s0
                    M[1, p[1]] = s1
                    M[2, p[2]] = s2
                    if round(float(torch.linalg.det(M).item())) == 1:
                        mats.append(M)
    assert len(mats) == 24
    return torch.stack(mats, dim=0).to(device=device, dtype=dtype).contiguous()


def compute_ctf_polar_oracle_omega(
    ctf_params: torch.Tensor,
    D: int,
    kx_i: torch.Tensor,
    ky_i: torch.Tensor,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """
    Direct physical polar-coordinate CTF oracle in FP64 (SPEC.md §5.2),
    used to cross-check the algebraic quadratic form.
    """
    p = ctf_params.to(dtype)
    df_u, df_v, alpha = p[:, 0:1], p[:, 1:2], p[:, 2:3]
    lam, cs, wa = p[:, 3:4], p[:, 4:5], p[:, 5:6]
    px, bfac, phi = p[:, 6:7], p[:, 7:8], p[:, 8:9]

    kx = kx_i.to(dtype).unsqueeze(0)
    ky = ky_i.to(dtype).unsqueeze(0)
    fx = kx / (D * px)
    fy = ky / (D * px)
    s2 = fx * fx + fy * fy
    is_dc = (kx_i == 0) & (ky_i == 0)
    theta = torch.atan2(
        torch.where(is_dc.unsqueeze(0), torch.zeros_like(ky), ky),
        torch.where(is_dc.unsqueeze(0), torch.ones_like(kx), kx),
    )
    df = 0.5 * (df_u + df_v) + 0.5 * (df_u - df_v) * torch.cos(2.0 * (theta - alpha))
    df = torch.where(is_dc.unsqueeze(0), torch.zeros_like(df), df)
    chi = math.pi * lam * df * s2 - 0.5 * math.pi * cs * (lam ** 3) * (s2 * s2) + phi
    amp = torch.sqrt(torch.clamp(1.0 - wa * wa, min=0.0))
    env = torch.exp(-0.25 * bfac * s2)
    return -env * (amp * torch.sin(chi) + wa * torch.cos(chi))


def compute_ctf_quadratic_omega(
    ctf_params: torch.Tensor,
    D: int,
    kx: torch.Tensor,
    ky: torch.Tensor,
) -> torch.Tensor:
    """Register-friendly algebraic quadratic-form CTF over active Omega frequencies (SPEC.md §7.1)."""
    df_u = ctf_params[:, 0:1]
    df_v = ctf_params[:, 1:2]
    alpha = ctf_params[:, 2:3]
    lam = ctf_params[:, 3:4]
    cs = ctf_params[:, 4:5]
    wa = ctf_params[:, 5:6]
    px = ctf_params[:, 6:7]
    bfac = ctf_params[:, 7:8]
    phi = ctf_params[:, 8:9]

    d0 = 0.5 * (df_u + df_v)
    da = 0.5 * (df_u - df_v)
    ca = torch.cos(2.0 * alpha)
    sa = torch.sin(2.0 * alpha)
    L = 1.0 / (D * px)
    L2 = L * L

    Axx = math.pi * lam * L2 * (d0 + da * ca)
    Axy = 2.0 * math.pi * lam * L2 * da * sa
    Ayy = math.pi * lam * L2 * (d0 - da * ca)
    A4 = 0.5 * math.pi * cs * (lam * lam * lam) * (L2 * L2)
    B2 = 0.25 * bfac * L2

    kxf = kx.unsqueeze(0)
    kyf = ky.unsqueeze(0)
    kx2 = kxf * kxf
    ky2 = kyf * kyf
    u = kx2 + ky2
    chi = Axx * kx2 + Axy * (kxf * kyf) + Ayy * ky2 - A4 * (u * u) + phi
    amp = torch.sqrt(torch.clamp(1.0 - wa * wa, min=0.0))
    env = torch.exp(-B2 * u)
    return -env * (amp * torch.sin(chi) + wa * torch.cos(chi))


def pytorch_ref_project(
    volume: torch.Tensor,
    rotations: torch.Tensor,
    *,
    fourier_radius_cutoff: float | None = None,
    pose_chunk: int = 16,
) -> torch.Tensor:
    """
    Independent PyTorch chunked forward central-slice projector (SPEC.md §4.1–§4.3).
    Evaluates per-corner Friedel extension E(V)(c, r, d) across Omega.
    """
    D, _, H = volume.shape
    r = parse_radius_cutoff(D, fourier_radius_cutoff)
    M = rotations.shape[0]
    real_dtype = rotations.dtype

    _, flat_idx, kx_i, ky_i, _, _ = build_omega_coords(D, r, volume.device)
    kx = kx_i.to(real_dtype)
    ky = ky_i.to(real_dtype)
    K = kx.numel()
    V_flat = volume.reshape(-1)
    out = torch.zeros((M, D * H), dtype=volume.dtype, device=volume.device)

    for m0 in range(0, M, pose_chunk):
        Rc = rotations[m0 : m0 + pose_chunk]
        mc = Rc.shape[0]
        qx = Rc[:, 0, 0:1] * kx.unsqueeze(0) + Rc[:, 0, 1:2] * ky.unsqueeze(0)
        qy = Rc[:, 1, 0:1] * kx.unsqueeze(0) + Rc[:, 1, 1:2] * ky.unsqueeze(0)
        qz = Rc[:, 2, 0:1] * kx.unsqueeze(0) + Rc[:, 2, 1:2] * ky.unsqueeze(0)

        bx = torch.floor(qx)
        by = torch.floor(qy)
        bz = torch.floor(qz)
        tx = qx - bx
        ty = qy - by
        tz = qz - bz
        bxi = bx.to(torch.int64)
        byi = by.to(torch.int64)
        bzi = bz.to(torch.int64)

        acc = torch.zeros((mc, K), dtype=volume.dtype, device=volume.device)
        for ez in (0, 1):
            wz = tz if ez else (1.0 - tz)
            dz = bzi + ez
            for ey in (0, 1):
                wzy = wz * (ty if ey else (1.0 - ty))
                ry = byi + ey
                for ex in (0, 1):
                    w = wzy * (tx if ex else (1.0 - tx))
                    active = w > 0.0
                    cx = bxi + ex
                    neg = cx < 0
                    cx_e = torch.where(neg, -cx, cx).clamp(0, H - 1)
                    ry_e = torch.where(neg, -ry, ry) % D
                    dz_e = torch.where(neg, -dz, dz) % D
                    lin = (dz_e * D + ry_e) * H + cx_e
                    val = V_flat[lin]
                    val = torch.where(neg, val.conj(), val)
                    acc = acc + torch.where(active, val * w, torch.zeros_like(val))
        out[m0 : m0 + mc, flat_idx] = acc

    out_3d = out.reshape(M, D, H)
    # Pair-fill x=0 negative y from positive y to suppress tiny FP32 asymmetry (SPEC.md §4.3)
    out_3d = project_hermitian_2d(out_3d)
    return out_3d


def pytorch_ref_estep_pose_search(
    volume: torch.Tensor,
    particles: torch.Tensor,
    rotations: torch.Tensor,
    ctf_params: torch.Tensor | None = None,
    *,
    fourier_radius_cutoff: float | None = None,
    n_chunk: int = 64,
    m_chunk: int = 16,
) -> torch.Tensor:
    """
    Independent PyTorch chunked E-step pose search baseline (SPEC.md §6.1, §7.3).
    Computes full frequency-domain weighted squared distance without materializing [N, M, D, H].
    """
    D, _, H = volume.shape
    N = particles.shape[0]
    M = rotations.shape[0]
    r = parse_radius_cutoff(D, fourier_radius_cutoff)
    real_dtype = rotations.dtype

    _, flat_idx, kx_i, ky_i, m2_f64, _ = build_omega_coords(D, r, volume.device)
    kx = kx_i.to(real_dtype)
    ky = ky_i.to(real_dtype)
    m2 = m2_f64.to(real_dtype)

    S_all = pytorch_ref_project(volume, rotations, fourier_radius_cutoff=float(r), pose_chunk=m_chunk)
    S_omega = S_all.reshape(M, D * H)[:, flat_idx]  # [M, K]
    P_omega = particles.reshape(N, D * H)[:, flat_idx]  # [N, K]

    scores = torch.empty((N, M), dtype=real_dtype, device=volume.device)
    for n0 in range(0, N, n_chunk):
        n1 = min(N, n0 + n_chunk)
        Pc = P_omega[n0:n1]
        if ctf_params is not None:
            Cc = compute_ctf_quadratic_omega(ctf_params[n0:n1], D, kx, ky)
        else:
            Cc = None
        for m0 in range(0, M, m_chunk):
            m1 = min(M, m0 + m_chunk)
            Sm = S_omega[m0:m1]
            if Cc is not None:
                diff_re = Cc.unsqueeze(1) * Sm.real.unsqueeze(0) - Pc.real.unsqueeze(1)
                diff_im = Cc.unsqueeze(1) * Sm.imag.unsqueeze(0) - Pc.imag.unsqueeze(1)
            else:
                diff_re = Sm.real.unsqueeze(0) - Pc.real.unsqueeze(1)
                diff_im = Sm.imag.unsqueeze(0) - Pc.imag.unsqueeze(1)
            scores[n0:n1, m0:m1] = ((diff_re * diff_re + diff_im * diff_im) * m2.view(1, 1, -1)).sum(dim=-1)
    return scores.contiguous()


def pytorch_ref_mstep_backproject(
    particles: torch.Tensor,
    rotations: torch.Tensor,
    ctf_params: torch.Tensor | None = None,
    *,
    particle_weights: torch.Tensor | None = None,
    fourier_radius_cutoff: float | None = None,
    n_chunk: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Independent PyTorch chunked M-step backprojection using the Euclidean-transpose
    operator identity P* = Pi_3 M_3^{-1} T_R^T M_2 (SPEC.md §4.6, §6.2).
    """
    N, D, H = particles.shape
    h = D // 2
    r = parse_radius_cutoff(D, fourier_radius_cutoff)
    real_dtype = rotations.dtype

    _, flat_idx, kx_i, ky_i, m2_f64, _ = build_omega_coords(D, r, particles.device)
    kx = kx_i.to(real_dtype)
    ky = ky_i.to(real_dtype)
    m2 = m2_f64.to(real_dtype)
    P_omega = particles.reshape(N, D * H)[:, flat_idx]

    G_num_re = torch.zeros(D * D * H, dtype=real_dtype, device=particles.device)
    G_num_im = torch.zeros(D * D * H, dtype=real_dtype, device=particles.device)
    G_den_flat = torch.zeros(D * D * H, dtype=real_dtype, device=particles.device)

    for n0 in range(0, N, n_chunk):
        n1 = min(N, n0 + n_chunk)
        Rc = rotations[n0:n1]
        Pc = P_omega[n0:n1]
        if ctf_params is not None:
            Cc = compute_ctf_quadratic_omega(ctf_params[n0:n1], D, kx, ky)
            Xc = Pc * Cc
            Wc = Cc * Cc
        else:
            Xc = Pc
            Wc = torch.ones((n1 - n0, kx.numel()), dtype=real_dtype, device=particles.device)

        if particle_weights is not None:
            eta = particle_weights[n0:n1].unsqueeze(-1)
            Xc = Xc * eta
            Wc = Wc * eta

        # Multiply by M_2
        Xc_m2 = Xc * m2.unsqueeze(0)
        Wc_m2 = Wc * m2.unsqueeze(0)

        qx = Rc[:, 0, 0:1] * kx.unsqueeze(0) + Rc[:, 0, 1:2] * ky.unsqueeze(0)
        qy = Rc[:, 1, 0:1] * kx.unsqueeze(0) + Rc[:, 1, 1:2] * ky.unsqueeze(0)
        qz = Rc[:, 2, 0:1] * kx.unsqueeze(0) + Rc[:, 2, 1:2] * ky.unsqueeze(0)

        bx = torch.floor(qx)
        by = torch.floor(qy)
        bz = torch.floor(qz)
        tx = qx - bx
        ty = qy - by
        tz = qz - bz
        bxi = bx.to(torch.int64)
        byi = by.to(torch.int64)
        bzi = bz.to(torch.int64)

        X_re = Xc_m2.real
        X_im = Xc_m2.imag

        for ez in (0, 1):
            wz = tz if ez else (1.0 - tz)
            dz = bzi + ez
            for ey in (0, 1):
                wzy = wz * (ty if ey else (1.0 - ty))
                ry = byi + ey
                for ex in (0, 1):
                    w = wzy * (tx if ex else (1.0 - tx))
                    cx = bxi + ex
                    neg = cx < 0
                    cx_e = torch.where(neg, -cx, cx).clamp(0, H - 1)
                    ry_e = torch.where(neg, -ry, ry) % D
                    dz_e = torch.where(neg, -dz, dz) % D
                    lin = ((dz_e * D + ry_e) * H + cx_e).reshape(-1)
                    # Note: zero-weight corners contribute 0.0 cleanly
                    G_num_re.index_add_(0, lin, (w * X_re).reshape(-1))
                    G_num_im.index_add_(0, lin, (w * torch.where(neg, -X_im, X_im)).reshape(-1))
                    G_den_flat.index_add_(0, lin, (w * Wc_m2).reshape(-1))

    G_num = torch.complex(G_num_re, G_num_im).reshape(D, D, H)
    G_den = G_den_flat.reshape(D, D, H)

    # Apply M_3^{-1} on 0 < c < h
    G_num[:, :, 1:h] *= 0.5
    G_den[:, :, 1:h] *= 0.5

    # Apply Pi_3 on c in {0, h}
    G_num = project_hermitian_3d(G_num)
    idx = torch.arange(D, device=particles.device)
    midx = (-idx) % D
    ZZ, YY = torch.meshgrid(midx, midx, indexing="ij")
    for c in (0, h):
        plane = G_den[:, :, c]
        G_den[:, :, c] = 0.5 * (plane + plane[ZZ, YY])

    return G_num.contiguous(), G_den.contiguous()


# =============================================================================
# 2. Optional warpem/torch-projectors Baseline Adapter (SPEC.md §10)
# =============================================================================

def try_load_torch_projectors():
    try:
        tp = importlib.import_module("torch_projectors")
        return tp
    except Exception:
        return None


def make_torch_projectors_impl(tp_mod):
    def tp_project(volume: torch.Tensor, rotations: torch.Tensor, *, fourier_radius_cutoff: float | None = None) -> torch.Tensor:
        D = volume.shape[0]
        r = parse_radius_cutoff(D, fourier_radius_cutoff)
        S = tp_mod.project_3d_to_2d_forw(
            volume.unsqueeze(0),
            rotations.unsqueeze(0),
            shifts=None,
            output_shape=(D, D),
            interpolation="linear",
            oversampling=1.0,
            fourier_radius_cutoff=float(r),
        )[0]
        return S.contiguous()

    def tp_estep(
        volume: torch.Tensor,
        particles: torch.Tensor,
        rotations: torch.Tensor,
        ctf_params: torch.Tensor | None = None,
        *,
        fourier_radius_cutoff: float | None = None,
    ) -> torch.Tensor:
        D, _, H = volume.shape
        N = particles.shape[0]
        M = rotations.shape[0]
        r = parse_radius_cutoff(D, fourier_radius_cutoff)
        S_all = tp_project(volume, rotations, fourier_radius_cutoff=float(r))
        _, flat_idx, kx_i, ky_i, m2_f64, _ = build_omega_coords(D, r, volume.device)
        kx = kx_i.to(rotations.dtype)
        ky = ky_i.to(rotations.dtype)
        m2 = m2_f64.to(rotations.dtype)
        S_omega = S_all.reshape(M, D * H)[:, flat_idx]
        P_omega = particles.reshape(N, D * H)[:, flat_idx]
        scores = torch.empty((N, M), dtype=rotations.dtype, device=volume.device)
        n_chunk = 64
        m_chunk = 16
        for n0 in range(0, N, n_chunk):
            n1 = min(N, n0 + n_chunk)
            Pc = P_omega[n0:n1]
            Cc = compute_ctf_quadratic_omega(ctf_params[n0:n1], D, kx, ky) if ctf_params is not None else None
            for m0 in range(0, M, m_chunk):
                m1 = min(M, m0 + m_chunk)
                Sm = S_omega[m0:m1]
                if Cc is not None:
                    diff_re = Cc.unsqueeze(1) * Sm.real.unsqueeze(0) - Pc.real.unsqueeze(1)
                    diff_im = Cc.unsqueeze(1) * Sm.imag.unsqueeze(0) - Pc.imag.unsqueeze(1)
                else:
                    diff_re = Sm.real.unsqueeze(0) - Pc.real.unsqueeze(1)
                    diff_im = Sm.imag.unsqueeze(0) - Pc.imag.unsqueeze(1)
                scores[n0:n1, m0:m1] = ((diff_re * diff_re + diff_im * diff_im) * m2.view(1, 1, -1)).sum(dim=-1)
        return scores.contiguous()

    def tp_mstep(
        particles: torch.Tensor,
        rotations: torch.Tensor,
        ctf_params: torch.Tensor | None = None,
        *,
        particle_weights: torch.Tensor | None = None,
        fourier_radius_cutoff: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N, D, H = particles.shape
        h = D // 2
        r = parse_radius_cutoff(D, fourier_radius_cutoff)
        mask, flat_idx, kx_i, ky_i, _, _ = build_omega_coords(D, r, particles.device)
        kx = kx_i.to(rotations.dtype)
        ky = ky_i.to(rotations.dtype)

        X = torch.zeros((N, D * H), dtype=particles.dtype, device=particles.device)
        W = torch.zeros((N, D * H), dtype=rotations.dtype, device=particles.device)
        P_omega = particles.reshape(N, D * H)[:, flat_idx]

        if ctf_params is not None:
            C_omega = compute_ctf_quadratic_omega(ctf_params, D, kx, ky)
            X_omega = P_omega * C_omega
            W_omega = C_omega * C_omega
        else:
            X_omega = P_omega
            W_omega = torch.ones((N, kx.numel()), dtype=rotations.dtype, device=particles.device)

        if particle_weights is not None:
            eta = particle_weights.unsqueeze(-1)
            X_omega = X_omega * eta
            W_omega = W_omega * eta

        X[:, flat_idx] = X_omega
        W[:, flat_idx] = W_omega
        X_3d = X.reshape(N, D, H)
        W_3d = W.reshape(N, D, H)

        U, Dw = tp_mod.backproject_2d_to_3d_forw(
            X_3d.unsqueeze(0),
            rotations.unsqueeze(0),
            weights=W_3d.unsqueeze(0),
            shifts=None,
            interpolation="linear",
            oversampling=1.0,
            fourier_radius_cutoff=float(r),
        )
        G_num = U[0].clone()
        G_den = Dw[0].clone()

        # SPEC.md §10.2 exact self-conjugate adaptation on c = 0 plane
        dc_x_sum = X_3d[:, 0, 0].real.sum()
        dc_w_sum = W_3d[:, 0, 0].sum()
        for iz in (0, h):
            for iy in (0, h):
                if iz == 0 and iy == 0:
                    G_num[0, 0, 0] = torch.complex(2.0 * G_num[0, 0, 0].real - dc_x_sum, torch.zeros_like(dc_x_sum))
                    G_den[0, 0, 0] = 2.0 * G_den[0, 0, 0] - dc_w_sum
                else:
                    z_zero = torch.zeros((), dtype=rotations.dtype, device=particles.device)
                    G_num[iz, iy, 0] = torch.complex(2.0 * G_num[iz, iy, 0].real, z_zero)
                    G_den[iz, iy, 0] = 2.0 * G_den[iz, iy, 0]

        return G_num.contiguous(), G_den.contiguous()

    return OperatorSuite(
        name="torch_projectors",
        project=tp_project,
        estep=tp_estep,
        mstep=tp_mstep,
        pure_backproject=lambda X, W, R, r: tp_mod.backproject_2d_to_3d_forw(
            X.unsqueeze(0), R.unsqueeze(0), weights=W.unsqueeze(0),
            shifts=None, interpolation="linear", oversampling=1.0,
            fourier_radius_cutoff=float(r),
        ),
    )


@dataclass
class OperatorSuite:
    name: str
    project: Callable[..., torch.Tensor]
    estep: Callable[..., torch.Tensor]
    mstep: Callable[..., tuple[torch.Tensor, torch.Tensor]]
    pure_backproject: Callable[..., Any] | None = None


# =============================================================================
# 3. Synthetic Chiral Phantom, Dataset & 3D FSC Metrics (SPEC.md §6.3, §9.2)
# =============================================================================

def make_broadband_chiral_molecule(D: int, device: str | torch.device = "cuda") -> torch.Tensor:
    """
    Synthesizes an asymmetric, right-handed chiral multi-Gaussian ellipsoid macromolecule
    with broadband structural detail spanning low, medium, and near-Nyquist spatial frequencies.
    """
    coords = torch.arange(D, device=device, dtype=torch.float32) - (D / 2.0)
    Z, Y, X = torch.meshgrid(coords, coords, coords, indexing="ij")
    pts = torch.stack([X, Y, Z], dim=-1)
    rad_max = 0.36 * D

    g = torch.Generator(device="cpu").manual_seed(20261211)
    vol = torch.zeros((D, D, D), dtype=torch.float32, device=device)

    # 12 non-coplanar right-handed helical/kinked medium triaxial ellipsoidal domains
    for k in range(12):
        t = k / 11.0
        ang = 2.35 * math.pi * t + 0.4 * math.sin(3.1 * t)
        rr = rad_max * (0.28 + 0.58 * t)
        cx = rr * math.cos(ang) + 0.08 * rad_max * ((t - 0.3) ** 2)
        cy = rr * math.sin(ang) - 0.11 * rad_max * math.cos(1.7 * t)
        cz = rad_max * (-0.65 + 1.30 * (t ** 1.15))
        sx, sy, sz = 2.4, 1.5, 1.9
        rx, ry, rz = 0.7 * k + 0.2, -0.5 * k + 0.4, 0.9 * k - 0.3
        amp = 0.42 * (0.8 + 0.4 * ((k * 7) % 5) / 4.0)

        c = torch.tensor([cx, cy, cz], dtype=torch.float32, device=device)
        cx1, sx1 = math.cos(rx), math.sin(rx)
        cy1, sy1 = math.cos(ry), math.sin(ry)
        cz1, sz1 = math.cos(rz), math.sin(rz)
        Rx = torch.tensor([[1, 0, 0], [0, cx1, -sx1], [0, sx1, cx1]], dtype=torch.float32, device=device)
        Ry = torch.tensor([[cy1, 0, sy1], [0, 1, 0], [-sy1, 0, cy1]], dtype=torch.float32, device=device)
        Rz = torch.tensor([[cz1, -sz1, 0], [sz1, cz1, 0], [0, 0, 1]], dtype=torch.float32, device=device)
        dl = torch.matmul(pts - c, Rz @ Ry @ Rx)
        q = (dl[..., 0] / sx) ** 2 + (dl[..., 1] / sy) ** 2 + (dl[..., 2] / sz) ** 2
        vol = vol + amp * torch.exp(-0.5 * q)

    # 52 sharp triaxial high-resolution Gaussian ellipsoids (sigma ~ 0.55 - 1.05 voxels)
    centers_hi = torch.rand((52, 3), generator=g) * 2.0 - 1.0
    norms = torch.linalg.norm(centers_hi, dim=-1, keepdim=True).clamp(min=1e-3)
    radii = (0.14 + 0.72 * torch.rand((52, 1), generator=g)) * rad_max
    centers_hi = centers_hi / norms * radii
    centers_hi[:, 0] += 0.14 * rad_max
    centers_hi[:, 1] -= 0.09 * rad_max * torch.sin(centers_hi[:, 2] / (0.2 * rad_max))
    tilts = torch.rand((52, 3), generator=g) * math.pi
    stds = 0.55 + 0.50 * torch.rand((52, 3), generator=g)
    amps = 1.15 + 0.95 * torch.rand((52,), generator=g)
    signs = torch.where(torch.arange(52) % 3 == 0, -0.55, 1.0)

    for k in range(52):
        cx, cy, cz = centers_hi[k].tolist()
        sx, sy, sz = stds[k].tolist()
        rx, ry, rz = tilts[k].tolist()
        amp = float((amps[k] * signs[k]).item())
        c = torch.tensor([cx, cy, cz], dtype=torch.float32, device=device)
        b_rad = 5.5 * max(sx, sy, sz)
        ix0 = max(0, int(math.floor(cx + D / 2.0 - b_rad)))
        ix1 = min(D, int(math.ceil(cx + D / 2.0 + b_rad)) + 1)
        iy0 = max(0, int(math.floor(cy + D / 2.0 - b_rad)))
        iy1 = min(D, int(math.ceil(cy + D / 2.0 + b_rad)) + 1)
        iz0 = max(0, int(math.floor(cz + D / 2.0 - b_rad)))
        iz1 = min(D, int(math.ceil(cz + D / 2.0 + b_rad)) + 1)
        sub_d = pts[iz0:iz1, iy0:iy1, ix0:ix1] - c
        cx1, sx1 = math.cos(rx), math.sin(rx)
        cy1, sy1 = math.cos(ry), math.sin(ry)
        cz1, sz1 = math.cos(rz), math.sin(rz)
        Rx = torch.tensor([[1, 0, 0], [0, cx1, -sx1], [0, sx1, cx1]], dtype=torch.float32, device=device)
        Ry = torch.tensor([[cy1, 0, sy1], [0, 1, 0], [-sy1, 0, cy1]], dtype=torch.float32, device=device)
        Rz = torch.tensor([[cz1, -sz1, 0], [sz1, cz1, 0], [0, 0, 1]], dtype=torch.float32, device=device)
        dl = torch.matmul(sub_d, Rz @ Ry @ Rx)
        q = (dl[..., 0] / sx) ** 2 + (dl[..., 1] / sy) ** 2 + (dl[..., 2] / sz) ** 2
        vol[iz0:iz1, iy0:iy1, ix0:ix1] += amp * torch.exp(-0.5 * q)

    rad = torch.sqrt(X * X + Y * Y + Z * Z) / (D / 2.0)
    win = torch.clamp((0.92 - rad) / 0.12, 0.0, 1.0)
    win = win * win * (3.0 - 2.0 * win)
    return (vol * win).contiguous()


def build_closed_loop_dataset(
    D: int,
    N: int = 1024,
    M: int = 64,
    snr: float = 0.2,
    device: str | torch.device = "cuda",
) -> dict[str, Any]:
    h = D // 2
    H = h + 1
    r = h - 1
    v_gt = make_broadband_chiral_molecule(D, device=device)
    v_mirror = torch.flip(v_gt, dims=[2]).contiguous()
    chiral_asym = float((torch.linalg.norm(v_gt - v_mirror) / torch.linalg.norm(v_gt)).item())

    V_gt = project_hermitian_3d(
        torch.fft.rfftn(torch.fft.fftshift(v_gt, dim=(-3, -2, -1)), dim=(-3, -2, -1), norm="backward")
    ).to(torch.complex64).contiguous()
    V_mirror = project_hermitian_3d(
        torch.fft.rfftn(torch.fft.fftshift(v_mirror, dim=(-3, -2, -1)), dim=(-3, -2, -1), norm="backward")
    ).to(torch.complex64).contiguous()

    R_cand_f32, R_cand_f64 = make_super_fibonacci_so3(M, seed=100 + D, device=device, dtype=torch.float32)

    g = torch.Generator(device="cpu").manual_seed(200 + D)
    gt_idx = (torch.arange(N) % M)[torch.randperm(N, generator=g)].to(device=device, dtype=torch.int64)
    R_gt_f32 = R_cand_f32[gt_idx].contiguous()
    R_gt_f64 = R_cand_f64[gt_idx].contiguous()

    u1 = torch.rand(N, generator=g)
    u2 = torch.rand(N, generator=g)
    u3 = torch.rand(N, generator=g)
    df_mean = 7000.0 + 13000.0 * u1
    df_ast = 450.0 + 1250.0 * u2
    ctf_params = torch.stack(
        [
            df_mean + 0.5 * df_ast,               # defocus_u (A)
            df_mean - 0.5 * df_ast,               # defocus_v (A)
            math.pi * u3,                         # astigmatism_angle (rad)
            torch.full((N,), 0.019687),           # wavelength (A, 300 kV)
            torch.full((N,), 2.7e7),              # Cs = 2.7 mm in A
            torch.full((N,), 0.07),               # amplitude_contrast wa
            torch.full((N,), 1.0),                # pixel_size = 1.0 A/px
            torch.full((N,), 2.0),                # B-factor = 2.0 A^2 (>0 exercised)
            torch.full((N,), 0.12),               # phase_shift = 0.12 rad (!=0 exercised)
        ],
        dim=1,
    ).to(dtype=torch.float32, device=device).contiguous()

    S_cand = pytorch_ref_project(V_gt, R_cand_f32, fourier_radius_cutoff=float(r))
    mask, flat_idx, kx_i, ky_i, _, num_c = build_omega_coords(D, r, device)
    kx = kx_i.to(torch.float32)
    ky = ky_i.to(torch.float32)

    C_omega = compute_ctf_quadratic_omega(ctf_params, D, kx, ky)
    S_cand_omega = S_cand.reshape(M, D * H)[:, flat_idx]
    P_clean = torch.zeros((N, D * H), dtype=torch.complex64, device=device)
    P_clean[:, flat_idx] = S_cand_omega[gt_idx] * C_omega
    p_clean_real = torch.fft.ifftshift(
        torch.fft.irfft2(P_clean.reshape(N, D, H), s=(D, D), dim=(-2, -1), norm="backward"),
        dim=(-2, -1),
    )

    sig_var = float((p_clean_real ** 2).mean().item())
    noise_std = math.sqrt(sig_var / snr)
    noise_gen = torch.Generator(device="cpu").manual_seed(300 + D)
    noise_real = torch.randn((N, D, D), generator=noise_gen, dtype=torch.float32).to(device) * noise_std
    p_noisy = p_clean_real + noise_real

    P_obs = project_hermitian_2d(
        torch.fft.rfft2(torch.fft.fftshift(p_noisy, dim=(-2, -1)), dim=(-2, -1), norm="backward")
    )
    P_obs = (P_obs * mask.unsqueeze(0)).to(torch.complex64).contiguous()

    return {
        "D": D,
        "H": H,
        "N": N,
        "M": M,
        "r": r,
        "snr": snr,
        "tau": float(1.0 / snr),
        "num_omega": int(flat_idx.numel()),
        "num_c": num_c,
        "chiral_asymmetry_l2": round(chiral_asym, 4),
        "V_gt": V_gt,
        "V_mirror": V_mirror,
        "R_cand_f32": R_cand_f32,
        "R_cand_f64": R_cand_f64,
        "gt_idx": gt_idx,
        "R_gt_f32": R_gt_f32,
        "R_gt_f64": R_gt_f64,
        "ctf_params": ctf_params,
        "particles": P_obs,
    }


def compute_3d_fsc_metrics(V_rec: torch.Tensor, V_gt: torch.Tensor, r_max: int, pixel_size: float = 1.0) -> dict[str, Any]:
    """Computes 3D Fourier Shell Correlation across shells k = 1..r_max with Hermitian multiplicity m_3."""
    D, _, H = V_gt.shape
    h = D // 2
    iz = torch.arange(D, device=V_gt.device)
    iy = torch.arange(D, device=V_gt.device)
    ix = torch.arange(H, device=V_gt.device)
    kz = torch.where(iz < h, iz, iz - D).to(torch.float32)
    ky = torch.where(iy < h, iy, iy - D).to(torch.float32)
    kx = ix.to(torch.float32)
    KZ, KY, KX = torch.meshgrid(kz, ky, kx, indexing="ij")
    shell = torch.round(torch.sqrt(KX * KX + KY * KY + KZ * KZ)).to(torch.int64)

    m3 = torch.full((H,), 2.0, dtype=torch.float64, device=V_gt.device)
    m3[0] = 1.0
    m3[h] = 1.0
    W = m3.view(1, 1, H).expand(D, D, H).reshape(-1)

    A = V_rec.to(torch.complex128).reshape(-1)
    B = V_gt.to(torch.complex128).reshape(-1)
    num_v = (A.real * B.real + A.imag * B.imag) * W
    da_v = (A.real * A.real + A.imag * A.imag) * W
    db_v = (B.real * B.real + B.imag * B.imag) * W

    sh_f = shell.reshape(-1)
    valid = (sh_f >= 1) & (sh_f <= r_max)
    sh_v = sh_f[valid]
    nbins = r_max + 1

    num = torch.zeros(nbins, dtype=torch.float64, device=V_gt.device).index_add_(0, sh_v, num_v[valid])
    da = torch.zeros(nbins, dtype=torch.float64, device=V_gt.device).index_add_(0, sh_v, da_v[valid])
    db = torch.zeros(nbins, dtype=torch.float64, device=V_gt.device).index_add_(0, sh_v, db_v[valid])
    fsc_curve = (num / torch.sqrt(torch.clamp(da * db, min=1e-30)))[1:].cpu().tolist()

    def crossing_shell(thresh: float) -> float:
        for idx_s, val in enumerate(fsc_curve):
            k_shell = idx_s + 1
            if val < thresh:
                if idx_s == 0:
                    return 1.0
                prev = fsc_curve[idx_s - 1]
                frac = (prev - thresh) / max(prev - val, 1e-12)
                return float((k_shell - 1) + frac)
        return float(r_max)

    k_05 = crossing_shell(0.5)
    k_0143 = crossing_shell(0.143)
    nyquist_k = D / 2.0
    return {
        "r_max": r_max,
        "fsc_mean": round(float(sum(fsc_curve) / len(fsc_curve)), 4),
        "fsc_q25": round(float(fsc_curve[r_max // 4]), 4),
        "fsc_q50": round(float(fsc_curve[r_max // 2]), 4),
        "fsc_q75": round(float(fsc_curve[(3 * r_max) // 4]), 4),
        "fsc_nyquist_minus_1": round(float(fsc_curve[-1]), 4),
        "fsc_min": round(float(min(fsc_curve)), 4),
        "fsc_05_shell_k": round(k_05, 2),
        "fsc_05_nyquist_frac": round(k_05 / nyquist_k, 4),
        "fsc_05_resolution_A": round((D * pixel_size) / max(k_05, 1e-6), 3),
        "fsc_0143_shell_k": round(k_0143, 2),
        "fsc_0143_nyquist_frac": round(k_0143 / nyquist_k, 4),
        "fsc_0143_resolution_A": round((D * pixel_size) / max(k_0143, 1e-6), 3),
        "curve": [round(float(x), 5) for x in fsc_curve],
    }


def compute_so3_pose_errors(
    pred_idx: torch.Tensor,
    gt_idx: torch.Tensor,
    R_cand_f64: torch.Tensor,
    R_cand_f32: torch.Tensor,
) -> dict[str, float]:
    exact_match = float((pred_idx == gt_idx).to(torch.float64).mean().item())

    # Exact SO(3) geodesic error on underlying FP64 rotations
    R_pred64 = R_cand_f64[pred_idx]
    R_gt64 = R_cand_f64[gt_idx]
    tr64 = torch.diagonal(torch.matmul(R_pred64.transpose(-1, -2), R_gt64), dim1=-2, dim2=-1).sum(dim=-1)
    ang64 = torch.acos(torch.clamp((tr64 - 1.0) * 0.5, -1.0, 1.0)) * (180.0 / math.pi)

    # Also compute direct FP32 matrix trace formula promoted to FP64 before acos
    R_pred32 = R_cand_f32[pred_idx].to(torch.float64)
    R_gt32 = R_cand_f32[gt_idx].to(torch.float64)
    tr32 = torch.diagonal(torch.matmul(R_pred32.transpose(-1, -2), R_gt32), dim1=-2, dim2=-1).sum(dim=-1)
    ang32 = torch.acos(torch.clamp((tr32 - 1.0) * 0.5, -1.0, 1.0)) * (180.0 / math.pi)

    return {
        "exact_match_rate": round(exact_match, 6),
        "geodesic_mean_deg": round(float(ang64.mean().item()), 6),
        "geodesic_max_deg": round(float(ang64.max().item()), 6),
        "geodesic_f32_trace_mean_deg": round(float(ang32.mean().item()), 6),
    }


# =============================================================================
# 4. Hard Mathematical Self-Consistency Verifications (Check 1 & Unit Oracles)
# =============================================================================

def verify_fp64_reference_self_consistency() -> dict[str, Any]:
    """
    Executes CPU FP64 hard mathematical checks on the independent reference:
      1. Multi-box (D=8, 16, 32) adjointness <PV, Y> == <V, P*Y> (eps_pair < 1e-10)
      2. 24-pose chiral 4-point non-coplanar integer projection oracle (det = +26)
      3. Polar vs algebraic quadratic CTF equivalence (< 1e-12)
    """
    max_eps_pair = 0.0
    max_eps_norm = 0.0
    max_herm_err = 0.0

    for D, seed in ((8, 3), (16, 7), (32, 19)):
        r = D // 2 - 1
        g = torch.Generator(device="cpu").manual_seed(seed)
        v = torch.randn((D, D, D), generator=g, dtype=torch.float64) + 0.35
        V = project_hermitian_3d(torch.fft.rfftn(torch.fft.fftshift(v), dim=(-3, -2, -1), norm="backward"))

        R_rand = make_random_so3(10, seed=seed + 100, device="cpu", dtype=torch.float64)
        R_eye = torch.eye(3, dtype=torch.float64).unsqueeze(0)
        R_y90 = torch.tensor([[[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]], dtype=torch.float64)
        R = torch.cat([R_eye, R_y90, R_rand], dim=0).contiguous()
        M = R.shape[0]

        y_real = torch.randn((M, D, D), generator=g, dtype=torch.float64) + 0.25
        Y = project_hermitian_2d(torch.fft.rfft2(torch.fft.fftshift(y_real, dim=(-2, -1)), dim=(-2, -1), norm="backward"))
        mask, *_ = build_omega_coords(D, r, "cpu")
        Y = (Y * mask.unsqueeze(0)).contiguous()

        S = pytorch_ref_project(V, R, fourier_radius_cutoff=float(r))
        G, _ = pytorch_ref_mstep_backproject(Y, R, ctf_params=None, fourier_radius_cutoff=float(r))

        L = real_inner_2d(S, Y)
        Q = real_inner_3d(V, G)
        nS = math.sqrt(max(real_inner_2d(S, S), 0.0))
        nY = math.sqrt(max(real_inner_2d(Y, Y), 0.0))
        nV = math.sqrt(max(real_inner_3d(V, V), 0.0))
        nG = math.sqrt(max(real_inner_3d(G, G), 0.0))

        eps_pair = abs(L - Q) / max(abs(L), abs(Q), 1e-30)
        eps_norm = abs(L - Q) / max(nS * nY, nV * nG, 1e-30)
        max_eps_pair = max(max_eps_pair, eps_pair)
        max_eps_norm = max(max_eps_norm, eps_norm)
        max_herm_err = max(max_herm_err, hermitian_boundary_error_3d(G))

    if max_eps_pair >= 1e-10:
        raise AssertionError(f"[FAIL] FP64 reference adjointness failed: max_eps_pair={max_eps_pair:.3e}")

    # 24-pose chiral discrete 4-point signed-permutation oracle (SPEC.md §9.2)
    D_ch = 16
    h_ch = D_ch // 2
    r_ch = h_ch - 1
    pts_xyz = [(0, 0, 0), (2, 1, 0), (-1, 3, 1), (1, -2, 3)]
    amps = [1.0, 2.0, 3.0, 5.0]
    d1 = torch.tensor([2.0, 1.0, 0.0], dtype=torch.float64)
    d2 = torch.tensor([-1.0, 3.0, 1.0], dtype=torch.float64)
    d3 = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64)
    oriented_det = float(torch.linalg.det(torch.stack([d1, d2, d3], dim=1)).item())
    assert round(oriented_det) == 26, f"Expected chiral determinant +26, got {oriented_det}"

    v_pts = torch.zeros((D_ch, D_ch, D_ch), dtype=torch.float64)
    for (ax, ay, az), amp in zip(pts_xyz, amps):
        v_pts[az + h_ch, ay + h_ch, ax + h_ch] += amp
    V_pts = project_hermitian_3d(torch.fft.rfftn(torch.fft.fftshift(v_pts), dim=(-3, -2, -1), norm="backward"))

    R_24 = make_24_signed_permutation_so3(device="cpu", dtype=torch.float64)
    S_24 = pytorch_ref_project(V_pts, R_24, fourier_radius_cutoff=float(r_ch))

    mask_ch, *_ = build_omega_coords(D_ch, r_ch, "cpu")
    p_oracle_real = torch.zeros((24, D_ch, D_ch), dtype=torch.float64)
    for m_idx in range(24):
        RmT = R_24[m_idx].transpose(0, 1)
        for (ax, ay, az), amp in zip(pts_xyz, amps):
            a_vec = torch.tensor([float(ax), float(ay), float(az)], dtype=torch.float64)
            cam = torch.matmul(RmT, a_vec)
            sx = int(round(float(cam[0].item()))) + h_ch
            sy = int(round(float(cam[1].item()))) + h_ch
            p_oracle_real[m_idx, sy, sx] += amp
    S_oracle = torch.fft.rfft2(torch.fft.fftshift(p_oracle_real, dim=(-2, -1)), dim=(-2, -1), norm="backward")
    S_oracle = (S_oracle * mask_ch.unsqueeze(0)).contiguous()
    chiral_oracle_err = rel_l2_error(S_24, S_oracle)
    if chiral_oracle_err >= 1e-12:
        raise AssertionError(f"[FAIL] 24-pose chiral discrete oracle failed: rel_err={chiral_oracle_err:.3e}")

    # CTF polar vs quadratic equivalence check
    g_ctf = torch.Generator(device="cpu").manual_seed(812)
    N_ctf = 20
    ctf_test = torch.stack(
        [
            5000.0 + 20000.0 * torch.rand(N_ctf, generator=g_ctf, dtype=torch.float64),
            5000.0 + 20000.0 * torch.rand(N_ctf, generator=g_ctf, dtype=torch.float64),
            math.pi * torch.rand(N_ctf, generator=g_ctf, dtype=torch.float64),
            0.018 + 0.005 * torch.rand(N_ctf, generator=g_ctf, dtype=torch.float64),
            2.0e7 + 1.0e7 * torch.rand(N_ctf, generator=g_ctf, dtype=torch.float64),
            0.05 + 0.10 * torch.rand(N_ctf, generator=g_ctf, dtype=torch.float64),
            0.8 + 0.6 * torch.rand(N_ctf, generator=g_ctf, dtype=torch.float64),
            40.0 * torch.rand(N_ctf, generator=g_ctf, dtype=torch.float64),
            1.5 * torch.rand(N_ctf, generator=g_ctf, dtype=torch.float64),
        ],
        dim=1,
    )
    _, _, kx_c, ky_c, _, _ = build_omega_coords(32, 15, "cpu")
    C_pol = compute_ctf_polar_oracle_omega(ctf_test, 32, kx_c, ky_c, dtype=torch.float64)
    C_quad = compute_ctf_quadratic_omega(ctf_test, 32, kx_c.to(torch.float64), ky_c.to(torch.float64))
    ctf_max_diff = float((C_pol - C_quad).abs().max().item())
    if ctf_max_diff >= 1e-11:
        raise AssertionError(f"[FAIL] CTF quadratic reduction mismatch: max_diff={ctf_max_diff:.3e}")

    return {
        "fp64_max_adjoint_eps_pair": max_eps_pair,
        "fp64_max_adjoint_eps_norm": max_eps_norm,
        "fp64_max_hermitian_boundary_err": max_herm_err,
        "chiral_24pose_oriented_det": oriented_det,
        "chiral_24pose_oracle_rel_l2": chiral_oracle_err,
        "ctf_polar_vs_quadratic_max_abs_diff": ctf_max_diff,
    }


def verify_suite_gpu_fp32_adjoint_and_unit_accuracy(suite: OperatorSuite, ref_suite: OperatorSuite) -> dict[str, Any]:
    """
    Executes GPU FP32 hard validation on a candidate OperatorSuite (SPEC.md §8.4, §9.1, §9.2):
      1. Adjointness <PV, Y> == <V, P*Y> on D in {16, 32, 64} (correlated random Y eps_pair < 1e-5;
         uncorrelated random Y eps_norm < 1e-5).
      2. Direct L2 agreement vs independent PyTorch reference on project, estep (with astigmatic CTF,
         B-factor, phase_shift, and exact zero-residual match), and mstep (with particle_weights).
    """
    device = "cuda"
    max_corr_eps_pair = 0.0
    max_corr_eps_norm = 0.0
    max_indep_eps_pair = 0.0
    max_indep_eps_norm = 0.0
    max_proj_rel_l2 = 0.0
    max_adj_rel_l2 = 0.0
    max_herm_err = 0.0

    for D, seed in ((16, 41), (32, 53), (64, 67)):
        r = D // 2 - 1
        g = torch.Generator(device="cpu").manual_seed(seed)
        v = (torch.randn((D, D, D), generator=g, dtype=torch.float32) + 0.2).to(device)
        V = project_hermitian_3d(
            torch.fft.rfftn(torch.fft.fftshift(v, dim=(-3, -2, -1)), dim=(-3, -2, -1), norm="backward")
        ).to(torch.complex64).contiguous()

        R_rand = make_random_so3(14, seed=seed + 200, device=device, dtype=torch.float32)
        R_eye = torch.eye(3, device=device, dtype=torch.float32).unsqueeze(0)
        R_y90 = torch.tensor([[[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]], device=device, dtype=torch.float32)
        R = torch.cat([R_eye, R_y90, R_rand], dim=0).contiguous()
        M = R.shape[0]

        mask, *_ = build_omega_coords(D, r, device)
        z = torch.randn((M, D, D), generator=g, dtype=torch.float32).to(device)
        Z = project_hermitian_2d(
            torch.fft.rfft2(torch.fft.fftshift(z, dim=(-2, -1)), dim=(-2, -1), norm="backward")
        )
        Z = (Z * mask.unsqueeze(0)).to(torch.complex64).contiguous()

        S_ref = ref_suite.project(V, R, fourier_radius_cutoff=float(r))
        S_cand = suite.project(V, R, fourier_radius_cutoff=float(r))
        max_proj_rel_l2 = max(max_proj_rel_l2, rel_l2_error(S_cand, S_ref))

        nS = math.sqrt(max(real_inner_2d(S_ref, S_ref), 1e-30))
        nZ = math.sqrt(max(real_inner_2d(Z, Z), 1e-30))
        Y_corr = (S_ref + 0.2 * (nS / nZ) * Z).to(torch.complex64).contiguous()

        G_ref, _ = ref_suite.mstep(Y_corr, R, ctf_params=None, particle_weights=None, fourier_radius_cutoff=float(r))
        G_cand, _ = suite.mstep(Y_corr, R, ctf_params=None, particle_weights=None, fourier_radius_cutoff=float(r))
        max_adj_rel_l2 = max(max_adj_rel_l2, rel_l2_error(G_cand, G_ref))
        max_herm_err = max(max_herm_err, hermitian_boundary_error_3d(G_cand))

        L_c = real_inner_2d(S_cand, Y_corr)
        Q_c = real_inner_3d(V, G_cand)
        nSc = math.sqrt(max(real_inner_2d(S_cand, S_cand), 0.0))
        nYc = math.sqrt(max(real_inner_2d(Y_corr, Y_corr), 0.0))
        nVc = math.sqrt(max(real_inner_3d(V, V), 0.0))
        nGc = math.sqrt(max(real_inner_3d(G_cand, G_cand), 0.0))
        max_corr_eps_pair = max(max_corr_eps_pair, abs(L_c - Q_c) / max(abs(L_c), abs(Q_c), 1e-30))
        max_corr_eps_norm = max(max_corr_eps_norm, abs(L_c - Q_c) / max(nSc * nYc, nVc * nGc, 1e-30))

        # Independent zero-mean random Y check
        G_ind, _ = suite.mstep(Z, R, ctf_params=None, particle_weights=None, fourier_radius_cutoff=float(r))
        L_i = real_inner_2d(S_cand, Z)
        Q_i = real_inner_3d(V, G_ind)
        nGi = math.sqrt(max(real_inner_3d(G_ind, G_ind), 0.0))
        max_indep_eps_pair = max(max_indep_eps_pair, abs(L_i - Q_i) / max(abs(L_i), abs(Q_i), 1e-30))
        max_indep_eps_norm = max(max_indep_eps_norm, abs(L_i - Q_i) / max(nSc * nZ, nVc * nGi, 1e-30))

    if max_corr_eps_pair >= 1e-5:
        raise AssertionError(f"[FAIL] {suite.name} GPU FP32 adjointness failed: eps_pair={max_corr_eps_pair:.3e} >= 1e-5")
    if max_indep_eps_norm >= 1e-5:
        raise AssertionError(f"[FAIL] {suite.name} GPU FP32 independent adjoint norm failed: eps_norm={max_indep_eps_norm:.3e} >= 1e-5")
    if max_proj_rel_l2 >= 1e-5:
        raise AssertionError(f"[FAIL] {suite.name} forward projection deviated from reference: rel_l2={max_proj_rel_l2:.3e}")
    if max_adj_rel_l2 >= 1e-5:
        raise AssertionError(f"[FAIL] {suite.name} adjoint backproject deviated from reference: rel_l2={max_adj_rel_l2:.3e}")

    # Unit accuracy check on E-step & M-step with full 9-col astigmatic CTF + non-uniform particle_weights (including 0.0)
    D_u, N_u, M_u = 32, 24, 15
    r_u = D_u // 2 - 1
    g_u = torch.Generator(device="cpu").manual_seed(909)
    v_u = make_broadband_chiral_molecule(D_u, device=device)
    V_u = project_hermitian_3d(
        torch.fft.rfftn(torch.fft.fftshift(v_u, dim=(-3, -2, -1)), dim=(-3, -2, -1), norm="backward")
    ).to(torch.complex64).contiguous()
    R_u, _ = make_super_fibonacci_so3(M_u, seed=910, device=device, dtype=torch.float32)
    gt_u = (torch.arange(N_u) % M_u).to(device)
    ctf_u = torch.stack(
        [
            8000.0 + 12000.0 * torch.rand(N_u, generator=g_u),
            8000.0 + 12000.0 * torch.rand(N_u, generator=g_u),
            math.pi * torch.rand(N_u, generator=g_u),
            torch.full((N_u,), 0.019687),
            torch.full((N_u,), 2.7e7),
            torch.full((N_u,), 0.10),
            0.9 + 0.4 * torch.rand(N_u, generator=g_u),
            10.0 + 25.0 * torch.rand(N_u, generator=g_u),
            0.5 * torch.rand(N_u, generator=g_u),
        ],
        dim=1,
    ).to(dtype=torch.float32, device=device).contiguous()

    # Noiseless exact particles to test zero-residual stability (SPEC.md §7.3, §9.2)
    S_u = ref_suite.project(V_u, R_u, fourier_radius_cutoff=float(r_u))
    _, flat_u, kx_u, ky_u, m2_u, _ = build_omega_coords(D_u, r_u, device)
    C_u = compute_ctf_quadratic_omega(ctf_u, D_u, kx_u.to(torch.float32), ky_u.to(torch.float32))
    P_u = torch.zeros((N_u, D_u * (D_u // 2 + 1)), dtype=torch.complex64, device=device)
    P_u[:, flat_u] = S_u.reshape(M_u, -1)[gt_u][:, flat_u] * C_u
    P_u = project_hermitian_2d(P_u.reshape(N_u, D_u, D_u // 2 + 1))

    scores_ref = ref_suite.estep(V_u, P_u, R_u, ctf_u, fourier_radius_cutoff=float(r_u))
    scores_cand = suite.estep(V_u, P_u, R_u, ctf_u, fourier_radius_cutoff=float(r_u))
    estep_rel_l2 = rel_l2_error_real(scores_cand, scores_ref)

    # Check noiseless true-pose scores are ~0 relative to particle energy E_n and argmin is 100% exact
    E_n = ((P_u.reshape(N_u, -1)[:, flat_u].abs() ** 2) * m2_u.to(torch.float32).unsqueeze(0)).sum(dim=-1)
    true_scores = scores_cand[torch.arange(N_u, device=device), gt_u]
    zero_res_ratio = float((true_scores.abs() / torch.clamp(E_n, min=1.0)).max().item())
    noiseless_pose_acc = float((torch.argmin(scores_cand, dim=1) == gt_u).to(torch.float32).mean().item())

    if estep_rel_l2 >= 1e-5 or zero_res_ratio >= 1e-5 or noiseless_pose_acc < 1.0:
        raise AssertionError(
            f"[FAIL] {suite.name} E-step unit check failed: rel_l2={estep_rel_l2:.3e}, "
            f"zero_res_ratio={zero_res_ratio:.3e}, noiseless_acc={noiseless_pose_acc}"
        )

    weights_u = torch.rand(N_u, generator=g_u, dtype=torch.float32).to(device)
    weights_u[0] = 0.0  # Test zero-weight particle rule (SPEC.md §6.2)
    weights_u = weights_u.contiguous()
    R_assigned_u = R_u[gt_u].contiguous()
    Gn_ref, Gd_ref = ref_suite.mstep(
        P_u, R_assigned_u, ctf_u, particle_weights=weights_u, fourier_radius_cutoff=float(r_u)
    )
    Gn_cand, Gd_cand = suite.mstep(
        P_u, R_assigned_u, ctf_u, particle_weights=weights_u, fourier_radius_cutoff=float(r_u)
    )
    mstep_gn_rel_l2 = rel_l2_error(Gn_cand, Gn_ref)
    mstep_gd_rel_l2 = rel_l2_error_real(Gd_cand, Gd_ref)
    if mstep_gn_rel_l2 >= 1e-5 or mstep_gd_rel_l2 >= 1e-5:
        raise AssertionError(
            f"[FAIL] {suite.name} M-step weighted unit check failed: "
            f"G_num rel_l2={mstep_gn_rel_l2:.3e}, G_den rel_l2={mstep_gd_rel_l2:.3e}"
        )

    return {
        "gpu_fp32_corr_eps_pair": max_corr_eps_pair,
        "gpu_fp32_corr_eps_norm": max_corr_eps_norm,
        "gpu_fp32_indep_eps_pair": max_indep_eps_pair,
        "gpu_fp32_indep_eps_norm": max_indep_eps_norm,
        "project_vs_ref_rel_l2": max_proj_rel_l2,
        "adjoint_vs_ref_rel_l2": max_adj_rel_l2,
        "hermitian_boundary_err": max_herm_err,
        "unit_estep_rel_l2": estep_rel_l2,
        "unit_estep_zero_residual_ratio": zero_res_ratio,
        "unit_mstep_gnum_rel_l2": mstep_gn_rel_l2,
        "unit_mstep_gden_rel_l2": mstep_gd_rel_l2,
    }


def verify_triton_autotune_cross_platform_contract(triton_mod) -> dict[str, Any]:
    """Static verification of make_autotune_configs() for both ROCm HIP and NVIDIA CUDA (SPEC.md §8.3)."""
    orig_is_hip = triton_mod.IS_HIP
    report: dict[str, Any] = {"actual_is_hip": bool(orig_is_hip), "hip_branch": {}, "cuda_branch": {}}
    kernels = ("project", "estep", "backproject")

    try:
        # 1. Test IS_HIP = True branch
        triton_mod.IS_HIP = True
        for k in kernels:
            cfgs = triton_mod.make_autotune_configs(k)
            assert isinstance(cfgs, list) and len(cfgs) > 0, f"Empty HIP configs for {k}"
            waves = set()
            for c in cfgs:
                assert "waves_per_eu" in c.kwargs, f"HIP config for {k} missing waves_per_eu in kwargs: {c.kwargs}"
                waves.add(c.kwargs["waves_per_eu"])
                if k != "estep":
                    assert "BLOCK_M" not in c.kwargs, f"{k} must not carry unused BLOCK_M"
            assert {1, 2, 4}.issubset(waves), f"HIP waves_per_eu for {k} must cover [1,2,4], got {waves}"
            report["hip_branch"][k] = {"num_configs": len(cfgs), "waves_per_eu": sorted(waves)}

        # 2. Test IS_HIP = False (CUDA sm_75 Turing compatibility) branch
        triton_mod.IS_HIP = False
        for k in kernels:
            cfgs = triton_mod.make_autotune_configs(k)
            assert isinstance(cfgs, list) and len(cfgs) > 0, f"Empty CUDA configs for {k}"
            stages = set()
            for c in cfgs:
                assert "waves_per_eu" not in c.kwargs, f"CUDA config for {k} MUST NOT contain waves_per_eu!"
                stages.add(c.num_stages)
                if k != "estep":
                    assert "BLOCK_M" not in c.kwargs, f"{k} must not carry unused BLOCK_M"
            assert {1, 2}.issubset(stages), f"CUDA num_stages for {k} must cover [1,2] for Turing sm_75, got {stages}"
            report["cuda_branch"][k] = {"num_configs": len(cfgs), "num_stages": sorted(stages)}
    finally:
        triton_mod.IS_HIP = orig_is_hip

    return report


# =============================================================================
# 5. Timing, Roofline Bandwidth & Graph Replay Scorer
# =============================================================================

def time_cuda_callable(fn: Callable[[], Any], warmup: int = 3, rep: int = 12) -> dict[str, Any]:
    """
    Separates first-call compile/autotune overhead from steady-state CUDA event latency,
    and records peak & delta VRAM allocated during steady-state execution.
    """
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    first_out = fn()
    torch.cuda.synchronize()
    first_call_ms = (time.perf_counter() - t0) * 1000.0

    for _ in range(max(0, warmup - 1)):
        _ = fn()
    torch.cuda.synchronize()

    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    base_mem = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    times_ms: list[float] = []
    last_out = first_out
    for _ in range(rep):
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        last_out = fn()
        end_ev.record()
        torch.cuda.synchronize()
        times_ms.append(float(start_ev.elapsed_time(end_ev)))

    peak_mem = torch.cuda.max_memory_allocated()
    times_sorted = sorted(times_ms)
    avg_ms = sum(times_ms) / len(times_ms)
    med_ms = times_sorted[len(times_sorted) // 2]
    min_ms = times_sorted[0]
    p95_ms = times_sorted[min(len(times_sorted) - 1, int(0.95 * len(times_sorted)))]

    return {
        "output": last_out,
        "compile_autotune_ms": round(first_call_ms, 3),
        "avg_ms": round(avg_ms, 4),
        "median_ms": round(med_ms, 4),
        "min_ms": round(min_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "peak_vram_mib": round(peak_mem / (1024 * 1024), 2),
        "working_vram_delta_mib": round(max(0, peak_mem - base_mem) / (1024 * 1024), 2),
    }


def measure_graph_replay_speedup(
    estep_fn: Callable[[], torch.Tensor],
    mstep_fn: Callable[[], tuple[torch.Tensor, torch.Tensor]],
    n_inner_iters: int = 4,
    n_replays: int = 8,
) -> dict[str, Any]:
    """Tests CUDA/HIP Graph multi-iteration E+M loop capture & replay benefit (Step 4.3)."""
    try:
        torch.cuda.synchronize()
        # Eager multi-iteration baseline
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(n_inner_iters):
            s_ref = estep_fn()
            gn_ref, gd_ref = mstep_fn()
        ev1.record()
        torch.cuda.synchronize()
        eager_per_iter_ms = ev0.elapsed_time(ev1) / n_inner_iters

        g = torch.cuda.CUDAGraph()
        s_cap = None
        gn_cap = None
        gd_cap = None
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            # Warmup on capture stream
            _ = estep_fn()
            _ = mstep_fn()
        torch.cuda.synchronize()

        with torch.cuda.graph(g, stream=stream):
            for _ in range(n_inner_iters):
                s_cap = estep_fn()
                gn_cap, gd_cap = mstep_fn()
        torch.cuda.synchronize()

        ev0.record()
        for _ in range(n_replays):
            g.replay()
        ev1.record()
        torch.cuda.synchronize()
        graph_per_iter_ms = ev0.elapsed_time(ev1) / (n_replays * n_inner_iters)

        err_s = rel_l2_error_real(s_cap, s_ref)
        err_gn = rel_l2_error(gn_cap, gn_ref)
        err_gd = rel_l2_error_real(gd_cap, gd_ref)

        return {
            "supported": True,
            "eager_em_iter_ms": round(eager_per_iter_ms, 4),
            "graph_em_iter_ms": round(graph_per_iter_ms, 4),
            "speedup_x": round(eager_per_iter_ms / max(graph_per_iter_ms, 1e-6), 3),
            "replay_scores_rel_l2": err_s,
            "replay_gnum_rel_l2": err_gn,
            "replay_gden_rel_l2": err_gd,
        }
    except Exception as exc:
        return {"supported": False, "reason": str(exc)}


def benchmark_suite_on_dataset(
    suite: OperatorSuite,
    ds: dict[str, Any],
    ref_outputs: dict[str, Any] | None,
    dram_peak_gbps: float,
    cache_peak_gbps: float,
    warmup: int,
    rep: int,
    test_graph: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    D, H, N, M, r = ds["D"], ds["H"], ds["N"], ds["M"], ds["r"]
    K_omega, K_c = ds["num_omega"], ds["num_c"]
    V_gt = ds["V_gt"]
    V_mirror = ds["V_mirror"]
    particles = ds["particles"]
    R_cand_f32 = ds["R_cand_f32"]
    R_cand_f64 = ds["R_cand_f64"]
    gt_idx = ds["gt_idx"]
    ctf_params = ds["ctf_params"]
    tau = ds["tau"]

    # 0. Pure forward projection timing (M slices)
    proj_stats = time_cuda_callable(
        lambda: suite.project(V_gt, R_cand_f32, fourier_radius_cutoff=float(r)),
        warmup=warmup,
        rep=rep,
    )
    S_out = proj_stats.pop("output")

    # 1. Full fused E-step timing (N particles x M candidate poses)
    estep_stats = time_cuda_callable(
        lambda: suite.estep(V_gt, particles, R_cand_f32, ctf_params, fourier_radius_cutoff=float(r)),
        warmup=warmup,
        rep=rep,
    )
    scores = estep_stats.pop("output")

    pred_idx = torch.argmin(scores, dim=1)
    pose_metrics = compute_so3_pose_errors(pred_idx, gt_idx, R_cand_f64, R_cand_f32)
    R_pred = R_cand_f32[pred_idx].contiguous()

    # 2. Full fused M-step timing (N particles -> 3D G_num, G_den using E-step's predicted R_pred)
    mstep_stats = time_cuda_callable(
        lambda: suite.mstep(
            particles, R_pred, ctf_params, particle_weights=None, fourier_radius_cutoff=float(r)
        ),
        warmup=warmup,
        rep=rep,
    )
    G_num, G_den = mstep_stats.pop("output")

    # Host-side Wiener / coverage-normalized reconstruction (SPEC.md §6.3)
    V_rec = (G_num / (G_den + tau)).to(torch.complex64)
    fsc_gt = compute_3d_fsc_metrics(V_rec, V_gt, r_max=r, pixel_size=1.0)
    fsc_mirror = compute_3d_fsc_metrics(V_rec, V_mirror, r_max=r, pixel_size=1.0)

    # Hard physical closed-loop assertions (Check 2)
    if pose_metrics["exact_match_rate"] < 0.99 or pose_metrics["geodesic_mean_deg"] > 0.5:
        raise AssertionError(
            f"[FAIL] {suite.name} D={D} failed pose recovery: {pose_metrics}"
        )
    if fsc_gt["fsc_q50"] < 0.5 or fsc_gt["fsc_q75"] < 0.25 or fsc_gt["fsc_mean"] <= fsc_mirror["fsc_mean"] + 0.35:
        raise AssertionError(
            f"[FAIL] {suite.name} D={D} failed chiral 3D FSC high-frequency integrity: "
            f"FSC_q50={fsc_gt['fsc_q50']}, FSC_q75={fsc_gt['fsc_q75']}, mirror_mean={fsc_mirror['fsc_mean']}"
        )

    vs_ref = {}
    if ref_outputs is not None:
        vs_ref = {
            "project_rel_l2": rel_l2_error(S_out, ref_outputs["S_out"]),
            "scores_rel_l2": rel_l2_error_real(scores, ref_outputs["scores"]),
            "gnum_rel_l2": rel_l2_error(G_num, ref_outputs["G_num"]),
            "gden_rel_l2": rel_l2_error_real(G_den, ref_outputs["G_den"]),
            "vrec_rel_l2": rel_l2_error(V_rec, ref_outputs["V_rec"]),
        }
        if vs_ref["scores_rel_l2"] >= 1e-4 or vs_ref["gnum_rel_l2"] >= 2e-4 or vs_ref["gden_rel_l2"] >= 2e-4:
            raise AssertionError(f"[FAIL] {suite.name} D={D} numerical drift vs reference: {vs_ref}")

    # Fixed problem-dependent byte numerators (identical across all implementations for fair comparison)
    # E-step compulsory tensor I/O: read V + read P + read R + read CTF + write scores
    estep_cold_io_bytes = (8 * D * D * H) + (8 * N * D * H) + (36 * M) + (36 * N) + (4 * N * M)
    # E-step trilinear gather + P stream: 8 complex64 corners per (M, K_omega) + active P + write scores
    estep_trilinear_io_bytes = (64 * M * K_omega) + (8 * N * D * H) + (36 * M) + (36 * N) + (4 * N * M)
    # E-step logical unfused traffic eliminated by fusion: 8-corner gather + N*M complex64 slice reads
    estep_unfused_logical_bytes = (64 * M * K_omega) + (8 * N * M * K_omega) + (4 * N * M)

    # M-step compulsory tensor I/O: read P + read R + read CTF + write G_num + write G_den
    mstep_cold_io_bytes = (8 * N * D * H) + (36 * N) + (36 * N) + (12 * D * D * H)
    # M-step scatter RMW traffic: read P + 8 corners * (8B G_num + 4B G_den) per non-redundant source N * K_c
    mstep_scatter_logical_bytes = (8 * N * D * H) + (96 * N * K_c) + (12 * D * D * H)

    e_sec = estep_stats["avg_ms"] * 1e-3
    m_sec = mstep_stats["avg_ms"] * 1e-3
    p_sec = proj_stats["avg_ms"] * 1e-3

    estep_eff_gbps = (estep_trilinear_io_bytes / e_sec) / 1e9
    estep_cold_gbps = (estep_cold_io_bytes / e_sec) / 1e9
    estep_logical_gbps = (estep_unfused_logical_bytes / e_sec) / 1e9

    mstep_cold_gbps = (mstep_cold_io_bytes / m_sec) / 1e9
    mstep_scatter_gbps = (mstep_scatter_logical_bytes / m_sec) / 1e9

    graph_info = None
    if test_graph:
        graph_info = measure_graph_replay_speedup(
            lambda: suite.estep(V_gt, particles, R_cand_f32, ctf_params, fourier_radius_cutoff=float(r)),
            lambda: suite.mstep(particles, R_pred, ctf_params, particle_weights=None, fourier_radius_cutoff=float(r)),
        )

    result = {
        "project_only": {
            **proj_stats,
            "slices_per_sec": round(M / p_sec, 2),
        },
        "estep": {
            **estep_stats,
            "pose_particles_per_sec": round((N * M) / e_sec, 2),
            "slices_per_sec_equiv": round((N * M) / e_sec, 2),
            "cold_tensor_io_gbps": round(estep_cold_gbps, 2),
            "cold_tensor_io_pct_dram_peak": round(100.0 * estep_cold_gbps / dram_peak_gbps, 2),
            "effective_trilinear_io_gbps": round(estep_eff_gbps, 2),
            "effective_trilinear_io_pct_dram_peak": round(100.0 * estep_eff_gbps / dram_peak_gbps, 2),
            "unfused_logical_bandwidth_gbps": round(estep_logical_gbps, 2),
            "unfused_logical_pct_cache_peak": round(100.0 * estep_logical_gbps / cache_peak_gbps, 2),
        },
        "mstep": {
            **mstep_stats,
            "slices_per_sec": round(N / m_sec, 2),
            "cold_tensor_io_gbps": round(mstep_cold_gbps, 2),
            "cold_tensor_io_pct_dram_peak": round(100.0 * mstep_cold_gbps / dram_peak_gbps, 2),
            "effective_scatter_traffic_gbps": round(mstep_scatter_gbps, 2),
            "effective_scatter_pct_dram_peak": round(100.0 * mstep_scatter_gbps / dram_peak_gbps, 2),
            "effective_scatter_pct_cache_peak": round(100.0 * mstep_scatter_gbps / cache_peak_gbps, 2),
        },
        "em_combined_avg_ms": round(estep_stats["avg_ms"] + mstep_stats["avg_ms"], 4),
        "pose_accuracy": pose_metrics,
        "fsc_vs_gt": {k: v for k, v in fsc_gt.items() if k != "curve"},
        "fsc_vs_mirror_chiral_control": {
            "fsc_mean": fsc_mirror["fsc_mean"],
            "fsc_q50": fsc_mirror["fsc_q50"],
        },
        "vs_pytorch_ref": vs_ref,
    }
    if graph_info is not None:
        result["cuda_hip_graph_replay"] = graph_info

    raw_out = {"S_out": S_out, "scores": scores, "G_num": G_num, "G_den": G_den, "V_rec": V_rec}
    return result, raw_out


# =============================================================================
# 6. Dynamic Discovery & Main Orchestration Entrypoint
# =============================================================================

def discover_triton_suites(require_triton: bool) -> tuple[Any | None, list[OperatorSuite]]:
    kernel_path = Path(__file__).resolve().parent / "triton_cryoem_kernels.py"
    if not kernel_path.exists():
        if require_triton:
            raise FileNotFoundError(f"--require-triton set, but {kernel_path} does not exist!")
        return None, []

    mod = importlib.import_module("triton_cryoem_kernels")
    for req_attr in ("IS_HIP", "make_autotune_configs", "triton_project", "triton_estep_pose_search", "triton_mstep_backproject"):
        if not hasattr(mod, req_attr):
            raise AttributeError(f"triton_cryoem_kernels.py missing frozen SPEC.md symbol: {req_attr}")

    suites: list[OperatorSuite] = []
    has_v1 = hasattr(mod, "triton_estep_pose_search_v1") and hasattr(mod, "triton_mstep_backproject_v1")
    has_v2 = hasattr(mod, "triton_estep_pose_search_v2") and hasattr(mod, "triton_mstep_backproject_v2")

    if has_v1:
        suites.append(
            OperatorSuite(
                name="triton_v1",
                project=getattr(mod, "triton_project_v1", mod.triton_project),
                estep=mod.triton_estep_pose_search_v1,
                mstep=mod.triton_mstep_backproject_v1,
            )
        )
    if has_v2:
        suites.append(
            OperatorSuite(
                name="triton_v2",
                project=getattr(mod, "triton_project_v2", mod.triton_project),
                estep=mod.triton_estep_pose_search_v2,
                mstep=mod.triton_mstep_backproject_v2,
            )
        )
        # If default symbols differ from v2, also verify default alias
        if (
            mod.triton_estep_pose_search is not mod.triton_estep_pose_search_v2
            or mod.triton_mstep_backproject is not mod.triton_mstep_backproject_v2
        ):
            suites.append(
                OperatorSuite(
                    name="triton_default",
                    project=mod.triton_project,
                    estep=mod.triton_estep_pose_search,
                    mstep=mod.triton_mstep_backproject,
                )
            )

    if not has_v1 and not has_v2:
        suites.append(
            OperatorSuite(
                name="triton_v1",
                project=mod.triton_project,
                estep=mod.triton_estep_pose_search,
                mstep=mod.triton_mstep_backproject,
            )
        )

    return mod, suites


def infer_default_gpu_tag() -> str:
    props = torch.cuda.get_device_properties(0)
    name = props.name
    if "9070" in name:
        return "RX9070XT"
    if "T4" in name:
        return "T4"
    arch = getattr(props, "gcnArchName", None) or f"sm{props.major}{props.minor}"
    return str(arch).split(":")[0].replace(" ", "_")


def load_hardware_peaks(root_dir: Path) -> tuple[float, float]:
    probe_file = root_dir / "hardware_probe.json"
    if probe_file.exists():
        data = json.loads(probe_file.read_text(encoding="utf-8"))
        bw = data.get("bandwidth", {})
        dram = float(bw.get("measured_dram_peak_gbps", 500.0))
        cache = float(bw.get("measured_cache_peak_gbps", dram))
        return dram, cache
    # Fallback quick 256MB copy measurement if hardware_probe.json hasn't been generated on target machine yet
    n = (256 * 1024 * 1024) // 4
    a = torch.randn(n, dtype=torch.float32, device="cuda")
    b = torch.empty_like(a)
    for _ in range(5):
        b.copy_(a)
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(15):
        b.copy_(a)
    ev1.record()
    torch.cuda.synchronize()
    ms = ev0.elapsed_time(ev1) / 15.0
    dram = (2.0 * n * 4) / (ms * 1e-3) / 1e9
    del a, b
    torch.cuda.empty_cache()
    return dram, dram


def main():
    parser = argparse.ArgumentParser(description="Immutable Cryo-EM E-M Kernel Verification & Benchmark Harness")
    parser.add_argument("--gpu-tag", type=str, default=None, help="Tag for benchmark_results_<gpu_tag>.json")
    parser.add_argument("--boxes", type=int, nargs="+", default=[128, 192], help="Cubic box sizes D")
    parser.add_argument("--num-particles", type=int, default=1024, help="Particle count N")
    parser.add_argument("--num-poses", type=int, default=64, help="Candidate pose count M")
    parser.add_argument("--snr", type=float, default=0.2, help="Real-space particle SNR")
    parser.add_argument("--warmup", type=int, default=3, help="Warmup iterations per timed op")
    parser.add_argument("--rep", type=int, default=10, help="Measured repetitions per timed op")
    parser.add_argument("--require-triton", action="store_true", help="Fail if triton_cryoem_kernels.py is missing")
    parser.add_argument("--skip-graph", action="store_true", help="Skip CUDA/HIP Graph replay benchmark")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "ROCm / CUDA GPU required!"
    this_file = Path(__file__).resolve()
    root_dir = this_file.parent
    harness_sha256 = sha256_of_file(this_file)
    spec_path = root_dir / "SPEC.md"
    spec_sha256 = sha256_of_file(spec_path) if spec_path.exists() else None

    is_hip = torch.version.hip is not None
    props = torch.cuda.get_device_properties(0)
    arch_code = getattr(props, "gcnArchName", None)
    arch_code = str(arch_code).split(":")[0] if arch_code else f"sm_{props.major}{props.minor}"
    gpu_tag = args.gpu_tag or infer_default_gpu_tag()
    dram_peak_gbps, cache_peak_gbps = load_hardware_peaks(root_dir)

    print("=" * 84)
    print(f"[Referee] cryo_bench_harness.py SHA-256: {harness_sha256}")
    print(f"[Referee] GPU: {props.name} ({arch_code}) | Backend: {'ROCm/HIP' if is_hip else 'CUDA'} | Tag: {gpu_tag}")
    print(f"[Referee] Roofline Reference: DRAM Peak = {dram_peak_gbps:.2f} GB/s | Cache Peak = {cache_peak_gbps:.2f} GB/s")
    print("=" * 84)

    # Step A: Hard Check 1a — CPU FP64 formula & 24-pose chiral discrete oracle
    t_chk = time.perf_counter()
    fp64_report = verify_fp64_reference_self_consistency()
    print(
        f"[PASS] Check 1a (CPU FP64 Adjoint & Chiral 24-Pose Oracle): "
        f"eps_pair={fp64_report['fp64_max_adjoint_eps_pair']:.3e}, "
        f"chiral_det={fp64_report['chiral_24pose_oriented_det']:+.1f}, "
        f"oracle_err={fp64_report['chiral_24pose_oracle_rel_l2']:.3e}, "
        f"ctf_diff={fp64_report['ctf_polar_vs_quadratic_max_abs_diff']:.3e} "
        f"({time.perf_counter() - t_chk:.2f}s)"
    )

    ref_suite = OperatorSuite(
        name="pytorch_ref",
        project=pytorch_ref_project,
        estep=pytorch_ref_estep_pose_search,
        mstep=pytorch_ref_mstep_backproject,
    )

    suites_to_run: list[OperatorSuite] = [ref_suite]

    tp_mod = try_load_torch_projectors()
    if tp_mod is not None:
        print(f"[Info] Detected warpem/torch-projectors ({getattr(tp_mod, '__version__', 'installed')}) — mounting C++/CUDA baseline!")
        suites_to_run.append(make_torch_projectors_impl(tp_mod))
    else:
        print("[Info] warpem/torch-projectors not installed in current environment — skipping optional baseline.")

    triton_mod, triton_suites = discover_triton_suites(args.require_triton)
    autotune_contract_report = None
    if triton_mod is not None:
        autotune_contract_report = verify_triton_autotune_cross_platform_contract(triton_mod)
        print(
            f"[PASS] Cross-Platform Autotune Static Audit: "
            f"HIP configs={autotune_contract_report['hip_branch']['estep']['num_configs']}, "
            f"CUDA configs={autotune_contract_report['cuda_branch']['estep']['num_configs']} (0 waves_per_eu leakage)"
        )
        suites_to_run.extend(triton_suites)
        print(f"[Info] Mounted Triton kernel suites: {[s.name for s in triton_suites]}")

    # Step B: Hard Check 1b — GPU FP32 Adjointness & Unit Accuracy across all mounted suites
    suite_verifications: dict[str, Any] = {}
    for suite in suites_to_run:
        t0 = time.perf_counter()
        v_rep = verify_suite_gpu_fp32_adjoint_and_unit_accuracy(suite, ref_suite)
        suite_verifications[suite.name] = v_rep
        print(
            f"[PASS] Check 1b ({suite.name} GPU FP32 Adjoint & Unit Accuracy): "
            f"corr_eps_pair={v_rep['gpu_fp32_corr_eps_pair']:.3e}, "
            f"indep_eps_norm={v_rep['gpu_fp32_indep_eps_norm']:.3e}, "
            f"estep_rel_l2={v_rep['unit_estep_rel_l2']:.3e}, "
            f"mstep_rel_l2={v_rep['unit_mstep_gnum_rel_l2']:.3e} "
            f"({time.perf_counter() - t0:.2f}s)"
        )

    # Step C: Hard Check 2 & Full Performance Benchmark across D=128 and D=192
    benchmarks_by_box: dict[str, Any] = {}
    for D in args.boxes:
        print("-" * 84)
        print(f"[Bench] Building asymmetric chiral closed-loop dataset: D={D}, N={args.num_particles}, M={args.num_poses}, SNR={args.snr}")
        ds = build_closed_loop_dataset(D=D, N=args.num_particles, M=args.num_poses, snr=args.snr, device="cuda")
        box_entry: dict[str, Any] = {
            "D": D,
            "H": ds["H"],
            "r_cutoff": ds["r"],
            "N_particles": ds["N"],
            "M_poses": ds["M"],
            "snr": ds["snr"],
            "wiener_tau": ds["tau"],
            "num_omega_freqs": ds["num_omega"],
            "num_c_nonredundant_freqs": ds["num_c"],
            "chiral_asymmetry_l2": ds["chiral_asymmetry_l2"],
            "implementations": {},
        }

        ref_raw_outputs = None
        for suite in suites_to_run:
            # Fewer reps for slow PyTorch chunked baseline so benchmark stays crisp while statistically stable
            s_warmup = 2 if suite.name == "pytorch_ref" else args.warmup
            s_rep = max(4, args.rep // 2) if suite.name == "pytorch_ref" else args.rep
            do_graph = (not args.skip_graph) and suite.name.startswith("triton")

            res, raw = benchmark_suite_on_dataset(
                suite=suite,
                ds=ds,
                ref_outputs=ref_raw_outputs,
                dram_peak_gbps=dram_peak_gbps,
                cache_peak_gbps=cache_peak_gbps,
                warmup=s_warmup,
                rep=s_rep,
                test_graph=do_graph,
            )
            if suite.name == "pytorch_ref":
                ref_raw_outputs = raw
            box_entry["implementations"][suite.name] = res

            e_ms = res["estep"]["avg_ms"]
            m_ms = res["mstep"]["avg_ms"]
            pp_s = res["estep"]["pose_particles_per_sec"]
            sl_s = res["mstep"]["slices_per_sec"]
            fsc0143 = res["fsc_vs_gt"]["fsc_0143_nyquist_frac"]
            fsc05 = res["fsc_vs_gt"]["fsc_05_nyquist_frac"]
            acc = res["pose_accuracy"]["exact_match_rate"] * 100.0
            ang = res["pose_accuracy"]["geodesic_mean_deg"]
            print(
                f"[PASS] D={D} | {suite.name:16s} | "
                f"E-step: {e_ms:8.3f} ms ({pp_s:10.1f} Pose-Part/s, {res['estep']['effective_trilinear_io_pct_dram_peak']:5.1f}% DRAM) | "
                f"M-step: {m_ms:8.3f} ms ({sl_s:8.1f} Slices/s, {res['mstep']['cold_tensor_io_pct_dram_peak']:5.1f}% DRAM) | "
                f"PoseAcc={acc:6.2f}% (θ={ang:.4f}°) | FSC0.5={fsc05:.3f} Nyq, FSC0.143={fsc0143:.3f} Nyq"
            )
            if do_graph and res.get("cuda_hip_graph_replay", {}).get("supported"):
                gr = res["cuda_hip_graph_replay"]
                print(
                    f"       ↳ Graph Replay (E+M iter): eager={gr['eager_em_iter_ms']:.3f} ms -> "
                    f"graph={gr['graph_em_iter_ms']:.3f} ms ({gr['speedup_x']:.3f}x)"
                )

        # Explicitly grab autotune best_config diagnostic if Triton kernels expose .best_config
        if triton_mod is not None:
            best_cfgs = {}
            for attr_name in dir(triton_mod):
                obj = getattr(triton_mod, attr_name)
                bc = getattr(obj, "best_config", None)
                if bc is not None:
                    best_cfgs[attr_name] = {
                        "kwargs": dict(getattr(bc, "kwargs", {})),
                        "num_warps": getattr(bc, "num_warps", None),
                        "num_stages": getattr(bc, "num_stages", None),
                    }
            if best_cfgs:
                box_entry["triton_best_configs"] = best_cfgs

        benchmarks_by_box[f"D_{D}"] = box_entry
        del ds, ref_raw_outputs
        torch.cuda.empty_cache()

    final_payload = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu_tag": gpu_tag,
        "harness_sha256": harness_sha256,
        "spec_sha256": spec_sha256,
        "environment": {
            "os": platform.platform(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "is_hip": is_hip,
            "rocm_hip_version": torch.version.hip,
            "cuda_version": torch.version.cuda,
            "gpu_name": props.name,
            "arch_code": arch_code,
            "torch_projectors_available": tp_mod is not None,
            "measured_dram_peak_gbps": round(dram_peak_gbps, 2),
            "measured_cache_peak_gbps": round(cache_peak_gbps, 2),
        },
        "verification": {
            "check1a_fp64_reference": fp64_report,
            "autotune_cross_platform_audit": autotune_contract_report,
            "check1b_gpu_fp32_suites": suite_verifications,
        },
        "benchmarks": benchmarks_by_box,
    }

    out_json = root_dir / f"benchmark_results_{gpu_tag}.json"
    out_json.write_text(json.dumps(final_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=" * 84)
    print(f"[Referee] ALL CHECKS PASSED. Exported {out_json.name} (Harness SHA-256: {harness_sha256})")
    print("=" * 84)


if __name__ == "__main__":
    main()
