"""Experimental 80S ribosome (EMPIAR-10028) mass-conserving continuity-transport 3DVA benchmark."""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pathlib
import sys
import time

import mrcfile
import numpy as np
import torch
import torch.nn.functional as F

from benchmarks.cryoem import empiar10028_blind_io as io80
from triton_cryoem.ab_initio import evaluate_ctf
from triton_cryoem.autograd import backproject_2d_to_3d, project_3d_to_2d
from triton_cryoem.micelle import AnnularMicelleDeflator

REPO = pathlib.Path(__file__).resolve().parents[2]
DATA = pathlib.Path(os.environ.get("TRITON_CRYOEM_DATA_ROOT", r"F:\triton_cryoem_data"))


D = 128
D0 = 360
APIX_D0 = 1.34
FOV = D0 * APIX_D0  # 482.4 A
APIX = FOV / D      # 3.76875 A/px

# Physical 3DVA resolution & canonical power-of-two optimization controls
RES_A = 12.0        # Standard 80S 40S-ratcheting / head-swivel continuous heterogeneity band
K_MODES = 4         # 2^2 canonical power-of-two continuous heterogeneity rank
LBFGS_ITERS = 32    # 2^5
LBFGS_HISTORY = 16  # 2^4
N_PERM_REPS = 4     # 2^2 exploratory orientation-permutation null replicates

COMPACT_DIR = DATA / "empiar10028_compact"
BLIND_DIR = DATA / "overnight_20261229" / "track1_80s_v3_17884549b4b5e9f7"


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
        raise ValueError(f"Resolution {res_A} A maps to invalid shell r={r} for D={D}")
    return r


def _real_to_half(v: torch.Tensor) -> torch.Tensor:
    return torch.fft.rfftn(torch.fft.fftshift(v, dim=(-3, -2, -1)), dim=(-3, -2, -1))


def _half_to_real(V: torch.Tensor) -> torch.Tensor:
    return torch.fft.fftshift(torch.fft.irfftn(V, s=(D, D, D), dim=(-3, -2, -1)), dim=(-3, -2, -1))


def _crop_rfft3(V360: torch.Tensor, d: int = D) -> torch.Tensor:
    d0 = V360.shape[0]
    h = d // 2
    idx = torch.tensor(list(range(0, h)) + list(range(d0 - h, d0)), dtype=torch.long)
    out = V360[idx][:, idx][:, :, : h + 1].clone()
    out[h, :, :] = 0
    out[:, h, :] = 0
    out[:, :, h] = 0
    return out


def _downsample_360_to_128(arr360: np.ndarray, *, is_mask: bool = False) -> torch.Tensor:
    t = torch.from_numpy(np.array(arr360, dtype=np.float32, copy=True))[None, None]
    out = F.interpolate(t, size=(D, D, D), mode="trilinear", align_corners=False)[0, 0]
    return out.clamp(0.0, 1.0) if is_mask else out


def _bandlimit_real_3d(v: torch.Tensor, r_cut: int) -> torch.Tensor:
    V = _real_to_half(v)
    k3 = (torch.fft.fftfreq(D, device=v.device) * D).round().float()
    kz, ky, kx = torch.meshgrid(k3, k3, torch.arange(D // 2 + 1, device=v.device, dtype=torch.float32), indexing="ij")
    mask = (kz * kz + ky * ky + kx * kx) <= float(r_cut * r_cut)
    return _half_to_real(V * mask)


def _build_self_half_otsu_mask(V_self: torch.Tensor, r_cut: int, device: torch.device) -> tuple[torch.Tensor, dict]:
    """Strictly self-half solvent support from `V_self` at `r_cut` via exact continuous Otsu (1979) + 1-res ball dilation.

    Uses zero external inputs and zero cross-half information:
      1. Low-pass THIS half's own consensus map `V_self` to the declared analysis band `r_cut`.
      2. Compute the exact continuous sort-based Otsu (1979) threshold on `max(v_lp, 0)` (zero bin count).
      3. Morphologically dilate by the exact physical 1-resolution-element Euclidean ball `r <= RES_A / APIX`.
    """
    k3 = (torch.fft.fftfreq(D, device=V_self.device) * D).round().float()
    kz, ky, kx = torch.meshgrid(k3, k3, torch.arange(D // 2 + 1, device=V_self.device, dtype=torch.float32), indexing="ij")
    ball = (kz * kz + ky * ky + kx * kx) <= float(r_cut * r_cut)
    v_lp = _half_to_real(V_self * ball).detach().cpu().numpy().astype(np.float64)

    x_pos = np.maximum(v_lp, 0.0).ravel()
    x_sorted = np.sort(x_pos)
    n_vox = len(x_sorted)
    csum = np.cumsum(x_sorted, dtype=np.float64)
    tot = float(csum[-1])
    if not (math.isfinite(tot) and tot > 0.0):
        raise RuntimeError("Degenerate non-positive self-half consensus density for Otsu mask")
    diff_mask = x_sorted[:-1] < x_sorted[1:]
    if not bool(diff_mask.any()):
        raise RuntimeError("Constant self-half consensus density for Otsu mask")
    idx = np.nonzero(diff_mask)[0]
    w1 = (idx + 1).astype(np.float64)
    w2 = float(n_vox) - w1
    m1 = csum[idx]
    mu1 = m1 / w1
    mu2 = (tot - m1) / w2
    var_b = (w1 / float(n_vox)) * (w2 / float(n_vox)) * (mu1 - mu2) ** 2
    best_k = int(idx[int(np.argmax(var_b))])
    thresh = 0.5 * float(x_sorted[best_k] + x_sorted[best_k + 1])
    m_raw = (v_lp >= thresh).astype(np.float32)

    rad_px = RES_A / APIX
    rr = int(math.ceil(rad_px))
    ax = torch.arange(-rr, rr + 1, dtype=torch.float32)
    gz, gy, gx = torch.meshgrid(ax, ax, ax, indexing="ij")
    kern = ((gz * gz + gy * gy + gx * gx) <= (rad_px * rad_px)).float()[None, None]
    # Exact integer hit-count >= 1 test for binary dilation (small integer kernel volume << 2^24)
    m_dil = (F.conv3d(torch.from_numpy(m_raw)[None, None], kern, padding=rr)[0, 0] > 0.5).float()
    if not bool((m_dil > 0.5).any()):
        raise RuntimeError("Empty self-half Otsu solvent mask")
    return m_dil.to(device), {
        "otsu_thresh": round(thresh, 6),
        "raw_voxel_fraction": round(float(m_raw.mean()), 4),
        "dilated_voxel_fraction": round(float(m_dil.mean().item()), 4),
        "dilation_radius_px": round(rad_px, 4),
    }


def _indep_disk_2d(r_cut: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ky = (torch.fft.fftfreq(D, device=device) * D).round().long()
    kx = torch.arange(D // 2 + 1, device=device, dtype=torch.long)
    yy, xx = torch.meshgrid(ky, kx, indexing="ij")
    r2 = xx.square() + yy.square()
    disk = (r2 > 0) & (r2 <= r_cut * r_cut) & ((xx > 0) | ((xx == 0) & (yy > 0)))
    sh = r2.double().sqrt().round().long()
    return disk, xx, yy, sh


def _recenter_disk_observations(
    obs_disk: torch.Tensor,
    shifts: torch.Tensor,
    kx_al: torch.Tensor,
    ky_al: torch.Tensor,
) -> torch.Tensor:
    ph = (2.0 * math.pi / float(D)) * (
        shifts[:, 0:1].double() * ky_al[None, :].double()
        + shifts[:, 1:2].double() * kx_al[None, :].double()
    )
    rot = torch.polar(torch.ones_like(ph), ph).to(torch.complex64)
    return obs_disk * rot


def _spd_cholesky_solve_and_logdet(
    sys_m: torch.Tensor, rhs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact batched Cholesky solve & logdet in pure functional FP64 (zero rocSOLVER, zero per-chunk host sync).

    Returns (zh, logdet, spd_ok) where `spd_ok` is a 0-D device bool tensor checking strict positivity
    and finiteness of every Cholesky diagonal pivot (checked once at closure exit with no diagonal jitter).
    """
    b_sz, k_dim, k_dim2 = sys_m.shape
    if k_dim != k_dim2 or rhs.shape != (b_sz, k_dim):
        raise ValueError(f"Shape mismatch: sys_m={tuple(sys_m.shape)}, rhs={tuple(rhs.shape)}")
    m64 = sys_m.double()
    r64 = rhs.double()
    spd_ok = torch.ones((), device=sys_m.device, dtype=torch.bool)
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
        piv_ok = torch.isfinite(diag_sq) & (diag_sq > 0.0)
        spd_ok = spd_ok & piv_ok.all()
        # Only guards invalid entries prior to the mandatory fail-closed check; untouched when spd_ok is True
        safe_diag = torch.where(piv_ok, diag_sq, torch.ones_like(diag_sq))
        row_i.append(torch.sqrt(safe_diag))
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
    return zh, logdet, spd_ok


def _project_disk_prectf(
    V: torch.Tensor,
    R: torch.Tensor,
    ctf_w: torch.Tensor,
    disk_idx: torch.Tensor,
    r_cut: int,
) -> torch.Tensor:
    """Project 3D Fourier half-volume via Triton autograd projector with precomputed disk CTF*sqrt(w) and integer disk_idx."""
    proj = project_3d_to_2d(V, R, ctf_params=None, shifts=None, fourier_radius_cutoff=r_cut)
    return proj.flatten(1).index_select(1, disk_idx) * ctf_w


def _fit_marginal_3dva_lbfgs(
    r_tgt: torch.Tensor,
    R: torch.Tensor,
    ctf_w: torch.Tensor,
    disk_idx: torch.Tensor,
    *,
    k_modes: int,
    r_cut: int,
    seed: int,
    spatial_mask: torch.Tensor | None = None,
    transport_rho0: torch.Tensor | None = None,
    max_iter: int = LBFGS_ITERS,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Strictly blind full-batch L-BFGS optimization of exact Gaussian Marginal NLL (tau = 1.0).

    Uses precomputed `ctf_w = evaluate_ctf(C, coords_disk, D) * sqrt_w` (passing `ctf_params=None`
    to `project_3d_to_2d`) and deferred end-of-closure SPD checks (zero per-chunk host syncs).
    When `transport_rho0` is provided, optimizes smooth 3D velocity fields `u_k` bandlimited to
    `r_u = r_cut // 2` via exact Operator-III periodic spectral divergence `-div(rho_0 * u_k)`
    (zero net mass change, `V_k(0) == 0` identically).
    """
    device = r_tgt.device
    N = int(r_tgt.shape[0])
    eye_k = torch.eye(k_modes, device=device, dtype=torch.float32)

    # Precompute 3D Fourier ball masks & spectral divergence multipliers once on GPU
    k3 = (torch.fft.fftfreq(D, device=device) * D).round().float()
    k3_nz = k3.clone()
    k3_nz[D // 2] = 0.0
    kx3 = torch.arange(D // 2 + 1, device=device, dtype=torch.float32)
    kx3_nz = kx3.clone()
    kx3_nz[D // 2] = 0.0
    kz_g, ky_g, kx_g = torch.meshgrid(k3, k3, kx3, indexing="ij")
    r2_3d = kz_g * kz_g + ky_g * ky_g + kx_g * kx_g
    ball_d = (r2_3d <= float(r_cut * r_cut)).to(torch.float32)

    if transport_rho0 is not None:
        r_u = r_cut // 2
        if r_u < 1:
            raise ValueError(f"Invalid velocity half-bandwidth r_u={r_u} from r_cut={r_cut}")
        ball_u = (r2_3d <= float(r_u * r_u)).to(torch.float32)
        scale_div = 2.0 * math.pi / float(D)
        # Pure-imaginary derivative multipliers matching math_tools_nextgen.py (Nyquist zeroed)
        ik_z = torch.complex(torch.zeros_like(k3_nz), scale_div * k3_nz)[:, None, None]
        ik_y = torch.complex(torch.zeros_like(k3_nz), scale_div * k3_nz)[None, :, None]
        ik_x = torch.complex(torch.zeros_like(kx3_nz), scale_div * kx3_nz)[None, None, :]

        def _param_to_half(p_k: torch.Tensor) -> torch.Tensor:
            # p_k: [3, D, D, D] velocity field -> smooth at r_u -> flux rho_0 * u -> -div(flux) in rFFT half-space
            u_sm = _half_to_real(_real_to_half(p_k) * ball_u[None])
            flux = transport_rho0[None] * u_sm
            f_hat = _real_to_half(flux)
            return -(ik_z * f_hat[0] + ik_y * f_hat[1] + ik_x * f_hat[2]) * ball_d

        param_shape = (3, D, D, D)
    else:
        def _param_to_half(p_k: torch.Tensor) -> torch.Tensor:
            u_in = (p_k * spatial_mask) if spatial_mask is not None else p_k
            return _real_to_half(u_in) * ball_d

        param_shape = (D, D, D)

    g = torch.Generator().manual_seed(seed)
    p_raw = torch.stack([torch.randn(param_shape, generator=g).to(device) for _ in range(k_modes)], dim=0)
    with torch.no_grad():
        n_pr = min(256, N)
        s_probe = _project_disk_prectf(_param_to_half(p_raw[0]), R[:n_pr], ctf_w[:n_pr], disk_idx, r_cut)
        s_rms = float(torch.sqrt(s_probe.abs().square().sum(dim=-1).mean()).item())
        if not (math.isfinite(s_rms) and s_rms > 0.0):
            raise RuntimeError("Degenerate unit-whitened initialization probe")
        p_init = p_raw / s_rms
        r_const = 0.5 * float(r_tgt.abs().square().sum(dim=-1).mean().item())
    del s_probe, p_raw

    chunk_sz = 4096  # 2^12 canonical memory chunking (~6-7 GiB peak on 16 GiB RX 9070 XT)

    def _eval_nll_and_z(P_eval: torch.Tensor) -> tuple[float, torch.Tensor]:
        with torch.no_grad():
            V_m = [_param_to_half(P_eval[mi]) for mi in range(k_modes)]
            z_out = torch.empty((N, k_modes), device=device, dtype=torch.float32)
            var_nll = torch.zeros((), device=device, dtype=torch.float64)
            all_ok = torch.ones((), device=device, dtype=torch.bool)
            for i0 in range(0, N, chunk_sz):
                i1 = min(N, i0 + chunk_sz)
                Rb, cwb, rb = R[i0:i1], ctf_w[i0:i1], r_tgt[i0:i1]
                S_st = torch.stack([_project_disk_prectf(Vm, Rb, cwb, disk_idx, r_cut) for Vm in V_m], dim=-1)
                gram = torch.einsum("njk,njl->nkl", S_st.real, S_st.real) + torch.einsum("njk,njl->nkl", S_st.imag, S_st.imag)
                rhs = torch.einsum("njk,nj->nk", S_st.real, rb.real) + torch.einsum("njk,nj->nk", S_st.imag, rb.imag)
                zh, logdet, ok_b = _spd_cholesky_solve_and_logdet(gram + eye_k[None], rhs)
                all_ok = all_ok & ok_b
                var_nll = var_nll + 0.5 * (-(rhs.double() * zh.double()).sum(dim=-1) + logdet.double()).sum() / float(N)
                z_out[i0:i1] = zh
            if not bool(all_ok.item()):
                raise RuntimeError("Cholesky SPD check failed during NLL evaluation")
            return r_const + float(var_nll.item()), z_out

    init_nll, _ = _eval_nll_and_z(p_init)
    P_opt = p_init.detach().clone().requires_grad_(True)
    opt = torch.optim.LBFGS([P_opt], lr=1.0, max_iter=max_iter, history_size=LBFGS_HISTORY, line_search_fn="strong_wolfe")
    evals = [0]
    _sync()
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    def closure():
        opt.zero_grad()
        evals[0] += 1
        V_modes = [_param_to_half(P_opt[mi]) for mi in range(k_modes)]
        tot_var = torch.zeros((), device=device, dtype=torch.float32)
        all_ok = torch.ones((), device=device, dtype=torch.bool)
        for i0 in range(0, N, chunk_sz):
            i1 = min(N, i0 + chunk_sz)
            Rb, cwb, rb = R[i0:i1], ctf_w[i0:i1], r_tgt[i0:i1]
            S_st = torch.stack([_project_disk_prectf(Vm, Rb, cwb, disk_idx, r_cut) for Vm in V_modes], dim=-1)
            gram = torch.einsum("njk,njl->nkl", S_st.real, S_st.real) + torch.einsum("njk,njl->nkl", S_st.imag, S_st.imag)
            rhs = torch.einsum("njk,nj->nk", S_st.real, rb.real) + torch.einsum("njk,nj->nk", S_st.imag, rb.imag)
            zh, logdet, ok_b = _spd_cholesky_solve_and_logdet(gram + eye_k[None], rhs)
            all_ok = all_ok & ok_b
            nll_b = 0.5 * (-(rhs * zh).sum(dim=-1) + logdet).sum() / float(N)
            tot_var = tot_var + nll_b.detach()
            nll_b.backward(retain_graph=(i1 < N))
        if not bool(all_ok.item()):
            raise RuntimeError("Cholesky SPD check failed during L-BFGS closure")
        return tot_var

    opt.step(closure)
    _sync()
    wall_s = round(time.perf_counter() - t0, 3)
    peak_mib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)

    with torch.no_grad():
        U_eff = torch.stack([_half_to_real(_param_to_half(P_opt[mi].detach())) for mi in range(k_modes)], dim=0)
    # Evaluate final NLL & posterior means on P_opt.detach() through the exact same _param_to_half as closure()
    final_nll, z_final = _eval_nll_and_z(P_opt.detach())
    return U_eff, z_final, {
        "wall_s": wall_s,
        "peak_alloc_mib": peak_mib,
        "closure_evals": evals[0],
        "init_nll": round(init_nll, 4),
        "final_nll": round(final_nll, 4),
    }


def _save_mrc(path: pathlib.Path, vol: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with mrcfile.new(str(path), overwrite=True) as m:
        m.set_data(vol.detach().cpu().float().numpy())
        m.voxel_size = (APIX, APIX, APIX)
        m.update_header_stats()


def _save_modes_preview(v_avg: torch.Tensor, u_aligned: torch.Tensor, out_png: pathlib.Path, sv_vals: list[float]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    va = v_avg.detach().cpu().numpy()
    um = u_aligned.detach().cpu().numpy()
    mid = D // 2
    k_m = um.shape[0]
    fig, axes = plt.subplots(k_m + 1, 3, figsize=(9.5, 3.0 * (k_m + 1)))
    titles = ["XY (z=mid)", "XZ (y=mid)", "YZ (x=mid)"]
    for j, sl in enumerate([va[mid, :, :], va[:, mid, :], va[:, :, mid]]):
        axes[0, j].imshow(sl, cmap="gray", origin="lower")
        axes[0, j].set_title(f"Consensus 80S {titles[j]}", fontsize=9)
        axes[0, j].axis("off")
    for k in range(k_m):
        mk = um[k]
        vmax = float(np.percentile(np.abs(mk), 99.5)) or 1.0
        for j, sl in enumerate([mk[mid, :, :], mk[:, mid, :], mk[:, :, mid]]):
            axes[k + 1, j].imshow(sl, cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower")
            axes[k + 1, j].set_title(f"Mode {k + 1} (split-half SV={sv_vals[k]:.3f}) {titles[j]}", fontsize=9)
            axes[k + 1, j].axis("off")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DATA / "overnight_20261229" / "track2_80s_real_3dva"))
    ap.add_argument("--scale-proj", action="store_true", help="Project out closed-form per-particle consensus contrast scale alpha_i strictly within each half")
    ap.add_argument("--self-mask", action="store_true", help="Constrain modes to strictly self-half Otsu + 1-res-element dilated support M_h")
    ap.add_argument("--transport", action="store_true", help="Operator-III conserved-density transport -div(rho_{0,h} * u_k) with r_u = r_cut // 2")
    args = ap.parse_args()
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    r_cut = _res_to_shell_floor(RES_A)
    use_self_mask = bool(args.self_mask or args.transport)
    print(
        f"=== EMPIAR-10028 80S Ribosome Real 3DVA (K={K_MODES}, {RES_A} A / r={r_cut}, "
        f"scale_proj={args.scale_proj}, self_mask={use_self_mask}, transport={args.transport}, precomputed CTF) ===",
        flush=True,
    )
    print(f"Device: {torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'}", flush=True)

    st1 = io80.Stream(COMPACT_DIR, BLIND_DIR, 0)
    st2 = io80.Stream(COMPACT_DIR, BLIND_DIR, 1)
    pol1 = torch.load(BLIND_DIR / "polished_half1.pt", map_location="cpu", weights_only=False)
    pol2 = torch.load(BLIND_DIR / "polished_half2.pt", map_location="cpu", weights_only=False)
    if not (st1.row_ids.equal(pol1["ids"]) and st2.row_ids.equal(pol2["ids"])):
        raise RuntimeError("Compact stream row_ids mismatch with polished half checkpoints")
    if set(pol1["ids"].tolist()).intersection(pol2["ids"].tolist()):
        raise RuntimeError("Half-1 and Half-2 particle IDs overlap")

    disk, xx, yy, sh = _indep_disk_2d(r_cut, device)
    disk_idx = disk.flatten().nonzero(as_tuple=True)[0].contiguous()
    kx_al, ky_al = xx[disk].contiguous(), yy[disk].contiguous()
    coords_disk = torch.stack((kx_al.float(), ky_al.float()), dim=-1).contiguous()
    sh_al = sh[disk]
    J = int(disk.sum().item())

    k3_g = (torch.fft.fftfreq(D, device=device) * D).round().float()
    kz_g, ky_g, kx_g = torch.meshgrid(k3_g, k3_g, torch.arange(D // 2 + 1, device=device, dtype=torch.float32), indexing="ij")
    ball_rcut_3d = ((kz_g * kz_g + ky_g * ky_g + kx_g * kx_g) <= float(r_cut * r_cut)).to(torch.float32)

    def _prep_half(st: io80.Stream, pol: dict) -> dict:
        N = st.N
        V_self = _crop_rfft3(pol["V"], D).to(device)
        R = pol["R"].float().to(device).contiguous()
        S = (pol["S"].float() * (D / D0)).to(device).contiguous()
        C = pol["C"].clone().float().to(device).contiguous()
        C[:, 6] *= D0 / D

        # Precompute disk CTF once using existing repo evaluate_ctf (eliminates redundant _ctf_grid_2d builds)
        ctf_disk = torch.empty((N, J), dtype=torch.float32, device=device)
        with torch.no_grad():
            for i0 in range(0, N, 4096):
                i1 = min(N, i0 + 4096)
                ctf_disk[i0:i1] = evaluate_ctf(C[i0:i1], coords_disk, D).to(torch.float32)

        self_mask_t: torch.Tensor | None = None
        self_mask_diag: dict | None = None
        transport_rho0: torch.Tensor | None = None
        if use_self_mask:
            self_mask_t, self_mask_diag = _build_self_half_otsu_mask(V_self, r_cut, device)
        if args.transport:
            assert self_mask_t is not None
            transport_rho0 = (_half_to_real(V_self * ball_rcut_3d).clamp_min(0.0) * self_mask_t).contiguous()
            if not bool((transport_rho0 > 0.0).any()):
                raise RuntimeError("Empty self-half non-negative consensus density for transport mode")

        k = st.count_for_radius(D // 2 - 2)
        x = st.tbl["kx"][:k].long()
        y = st.tbl["ky"][:k].long()
        idx_flat = ((y % D) * (D // 2 + 1) + x).to(device)
        pos = torch.where((x == 0) & (y > 0))[0]
        neg_idx = (((-y[pos]) % D) * (D // 2 + 1)).to(device)
        pos = pos.to(device)

        def _read_obs_and_base(i0: int, i1: int) -> tuple[torch.Tensor, torch.Tensor]:
            b = st.read_compact_batch(i0, i1, k, device)
            tmp = torch.zeros((i1 - i0, D * (D // 2 + 1)), dtype=torch.complex64, device=device)
            tmp.index_copy_(1, idx_flat, b)
            tmp.index_copy_(1, neg_idx, b.index_select(1, pos).conj_physical())
            tmp[:, 0] = 0
            obs_b = tmp.index_select(1, disk_idx)
            obs_b_c = _recenter_disk_observations(obs_b, S[i0:i1], kx_al, ky_al)
            base_b = _project_disk_prectf(V_self, R[i0:i1], ctf_disk[i0:i1], disk_idx, r_cut)
            return obs_b_c, base_b

        res_disk = torch.empty((N, J), dtype=torch.complex64, device=device)
        var_acc_0 = torch.zeros((D,), device=device, dtype=torch.float64)
        cnt_acc_0 = torch.zeros((D,), device=device, dtype=torch.float64)
        with torch.no_grad():
            for i0 in range(0, N, 2048):
                i1 = min(N, i0 + 2048)
                obs_b_c, base_b = _read_obs_and_base(i0, i1)
                d_b = obs_b_c - base_b
                if not args.scale_proj:
                    res_disk[i0:i1] = d_b
                d2 = d_b.to(torch.complex128).abs().square()
                var_acc_0.scatter_add_(0, sh_al, d2.sum(dim=0))
                cnt_acc_0.scatter_add_(0, sh_al, torch.full((J,), 2.0 * (i1 - i0), dtype=torch.float64, device=device))
            valid0 = cnt_acc_0 > 0
            var_sh_0 = torch.full((D,), float("nan"), dtype=torch.float64, device=device)
            var_sh_0[valid0] = var_acc_0[valid0] / cnt_acc_0[valid0]
            if not (torch.isfinite(var_sh_0[valid0]).all() and (var_sh_0[valid0] > 0).all()):
                raise RuntimeError("Invalid pass-1 effective residual shell variance")

            scale_diag: dict | None = None
            if args.scale_proj:
                # Pass 2: closed-form real-scalar OLS per-particle scale projection alpha_i under fixed
                # working precision W0 = diag(1 / var_sh_0), followed by fixed working shell whitening
                # (1 real DOF removed out of 2*J = 5,024 real components per particle at r_cut=40).
                w0_j = 1.0 / var_sh_0[sh_al]
                alphas = torch.empty((N,), dtype=torch.float64, device=device)
                var_acc = torch.zeros((D,), device=device, dtype=torch.float64)
                cnt_acc = torch.zeros((D,), device=device, dtype=torch.float64)
                e_before = 0.0
                e_after = 0.0
                for i0 in range(0, N, 2048):
                    i1 = min(N, i0 + 2048)
                    obs_b_c, base_b = _read_obs_and_base(i0, i1)
                    obs_64 = obs_b_c.to(torch.complex128)
                    base_64 = base_b.to(torch.complex128)
                    num_i = (w0_j[None, :] * (base_64.conj() * obs_64).real).sum(dim=-1)
                    den_i = (w0_j[None, :] * (base_64.real.square() + base_64.imag.square())).sum(dim=-1)
                    if not bool((torch.isfinite(den_i) & (den_i > 0.0) & torch.isfinite(num_i)).all()):
                        raise RuntimeError("Degenerate consensus projection energy in per-particle scale projection")
                    alpha_b = num_i / den_i
                    alphas[i0:i1] = alpha_b
                    d_raw = obs_64 - base_64
                    d_proj = obs_64 - alpha_b[:, None] * base_64
                    e_before += float((w0_j[None, :] * (d_raw.real.square() + d_raw.imag.square())).sum().item())
                    e_after += float((w0_j[None, :] * (d_proj.real.square() + d_proj.imag.square())).sum().item())
                    res_disk[i0:i1] = d_proj.to(torch.complex64)
                    d2 = d_proj.real.square() + d_proj.imag.square()
                    var_acc.scatter_add_(0, sh_al, d2.sum(dim=0))
                    cnt_acc.scatter_add_(0, sh_al, torch.full((J,), 2.0 * (i1 - i0), dtype=torch.float64, device=device))
                valid = cnt_acc > 0
                var_sh = torch.full((D,), float("nan"), dtype=torch.float64, device=device)
                var_sh[valid] = var_acc[valid] / cnt_acc[valid]
                if not (torch.isfinite(var_sh[valid]).all() and (var_sh[valid] > 0).all()):
                    raise RuntimeError("Invalid pass-2 scale-projected residual shell variance")
                a_cpu = alphas.detach().cpu().numpy()
                scale_diag = {
                    "alpha_median": round(float(np.median(a_cpu)), 4),
                    "alpha_iqr": [round(float(np.percentile(a_cpu, 25)), 4), round(float(np.percentile(a_cpu, 75)), 4)],
                    "alpha_nonpos_count": int((a_cpu <= 0.0).sum()),
                    "whitened_residual_energy_removed_frac": round(1.0 - e_after / e_before, 5) if e_before > 0.0 else 0.0,
                }
            else:
                var_sh = var_sh_0

            sqrt_w = var_sh.float()[sh_al].reciprocal().sqrt()
            ctf_w = (ctf_disk * sqrt_w[None, :]).contiguous()
            r_white = (res_disk * sqrt_w[None, :]).contiguous()
        return dict(
            V_self=V_self, R=R, ctf_w=ctf_w, r_white=r_white,
            self_mask=self_mask_t, self_mask_diag=self_mask_diag,
            transport_rho0=transport_rho0, scale_diag=scale_diag,
        )

    t_all = time.perf_counter()
    h1 = _prep_half(st1, pol1)
    h2 = _prep_half(st2, pol2)

    U1, z1, stats_h1 = _fit_marginal_3dva_lbfgs(
        h1["r_white"], h1["R"], h1["ctf_w"], disk_idx,
        k_modes=K_MODES, r_cut=r_cut, seed=100281,
        spatial_mask=h1["self_mask"] if not args.transport else None,
        transport_rho0=h1["transport_rho0"],
    )
    U2, z2, stats_h2 = _fit_marginal_3dva_lbfgs(
        h2["r_white"], h2["R"], h2["ctf_w"], disk_idx,
        k_modes=K_MODES, r_cut=r_cut, seed=100282,
        spatial_mask=h2["self_mask"] if not args.transport else None,
        transport_rho0=h2["transport_rho0"],
    )

    # Save raw independent split-half mode volumes BEFORE opening evaluation mask
    for k in range(K_MODES):
        _save_mrc(out_dir / f"mode_h1_k{k + 1}.mrc", U1[k])
        _save_mrc(out_dir / f"mode_h2_k{k + 1}.mrc", U2[k])

    # Orientation-permutation null control on Half-2 (identical stack, residuals, ctf_w, and parameterization)
    null_U2s = []
    for rep_i in range(N_PERM_REPS):
        perm = torch.randperm(len(h2["R"]), generator=torch.Generator(device=device).manual_seed(1002890 + rep_i), device=device)
        U2n, _, _ = _fit_marginal_3dva_lbfgs(
            h2["r_white"], h2["R"][perm], h2["ctf_w"], disk_idx,
            k_modes=K_MODES, r_cut=r_cut, seed=100282,
            spatial_mask=h2["self_mask"] if not args.transport else None,
            transport_rho0=h2["transport_rho0"],
        )
        null_U2s.append(U2n)

    # --- Strictly Post-Fit Evaluation (blind half-map consensus mask opened ONLY here) ---
    with mrcfile.open(str(BLIND_DIR / "postprocess" / "mask.mrc"), permissive=True) as m:
        mask_128 = _downsample_360_to_128(m.data, is_mask=True).to(device)
    mask_bin = mask_128 >= 0.5
    mask_f = mask_bin.float()
    out_f = (~mask_bin).float()
    v_in = float(mask_f.sum().item())
    v_out = float(out_f.sum().item())

    def _orthonormal_basis_svd(U: torch.Tensor, region: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Return rank-validated thin SVD (Q_r, S_r, V_r, rank) of U[:, region].T in FP64 without arbitrary completion."""
        A = U[:, region].T.detach().cpu().double()
        if not torch.isfinite(A).all():
            raise RuntimeError("Non-finite variability mode matrix")
        u_s, s_s, vh_s = torch.linalg.svd(A, full_matrices=False)
        if len(s_s) == 0 or float(s_s[0].item()) <= 0.0:
            r = 0
        else:
            tol = float(max(A.shape)) * float(torch.finfo(A.dtype).eps) * float(s_s[0].item())
            r = int((s_s > tol).sum().item())
        return u_s[:, :r], s_s[:r], vh_s[:r, :].T, r

    def _subspace_sv(Ua: torch.Tensor, Ub: torch.Tensor, region: torch.Tensor) -> tuple[list[float], int, int]:
        Qa, _, _, ra = _orthonormal_basis_svd(Ua, region)
        Qb, _, _, rb = _orthonormal_basis_svd(Ub, region)
        k_tot = int(Ua.shape[0])
        if ra == 0 or rb == 0:
            return [0.0] * k_tot, ra, rb
        pcs = torch.linalg.svdvals(Qa.T @ Qb).clamp(0.0, 1.0).tolist()
        pcs_pad = [round(float(x), 4) for x in pcs] + [0.0] * (k_tot - len(pcs))
        return pcs_pad, ra, rb

    # Rank-validated canonical subspace principal cosines (inside blind ribosome mask AND whole box)
    sv_mask, r1_mask, r2_mask = _subspace_sv(U1, U2, mask_bin)
    sv_full, r1_full, r2_full = _subspace_sv(U1, U2, torch.ones_like(mask_bin))
    null_res = [_subspace_sv(U1, Un, mask_bin) for Un in null_U2s]
    null_sv_mask = [x[0] for x in null_res]
    null_ranks = [x[2] for x in null_res]
    null_sv_mean = [round(float(np.mean([r[k] for r in null_sv_mask])), 4) for k in range(K_MODES)]

    # Mode energy fraction inside blind evaluation mask vs outside solvent (see mode_localization_is_unmasked_spontaneous)
    e_in_1 = float((U1.square() * mask_f[None]).sum().item())
    e_out_1 = float((U1.square() * out_f[None]).sum().item())
    e_in_2 = float((U2.square() * mask_f[None]).sum().item())
    e_out_2 = float((U2.square() * out_f[None]).sum().item())
    if not (e_in_1 + e_out_1 > 0.0 and e_in_2 + e_out_2 > 0.0 and e_out_1 > 0.0 and e_out_2 > 0.0):
        raise RuntimeError("Degenerate mode energy for localization ratio")
    dens_ratio = [
        round((e_in_1 / v_in) / (e_out_1 / v_out), 3),
        round((e_in_2 / v_in) / (e_out_2 / v_out), 3),
    ]
    frac_in_mask = [round(e_in_1 / (e_in_1 + e_out_1), 4), round(e_in_2 / (e_in_2 + e_out_2), 4)]

    # Half-1 canonical principal-direction transformation ordered by split-half principal cosine:
    # A1_r = Q1 @ diag(S1) @ V1.T is the retained numerical-rank thin SVD of U1[:, mask_bin].T.
    # Computing w_rot = V1 @ diag(S1)^{-1} @ P and U1_can_64 = einsum(w_rot, U1_64) in FP64 preserves
    # unit masked L2 norm (A1 @ w_rot == Q1 @ P to FP64 precision) without premature FP32 cancellation;
    # inversely transforming posterior means via z1_proj_64 = Z1 @ V1 @ diag(S1) @ P preserves the
    # retained-subspace perturbation (A1 @ w_rot) @ z1_proj_64.T == A1_r @ Z1.T (exact whenever
    # discarded singular values are zero). Cast to MRC mode-2 float32 occurs only at file serialization.
    Q1, S1, V1, r1_m = _orthonormal_basis_svd(U1, mask_bin)
    Q2, _, _, r2_m = _orthonormal_basis_svd(U2, mask_bin)
    if r1_m == 0:
        raise RuntimeError("Half-1 fitted variability modes collapsed to numerical rank 0 inside mask")
    if r2_m > 0:
        u_svd, _, _ = torch.linalg.svd(Q1.T @ Q2, full_matrices=True)
    else:
        u_svd = torch.eye(r1_m, dtype=torch.float64)
    w_rot = V1 @ (u_svd / S1[:, None])  # [K, r1_m], FP64
    U1_can_64 = torch.einsum("kl,kxyz->lxyz", w_rot, U1.detach().cpu().double())
    z1_proj_64 = ((z1.detach().cpu().double() @ V1) * S1[None, :]) @ u_svd  # [N, r1_m], FP64
    z1_std_64 = z1_proj_64.std(dim=0)

    V_avg = 0.5 * (h1["V_self"] + h2["V_self"])
    v_avg_64 = _half_to_real(V_avg).detach().cpu().double()
    v_avg_12A_64 = _half_to_real(V_avg * ball_rcut_3d).detach().cpu().double()
    mask_cpu = mask_bin.detach().cpu()
    v12_m = v_avg_12A_64[mask_cpu]
    v12_norm = float(v12_m.norm().item())
    if not (math.isfinite(v12_norm) and v12_norm > 0.0):
        raise RuntimeError("Degenerate consensus 12 A density inside evaluation mask")
    v12_unit = v12_m / v12_norm

    # Post-fit se(3) rigid-transport tangent diagnostic reusing triton_cryoem.math_tools_nextgen
    tau_se3, _ = rigid_transport_tangents(np.maximum(v_avg_12A_64.numpy(), 0.0), spacing=1.0, method="rfft")
    tau_m = tau_se3[mask_cpu.numpy().ravel()]
    u_se3, s_se3, _ = np.linalg.svd(tau_m, full_matrices=False)
    tol_se3 = float(max(tau_m.shape)) * float(np.finfo(np.float64).eps) * float(s_se3[0]) if len(s_se3) and s_se3[0] > 0 else 0.0
    q_se3 = u_se3[:, s_se3 > tol_se3]

    cos_v12 = []
    se3_r2 = []
    mode_net_mass_rel = []
    for k in range(r1_m):
        uk = U1_can_64[k][mask_cpu]
        uk_n = float(uk.norm().item())
        cos_v12.append(round(float((uk * v12_unit).sum().item()) / uk_n, 4) if uk_n > 0.0 else 0.0)
        uk_np = (uk.numpy() / uk_n) if uk_n > 0.0 else np.zeros_like(uk.numpy())
        se3_r2.append(round(float(np.sum((q_se3.T @ uk_np) ** 2)), 4) if q_se3.shape[1] > 0 else 0.0)
        full_l1 = float(U1_can_64[k].abs().sum().item())
        mode_net_mass_rel.append(round(float(abs(U1_can_64[k].sum().item()) / full_l1), 6) if full_l1 > 0.0 else 0.0)

    self_mask_eval_diag: dict | None = None
    if use_self_mask and (h1["self_mask"] is not None) and (h2["self_mask"] is not None):
        m1_b = h1["self_mask"] > 0.5
        m2_b = h2["self_mask"] > 0.5
        self_mask_eval_diag = {
            "h1": h1["self_mask_diag"],
            "h2": h2["self_mask_diag"],
            "iou_h1_h2": round(float((m1_b & m2_b).sum().item()) / float((m1_b | m2_b).sum().item()), 4),
            "iou_vs_eval_mask": [
                round(float((m1_b & mask_bin).sum().item()) / float((m1_b | mask_bin).sum().item()), 4),
                round(float((m2_b & mask_bin).sum().item()) / float((m2_b | mask_bin).sum().item()), 4),
            ],
        }

    _save_mrc(out_dir / "consensus_80s_128.mrc", v_avg_64)
    for k in range(r1_m):
        _save_mrc(out_dir / f"canonical_mode_{k + 1}.mrc", U1_can_64[k])
        _save_mrc(out_dir / f"traversal_mode_{k + 1}_minus2s.mrc", v_avg_64 - 2.0 * z1_std_64[k] * U1_can_64[k])
        _save_mrc(out_dir / f"traversal_mode_{k + 1}_plus2s.mrc", v_avg_64 + 2.0 * z1_std_64[k] * U1_can_64[k])
    _save_modes_preview(v_avg_64, U1_can_64, out_dir / "80s_3dva_modes_preview.png", sv_mask[:r1_m])

    summary = {
        "dataset": "EMPIAR-10028 (80S Ribosome, blind Track 1B poses)",
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "n_half1": int(st1.N),
        "n_half2": int(st2.N),
        "res_A": RES_A,
        "r_cut": r_cut,
        "k_modes": K_MODES,
        "exact_marginal_nll_tau": 1.0,
        "micelle_deflation": False,
        "per_particle_scale_proj": bool(args.scale_proj),
        "self_half_otsu_mask": use_self_mask,
        "conserved_transport_mode": bool(args.transport),
        "transport_velocity_r_u": (r_cut // 2) if args.transport else None,
        "precomputed_disk_ctf": True,
        "scale_proj_diag": {"h1": h1["scale_diag"], "h2": h2["scale_diag"]} if args.scale_proj else None,
        "self_mask_diag": self_mask_eval_diag,
        "stats_h1": stats_h1,
        "stats_h2": stats_h2,
        "mask_voxel_fraction": round(v_in / (v_in + v_out), 4),
        "energy_frac_in_eval_mask": frac_in_mask,
        "energy_density_ratio_in_over_out_eval_mask": dens_ratio,
        "mode_localization_is_unmasked_spontaneous": not use_self_mask,
        "canonical_mode_cosine_with_consensus_12A": cos_v12,
        "canonical_mode_se3_rigid_r2": se3_r2,
        "canonical_mode_rel_net_mass": mode_net_mass_rel,
        "numerical_rank_mask_h1_h2": [r1_mask, r2_mask],
        "numerical_rank_fullbox_h1_h2": [r1_full, r2_full],
        "perm_null_4reps_mask_ranks": null_ranks,
        "split_half_mask_sv": sv_mask,
        "split_half_fullbox_sv": sv_full,
        "perm_null_4reps_mask_sv": null_sv_mask,
        "perm_null_mask_sv_mean": null_sv_mean,
        "z1_post_mean_canonical_std": [round(float(x), 4) for x in z1_std_64.tolist()],
        "total_wall_s": round(time.perf_counter() - t_all, 2),
    }
    (out_dir / "80s_real_3dva_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"  [80S Real 3DVA] split_half_mask_sv={sv_mask} vs perm_null_mean={null_sv_mean} | fullbox_sv={sv_full}", flush=True)
    print(f"  [80S Diagnostics] cos(V_12A)={cos_v12} | se3_R2={se3_r2} | rel_net_mass={mode_net_mass_rel}", flush=True)
    print(f"  [80S Timing] H1={stats_h1['wall_s']}s ({stats_h1['peak_alloc_mib']} MiB), H2={stats_h2['wall_s']}s ({stats_h2['peak_alloc_mib']} MiB), total={summary['total_wall_s']}s", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
