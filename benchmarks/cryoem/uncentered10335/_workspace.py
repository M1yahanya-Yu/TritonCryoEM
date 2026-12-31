"""Workspace preparation, seeded Phase-1 execution, and 6.0 A 6J6K evaluation helpers
for raw uncentered EMPIAR-10335 (52 kDa streptavidin)."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import time
import traceback
from typing import Callable

import mrcfile
import numpy as np
import torch

from benchmarks.cryoem import pf10335_inputs as pf
from triton_cryoem import harmonic_stage0 as h4_mod, stage0_marginal_center as s4_mod
from triton_cryoem._polar_stage0_primitives import _clear
from triton_cryoem.stage0_marginal_center import run_universal_stage0_v4_half
from triton_cryoem.symmetry import detect_symmetry_from_c1

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
DATA_ROOT = pathlib.Path(os.environ.get("TRITON_CRYOEM_DATA_ROOT", r"F:\triton_cryoem_data"))
BLIND_DIR = DATA_ROOT / "empiar_10335_blind" / "blind"
PDB_6J6K = DATA_ROOT / "empiar_10335_blind" / "reference" / "6J6K.pdb"

D = 128
PIXEL = 1.072
FOV = D * PIXEL
R_6A = FOV / 6.0
ATOM_COVALENT_SIGMA_A = 1.5
REG_NULL_REPS = 199
ALPHA_SIGNIFICANCE = 0.05
SEEDS_20 = tuple(10335001 + i for i in range(20))
ARMS: tuple[tuple[str, float | None], ...] = (
    ("stage0_v4_size_free", None),
    ("stage0_v4_size_informed_52kda", 52.0),
)


def _atomic_write_json(path: pathlib.Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _protocol_fingerprint() -> str:
    """Compute SHA-256 fingerprint over the Stage 0 marginal-likelihood and Phase-1 runner modules."""
    h = hashlib.sha256()
    for mod_path in (
        pathlib.Path(__file__).resolve(),
        pathlib.Path(h4_mod.__file__).resolve(),
        pathlib.Path(s4_mod.__file__).resolve(),
        pathlib.Path(__file__).resolve().with_name("_run_p1_seeded.py"),
    ):
        h.update(mod_path.name.encode("utf-8") + b"\0" + mod_path.read_bytes() + b"\0")
    return h.hexdigest()[:16]


def _super_fibonacci_so3(n: int, device: torch.device) -> torch.Tensor:
    """Deterministic uniform Super-Fibonacci SO(3) rotation matrices [n, 3, 3] (Alexa, CVPR 2022)."""
    phi = math.sqrt(2.0)
    psi = 1.533751168755204288118041
    s = np.arange(n, dtype=np.float64) + 0.5
    t = s / float(n)
    d = 2.0 * math.pi * s
    r = np.sqrt(t)
    R = np.sqrt(1.0 - t)
    alpha = d / phi
    beta = d / psi
    q = np.stack([r * np.sin(alpha), r * np.cos(alpha), R * np.sin(beta), R * np.cos(beta)], axis=-1)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    mats = np.empty((n, 3, 3), dtype=np.float32)
    mats[:, 0, 0] = 1 - 2 * (y * y + z * z)
    mats[:, 0, 1] = 2 * (x * y - z * w)
    mats[:, 0, 2] = 2 * (x * z + y * w)
    mats[:, 1, 0] = 2 * (x * y + z * w)
    mats[:, 1, 1] = 1 - 2 * (x * x + z * z)
    mats[:, 1, 2] = 2 * (y * z - x * w)
    mats[:, 2, 0] = 2 * (x * z - y * w)
    mats[:, 2, 1] = 2 * (y * z + x * w)
    mats[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return torch.from_numpy(mats).to(device)


@torch.no_grad()
def _median_geodesic_nn_deg(R_coarse: torch.Tensor) -> float:
    """Exact median geodesic nearest-neighbor angle (degrees) of SO(3) lattice `R_coarse` (R2-P0-13)."""
    Rd = R_coarse.double()
    tr = torch.einsum("aij,bij->ab", Rd, Rd)
    cos_ang = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0)
    ang = torch.acos(cos_ang)
    ang.fill_diagonal_(math.inf)
    nn_rad = ang.min(dim=1).values
    return float(math.degrees(float(nn_rad.median().item())))


def _calibrate_curves(obs_np: np.ndarray, ctf_np: np.ndarray) -> dict:
    """Unmodified `pf10335_inputs.shell_priors` contract expected by unmodified `repro10335.p1`."""
    obs_z = obs_np.copy()
    obs_z[:, 0, 0] = 0.0
    return pf.shell_priors(obs_z, ctf_np)


def _write_repro_workspace(work_dir: pathlib.Path, obs_np: np.ndarray, ctf_np: np.ndarray, half_ids: np.ndarray, curves: dict, note: str) -> None:
    if work_dir.exists():
        shutil.rmtree(work_dir)
    (work_dir / "blind").mkdir(parents=True, exist_ok=True)
    np.save(work_dir / "blind" / "half_ids.npy", half_ids)
    jdir = work_dir / "inputs" / "jittered"
    (jdir / "math_v3").mkdir(parents=True, exist_ok=True)
    obs_clean = obs_np.copy()
    obs_clean[:, 0, 0] = 0.0
    obs_clean[:, D // 2, :] = 0.0
    obs_clean[:, :, -1] = 0.0
    np.save(jdir / "spectra.npy", obs_clean)
    np.save(jdir / "ctf.npy", ctf_np)
    for k, v in curves.items():
        np.save(jdir / "math_v3" / f"{k}.npy", v)
    (jdir / "dataset.json").write_text(json.dumps({"count": int(len(obs_clean)), "box": D, "pixel_A": PIXEL, "note": note}, indent=2), encoding="utf-8")


@torch.no_grad()
def _build_6j6k_reference_6A(device: torch.device) -> torch.Tensor:
    """Exact continuous atomic Fourier structure factor of PDB 6J6K at physical 6.0 A (`FOV/6.0`)."""
    coords = []
    for ln in PDB_6J6K.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ln.startswith(("ATOM  ", "HETATM")):
            elem = ln[76:78].strip()
            name = ln[12:16].strip()
            if elem == "H" or (not elem and name.startswith("H")):
                continue
            coords.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
    xyz = np.asarray(coords, dtype=np.float64)
    xyz = (xyz - xyz.mean(axis=0, keepdims=True)) / PIXEL
    if np.any(np.abs(xyz) > D / 2.0):
        raise ValueError("PDB 6J6K atomic coordinates exceed box bounds")
    vox = torch.from_numpy(xyz).to(device)

    k3 = (torch.fft.fftfreq(D, device=device) * D).round().double()
    kz, ky, kx = torch.meshgrid(k3, k3, torch.arange(D // 2 + 1, device=device, dtype=torch.float64), indexing="ij")
    r2 = kz.square() + ky.square() + kx.square()
    in_ball = (r2 >= 1.0) & (r2 <= R_6A * R_6A)
    iz, iy, ix = torch.nonzero(in_ball, as_tuple=True)
    k_vec = torch.stack((kx[in_ball], ky[in_ball], kz[in_ball]), dim=-1)
    sigma_vox = ATOM_COVALENT_SIGMA_A / PIXEL
    gauss = torch.exp(-0.5 * (2.0 * math.pi * sigma_vox / float(D)) ** 2 * r2[in_ball])

    M = len(iz)
    vals = torch.zeros((M,), device=device, dtype=torch.complex128)
    scale = -2.0 * math.pi / float(D)
    for m0 in range(0, M, 2048):
        m1 = min(M, m0 + 2048)
        ph = scale * (k_vec[m0:m1] @ vox.T)
        vals[m0:m1] = gauss[m0:m1] * torch.complex(torch.cos(ph).sum(dim=1), torch.sin(ph).sum(dim=1))

    V = torch.zeros((D, D, D // 2 + 1), device=device, dtype=torch.complex64)
    V[iz, iy, ix] = vals.to(torch.complex64)
    return torch.fft.fftshift(torch.fft.irfftn(V, s=(D, D, D))).float()


@torch.no_grad()
def _rigid_6dof_zero_extended_ncc(
    v_lp: torch.Tensor,
    F_ref_conj: torch.Tensor,
    R_coarse: torch.Tensor,
    refine_steps_deg: tuple[float, float],
    pts_vox: torch.Tensor,
    device: torch.device,
) -> tuple[float, int]:
    """Zero-extended central-crop normalized cross-correlation over SO(3) x {+1,-1} x Z^3 translations.

    Handedness is applied via centered matrix `H @ Rb` (`H[2,2] = hand`), preserving exact D//2 center
    (R2-P0-12). Zero `1e-30` normalization clamps.
    """
    c_len = D // 2
    pad_len = D
    inv_half_d = 2.0 / float(D)
    shift_norm = (2.0 * float(D // 2) + 1.0) / float(D) - 1.0
    vh_5d = v_lp[None, None]

    def _score_batch(Rb_eff: torch.Tensor) -> torch.Tensor:
        B = len(Rb_eff)
        rot_vox = torch.einsum("bij,nj->bni", Rb_eff, pts_vox)
        rot_norm = (rot_vox * inv_half_d + shift_norm).view(B, c_len, c_len, c_len, 3)
        samp = torch.nn.functional.grid_sample(vh_5d.expand(B, -1, -1, -1, -1), rot_norm, mode="bilinear", padding_mode="zeros", align_corners=False)[:, 0]
        samp = samp - samp.mean(dim=(-3, -2, -1), keepdim=True)
        norms = samp.flatten(1).norm(dim=1)
        samp_pad = torch.zeros((B, pad_len, pad_len, pad_len), device=device, dtype=torch.float32)
        samp_pad[:, :c_len, :c_len, :c_len] = samp
        xcorr = torch.fft.irfftn(torch.fft.rfftn(samp_pad, dim=(-3, -2, -1)) * F_ref_conj[None], s=(pad_len, pad_len, pad_len), dim=(-3, -2, -1))
        mx = xcorr.flatten(1).max(dim=1).values
        safe_den = torch.where(norms > 0.0, norms, torch.ones_like(norms))
        return torch.where(norms > 0.0, mx / safe_den, torch.full_like(mx, -1.0))

    best_cc, best_hand = -1.0, 1
    for hand in (1, -1):
        H = torch.eye(3, device=device, dtype=torch.float32)
        H[2, 2] = float(hand)
        scores_h = torch.empty((len(R_coarse),), device=device)
        for i0 in range(0, len(R_coarse), 16):
            i1 = min(len(R_coarse), i0 + 16)
            scores_h[i0:i1] = _score_batch(torch.matmul(H[None], R_coarse[i0:i1]))
        _, top_idx = torch.topk(scores_h, k=4)
        for ti in top_idx.tolist():
            R0 = R_coarse[ti]
            for ax_deg in refine_steps_deg:
                cands = [R0]
                for ax_i in range(3):
                    for sgn in (-1.0, 1.0):
                        th = math.radians(sgn * ax_deg)
                        K = torch.zeros((3, 3), device=device)
                        if ax_i == 0:
                            K[1, 2], K[2, 1] = -th, th
                        elif ax_i == 1:
                            K[0, 2], K[2, 0] = th, -th
                        else:
                            K[0, 1], K[1, 0] = -th, th
                        cands.append(torch.matrix_exp(K) @ R0)
                Rb = torch.stack(cands, dim=0)
                mx = _score_batch(torch.matmul(H[None], Rb))
                bi = int(mx.argmax().item())
                R0 = Rb[bi]
                val = float(mx[bi].item())
                if val > best_cc:
                    best_cc, best_hand = val, hand
    return best_cc, best_hand


@torch.no_grad()
def _evaluate_p1_map(
    mrc_path: pathlib.Path,
    F_ref_conj: torch.Tensor,
    R_coarse: torch.Tensor,
    refine_steps_deg: tuple[float, float],
    pts_vox: torch.Tensor,
    seed: int,
    device: torch.device,
) -> dict:
    """Evaluate Phase-1 map against PDB 6J6K with per-map Hermitian-preserving random-phase null (R2-P0-11)."""
    with mrcfile.open(str(mrc_path), permissive=True) as m:
        vol = torch.from_numpy(np.asarray(m.data, dtype=np.float32).copy()).to(device)
    V = torch.fft.rfftn(torch.fft.ifftshift(vol))
    k3 = (torch.fft.fftfreq(D, device=device) * D).round().float()
    kz, ky, kx = torch.meshgrid(k3, k3, torch.arange(D // 2 + 1, device=device, dtype=torch.float32), indexing="ij")
    r2 = kz * kz + ky * ky + kx * kx
    sigma_vox = ATOM_COVALENT_SIGMA_A / PIXEL
    gauss = torch.exp(-0.5 * (2.0 * math.pi * sigma_vox / float(D)) ** 2 * r2)
    V_lp = V * gauss * (r2 <= R_6A * R_6A) * (r2 >= 1.0)
    v_lp = torch.fft.fftshift(torch.fft.irfftn(V_lp, s=(D, D, D))).float()

    obs_cc, best_hand = _rigid_6dof_zero_extended_ncc(v_lp, F_ref_conj, R_coarse, refine_steps_deg, pts_vox, device)

    # Conditional per-map Hermitian-compatible random-phase null (R2-P0-11)
    V_obs = torch.fft.rfftn(torch.fft.ifftshift(v_lp))
    mag = V_obs.abs()
    mag[0, 0, 0] = 0.0  # Preserve zero-DC convention
    g = torch.Generator(device=device).manual_seed(seed + 900000)
    null_ccs = np.empty((REG_NULL_REPS,), dtype=np.float64)
    for b in range(REG_NULL_REPS):
        white = torch.randn(v_lp.shape, device=device, generator=g, dtype=torch.float32)
        W = torch.fft.rfftn(white)
        phase = torch.polar(torch.ones_like(W.real), torch.angle(W))
        V_null = mag * phase
        V_null[0, 0, 0] = 0.0
        v_null = torch.fft.fftshift(torch.fft.irfftn(V_null, s=v_lp.shape)).float()
        null_ccs[b], _ = _rigid_6dof_zero_extended_ncc(v_null, F_ref_conj, R_coarse, refine_steps_deg, pts_vox, device)

    p_reg = float((1 + int(np.sum(null_ccs >= obs_cc))) / (REG_NULL_REPS + 1))

    V_sym = V * (r2 <= R_6A * R_6A) * (r2 >= 1.0)
    sym = detect_symmetry_from_c1(V_sym, None, seed_radius=R_6A, n_frames=64, n_points=512, n_null=999, seed=10335)
    d2_match = [float(c["score"]) for c in sym["candidates"] if c["name"] == "D2"]
    d2_sc = d2_match[0] if d2_match else None
    return {
        "metric_name": "zero_extended_central_crop_ncc",
        "cc_6j6k": obs_cc,
        "best_hand": int(best_hand),
        "cond_null_n_reps": REG_NULL_REPS,
        "cond_null_q95": float(np.percentile(null_ccs, 95)),
        "cond_null_max": float(null_ccs.max()),
        "p_reg_null": p_reg,
        "pass_p005": bool(p_reg < ALPHA_SIGNIFICANCE),
        "p1_sym_selected": sym.get("selected_group") or "C1",
        "p1_d2_score": d2_sc,
    }


def _exact_mcnemar(a_pass: list[bool], b_pass: list[bool]) -> dict:
    if len(a_pass) != len(b_pass):
        raise ValueError("Mismatched paired lengths for McNemar test")
    n01 = sum((not a) and b for a, b in zip(a_pass, b_pass))
    n10 = sum(a and (not b) for a, b in zip(a_pass, b_pass))
    n_disc = n01 + n10
    p_val = float(binomtest(min(n01, n10), n_disc, 0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0
    # Retain full floating-point precision (R2-P0-15)
    return {"b_wins_n01": n01, "a_wins_n10": n10, "p_two_sided": p_val}


def _holm_bonferroni(mcnemar_dict: dict[str, dict]) -> None:
    keys = sorted(mcnemar_dict, key=lambda k: mcnemar_dict[k]["p_two_sided"])
    m = len(keys)
    running_max = 0.0
    for rank, k in enumerate(keys):
        adj = min(1.0, float(m - rank) * mcnemar_dict[k]["p_two_sided"])
        running_max = max(running_max, adj)
        mcnemar_dict[k]["p_holm_bonferroni"] = running_max


def _run_repro10335_p1(work_dir: pathlib.Path, seed: int) -> tuple[bool, float, dict]:
    t0 = time.perf_counter()
    scripts_dir = pathlib.Path(__file__).resolve().parent
    env = os.environ.copy()
    env.pop("PYTHONUTF8", None)
    py_path_entries = [str(REPO_ROOT), str(scripts_dir)]
    if env.get("PYTHONPATH"):
        py_path_entries.append(env["PYTHONPATH"])
    env.update(
        PYTHONPATH=os.pathsep.join(py_path_entries),
        PYTHONUNBUFFERED="1",
        PYTHONIOENCODING="utf-8:replace",
        TQDM_DISABLE="1",
        HIP_LAUNCH_BLOCKING="0",
        AMD_SERIALIZE_KERNEL="0",
        AMD_SERIALIZE_COPY="0",
    )
    proc = subprocess.run(
        [sys.executable, str(scripts_dir / "_run_p1_seeded.py"), "--data", str(work_dir), "--seed", str(seed)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    dt = round(time.perf_counter() - t0, 2)
    p1_dir = work_dir / "phase1"
    meta = {}
    if (p1_dir / "phase1.json").exists():
        meta = json.loads((p1_dir / "phase1.json").read_text(encoding="utf-8"))
    meta["returncode"] = proc.returncode
    meta["stderr_tail"] = ((proc.stdout or "") + "\n" + (proc.stderr or ""))[-2000:]
    ok = (proc.returncode == 0) and (p1_dir / "phase1_600.mrc").is_file()
    return ok, dt, meta


def _half_indices(half_ids: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Require an exclusive, exhaustive 1D outer-half partition {0, 1}^n with >= 2 particles per half."""
    ids = np.asarray(half_ids)
    if ids.shape != (n,) or ids.dtype.kind not in "biuf" or not np.isfinite(ids).all() or not np.isin(ids, (0, 1)).all():
        raise ValueError("Invalid half partition")
    first = np.flatnonzero(ids == 0)
    second = np.flatnonzero(ids == 1)
    if min(len(first), len(second)) < 2 or len(first) + len(second) != n:
        raise ValueError("Insufficient or non-exclusive half partition")
    return first, second


def _observed_duration_summary(values) -> dict:
    """Summarize non-null measured durations without imputing zeros for unmeasured trials."""
    obs_vals = [float(v) for v in values if v is not None]
    if any((not math.isfinite(v) or v < 0.0) for v in obs_vals):
        raise ValueError("Invalid measured duration")
    n = len(obs_vals)
    return {"n_observed": n, "mean_s": (math.fsum(obs_vals) / float(n)) if n else None}


@torch.no_grad()
def _compute_stage0_v4_shifts(
    obs_np: np.ndarray,
    ctf_np: np.ndarray,
    half_ids: np.ndarray,
    seed: int,
    mass_kda: float | None,
    mosaic_dir: pathlib.Path | None,
    device: torch.device,
) -> tuple[np.ndarray, dict]:
    """Run `run_universal_stage0_v4_half` independently on each outer half-set."""
    t0 = time.perf_counter()
    chosen = np.full((len(obs_np), 2), np.nan, dtype=np.float32)
    half_diags = []
    for h, idx in enumerate(_half_indices(half_ids, len(obs_np))):
        obs_h = torch.from_numpy(obs_np[idx]).to(device)
        obs_h[:, 0, 0] = 0.0
        ct_h = torch.from_numpy(ctf_np[idx]).to(device)
        res = run_universal_stage0_v4_half(
            obs_h,
            ct_h,
            half_id=h,
            seed=seed,
            diameter_A=None,
            mass_kda=mass_kda,
            pixel_size_A=(PIXEL if mass_kda is not None else None),
            out_folder=mosaic_dir,
        )
        s_h = res["S"].detach().cpu().numpy().astype(np.float32, copy=False)
        if s_h.shape != (len(idx), 2) or not np.isfinite(s_h).all():
            raise RuntimeError("Invalid half-set shifts")
        chosen[idx] = s_h
        half_diags.append(res["diag"])
        del obs_h, ct_h
        _clear()
    return chosen, {"wall_s": round(time.perf_counter() - t0, 2), "halves": half_diags}


def execute_10335_benchmark_panel(
    out_dir: pathlib.Path,
    seeds: list[int],
    fp: str,
    *,
    obs_raw: np.ndarray,
    ctf_raw: np.ndarray,
    half_ids: np.ndarray,
    device: torch.device,
    theta_nn_deg: float,
    refine_steps_deg: tuple[float, float],
    pre_fn: Callable = _compute_stage0_v4_shifts,
    translate_fn: Callable | None = None,
    calibrate_fn: Callable = _calibrate_curves,
    write_ws_fn: Callable = _write_repro_workspace,
    p1_fn: Callable = _run_repro10335_p1,
    eval_fn: Callable | None = None,
    F_ref_conj: torch.Tensor | None = None,
    R_coarse: torch.Tensor | None = None,
    pts_vox: torch.Tensor | None = None,
) -> dict:
    """Run paired Stage 0 v4 benchmark panel reusing Track 3's Phase-1 & 6J6K evaluation pipeline."""
    if not seeds or any(type(s) is not int for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Panel requires distinct integer seeds")
    _half_indices(half_ids, len(obs_raw))

    out_dir = pathlib.Path(out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    shifts_dir, logs_dir = out_dir / "shifts", out_dir / "failure_logs"
    shifts_dir.mkdir(exist_ok=True)
    logs_dir.mkdir(exist_ok=True)

    manifest_path = out_dir / "protocol_manifest.json"
    expected_manifest = {
        "protocol_fingerprint": fp,
        "seeds": [int(s) for s in seeds],
        "arms": [[name, mass] for name, mass in ARMS],
    }
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != expected_manifest:
            raise RuntimeError(f"Protocol manifest mismatch in {manifest_path}")
    elif any(out_dir.glob("res_*.json")):
        raise RuntimeError("Existing trial checkpoints lack a bound protocol_manifest.json")
    else:
        _atomic_write_json(manifest_path, expected_manifest)

    tr_fn = pf.translate if translate_fn is None else translate_fn
    all_rows: dict[str, list[dict]] = {}
    for arm, mass_kda in ARMS:
        all_rows[arm] = []
        for s_i in seeds:
            ckpt = out_dir / f"res_{arm}_{s_i}.json"
            if ckpt.exists():
                row = json.loads(ckpt.read_text(encoding="utf-8"))
                if (
                    row.get("protocol_fingerprint") != fp
                    or row.get("arm") != arm
                    or row.get("mass_kda") != mass_kda
                    or row.get("seed") != s_i
                ):
                    raise RuntimeError(f"Checkpoint identity mismatch in {ckpt}")
                if row.get("status") == "STARTED":
                    raise RuntimeError(f"Unresolved interrupted STARTED trial in {ckpt}")
                if row.get("status") not in {"completed", "failed_p1", "failed_infra"}:
                    raise RuntimeError(f"Invalid checkpoint status in {ckpt}")
                all_rows[arm].append(row)
                print(f"  [RETAIN] {arm} seed={s_i} status={row.get('status')} CC={row.get('eval', {}).get('cc_6j6k')}", flush=True)
                continue

            _atomic_write_json(ckpt, {"protocol_fingerprint": fp, "arm": arm, "mass_kda": mass_kda, "seed": int(s_i), "status": "STARTED"})
            work = out_dir / f"_tmp_{arm}_{s_i}"
            row = {
                "protocol_fingerprint": fp,
                "arm": arm,
                "mass_kda": mass_kda,
                "seed": int(s_i),
                "status": "failed_infra",
                "p1_ok": None,
                "p1_wall_s": None,
                "pre_diag": {},
                "eval": {},
            }
            try:
                mosaic_dir = (out_dir / "mosaics" / f"{arm}_{s_i}") if s_i == seeds[0] else None
                s0_shifts, pre_diag = pre_fn(obs_raw, ctf_raw, half_ids, s_i, mass_kda, mosaic_dir, device)
                row["pre_diag"] = pre_diag
                np.save(shifts_dir / f"{arm}_{fp}_{s_i}.npy", s0_shifts)
                _atomic_write_json(shifts_dir / f"{arm}_{fp}_{s_i}.json", pre_diag)

                obs_use = obs_raw.copy()
                tr_fn(obs_use, np.asarray(s0_shifts, dtype=np.float32).copy(), device)
                curves_use = calibrate_fn(obs_use, ctf_raw)
                write_ws_fn(work, obs_use, ctf_raw, half_ids, curves_use, f"Stage0 v4 {arm} seed={s_i}")
                _clear()

                ok, p1_sec, p1_meta = p1_fn(work, s_i)
                row["p1_ok"] = bool(ok)
                row["p1_wall_s"] = float(p1_sec)
                row["switched_after"] = p1_meta.get("switched_after")
                row["final_sigma_px"] = p1_meta.get("final_sigma_px")
                if ok:
                    saved_mrc = out_dir / "maps" / f"{arm}_{s_i}_p1_600.mrc"
                    saved_mrc.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(work / "phase1" / "phase1_600.mrc", saved_mrc)
                    if eval_fn is not None:
                        row["eval"] = eval_fn(saved_mrc, s_i)
                    else:
                        assert F_ref_conj is not None and R_coarse is not None and pts_vox is not None
                        row["eval"] = _evaluate_p1_map(
                            saved_mrc, F_ref_conj, R_coarse, refine_steps_deg, pts_vox, s_i, device
                        )
                    row["status"] = "completed"
                else:
                    (logs_dir / f"fail_p1_{arm}_{s_i}.txt").write_text(str(p1_meta.get("stderr_tail", "")), encoding="utf-8")
                    row["status"] = "failed_p1"
            except Exception as exc:
                row["status"] = "failed_infra"
                row["eval"] = {}
                row["error"] = repr(exc)
                (logs_dir / f"fail_exc_{arm}_{s_i}.txt").write_text(traceback.format_exc(), encoding="utf-8")
            finally:
                _atomic_write_json(ckpt, row)
                if work.exists():
                    shutil.rmtree(work, ignore_errors=True)
                _clear()

            all_rows[arm].append(row)
            print(
                f"  [DONE] {arm} seed={s_i} | status={row['status']} pre={row['pre_diag'].get('wall_s')}s "
                f"p1={row['p1_wall_s']}s | CC={row['eval'].get('cc_6j6k')} p={row['eval'].get('p_reg_null')} "
                f"pass={row['eval'].get('pass_p005')} D2={row['eval'].get('p1_d2_score')}",
                flush=True,
            )

    summary: dict = {
        "protocol_fingerprint": fp,
        "dataset": f"EMPIAR-10335 ({len(obs_raw):,} uncentered streptavidin particles)",
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "n_seeds": len(seeds),
        "seeds": [int(s) for s in seeds],
        "so3_median_geodesic_nn_deg": theta_nn_deg,
        "so3_refine_steps_deg": list(refine_steps_deg),
        "arm_taxonomy": {
            "zero_molecular_prior_primary": ["stage0_v4_size_free"],
            "informed_physical_mass_reference": ["stage0_v4_size_informed_52kda"],
        },
        "arms": {},
    }
    for arm, _ in ARMS:
        rows = all_rows[arm]
        completed = [r for r in rows if r["status"] == "completed"]
        passes = [bool(r["eval"]["p_reg_null"] < ALPHA_SIGNIFICANCE) for r in completed]
        ccs = [float(r["eval"]["cc_6j6k"]) for r in completed]
        d2s = [float(r["eval"]["p1_d2_score"]) for r in completed if r["eval"].get("p1_d2_score") is not None]
        pre_times = _observed_duration_summary(r.get("pre_diag", {}).get("wall_s") for r in rows)
        p1_times = _observed_duration_summary(r.get("p1_wall_s") for r in rows)
        summary["arms"][arm] = {
            "attempted": len(rows),
            "completed": len(completed),
            "failed_p1": sum(r["status"] == "failed_p1" for r in rows),
            "failed_infra": sum(r["status"] == "failed_infra" for r in rows),
            "pass_p005_count": sum(passes),
            "pass_p005_rate_pct": 100.0 * sum(passes) / float(len(rows)),
            "cc_median": float(np.median(ccs)) if ccs else None,
            "cc_values": [r.get("eval", {}).get("cc_6j6k") for r in rows],
            "p_reg_values": [r.get("eval", {}).get("p_reg_null") for r in rows],
            "d2_median": float(np.median(d2s)) if d2s else None,
            "mean_pre_wall_s": pre_times["mean_s"],
            "n_pre_wall_observed": pre_times["n_observed"],
            "mean_p1_wall_s": p1_times["mean_s"],
            "n_p1_wall_observed": p1_times["n_observed"],
            "per_seed_models": [
                {
                    "seed": r["seed"],
                    "halves": [
                        {
                            k: hd[k]
                            for k in (
                                "half_id",
                                "selected_model",
                                "size_mode",
                                "support_radius_px",
                                "wall_s",
                                "peak_vram_gib",
                                "alignment_status",
                                "real_frac_aligned",
                                "median_shift_px",
                                "p90_shift_px",
                                "class_mi_nats",
                            )
                        }
                        for hd in r.get("pre_diag", {}).get("halves", [])
                    ],
                }
                for r in rows
            ],
        }
    _atomic_write_json(out_dir / "summary_stage0_v4_10335.json", summary)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, default=DATA / "overnight_20261229" / "stage0_v4_10335_pilot")
    ap.add_argument("--n-seeds", type=int, default=1)
    args = ap.parse_args()
    if not (1 <= args.n_seeds <= len(SEEDS_20)):
        raise ValueError(f"--n-seeds must be in [1, {len(SEEDS_20)}], got {args.n_seeds}")
    seeds = [int(s) for s in SEEDS_20[: args.n_seeds]]

    fp = _protocol_fingerprint()
    device = torch.device("cuda")
    obs_raw = np.load(BLIND_DIR / "spectra.npy")
    ctf_raw = np.load(BLIND_DIR / "ctf.npy")
    half_ids = np.load(BLIND_DIR / "half_ids.npy")
    if obs_raw.shape != (11402, D, D // 2 + 1):
        raise ValueError(f"Expected EMPIAR-10335 spectra shape (11402, {D}, {D // 2 + 1}), got {obs_raw.shape}")
    _half_indices(half_ids, len(obs_raw))

    ref_6j6k = _build_6j6k_reference_6A(device)
    s0, s1 = D // 4, 3 * D // 4
    c_len = s1 - s0
    ref_c = ref_6j6k[s0:s1, s0:s1, s0:s1]
    ref_c = ref_c - ref_c.mean()
    ref_c = ref_c / ref_c.norm().clamp_min(1e-12)
    ref_pad = torch.zeros((D, D, D), device=device, dtype=torch.float32)
    ref_pad[:c_len, :c_len, :c_len] = ref_c
    F_ref_conj = torch.fft.rfftn(ref_pad).conj()
    idx_c = torch.arange(s0, s1, device=device, dtype=torch.float32) - float(D // 2)
    gz, gy, gx = torch.meshgrid(idx_c, idx_c, idx_c, indexing="ij")
    pts_vox = torch.stack((gx, gy, gz), dim=-1).reshape(-1, 3)

    R_coarse = _super_fibonacci_so3(512, device)
    theta_nn_deg = _median_geodesic_nn_deg(R_coarse)
    refine_steps_deg = (0.5 * theta_nn_deg, 0.25 * theta_nn_deg)
    print(f"[Stage0 v4 EMPIAR-10335] fp={fp} | n_seeds={args.n_seeds} | SO(3) NN={theta_nn_deg:.3f} deg", flush=True)

    summary = execute_10335_benchmark_panel(
        args.out,
        seeds,
        fp,
        obs_raw=obs_raw,
        ctf_raw=ctf_raw,
        half_ids=half_ids,
        device=device,
        theta_nn_deg=theta_nn_deg,
        refine_steps_deg=refine_steps_deg,
        F_ref_conj=F_ref_conj,
        R_coarse=R_coarse,
        pts_vox=pts_vox,
    )
    print(f"\n=== STAGE 0 V4 EMPIAR-10335 SUMMARY ===\n{json.dumps(summary, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
