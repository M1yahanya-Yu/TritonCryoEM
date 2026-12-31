"""Prepare an EMPIAR-10335 workspace for unmodified `benchmarks.cryoem.repro10335` (Phase 1-3)
using Stage 0 v4 (`run_universal_stage0_v4_half`)."""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import time

import numpy as np
import torch

from benchmarks.cryoem.uncentered10335._workspace import (
    BLIND_DIR,
    D,
    PIXEL,
    _atomic_write_json,
    _calibrate_curves,
    _compute_stage0_v4_shifts,
    _half_indices,
    _protocol_fingerprint,
    _write_repro_workspace,
    pf,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blind-dir", type=pathlib.Path, default=BLIND_DIR)
    ap.add_argument("--out-data", type=pathlib.Path, required=True)
    ap.add_argument("--seed", type=int, default=10335001)
    ap.add_argument("--mass-kda", type=float, default=None)
    ap.add_argument("--reuse-shifts-npy", type=pathlib.Path, default=None)
    args = ap.parse_args()

    out_data = args.out_data.expanduser().resolve()
    if out_data.exists():
        raise FileExistsError(f"Refusing to overwrite existing workspace: {out_data}")
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required for Stage 0 v4 preparation")
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    t_total = time.perf_counter()

    blind_dir = args.blind_dir.expanduser().resolve()
    obs_raw = np.array(np.load(blind_dir / "spectra.npy", allow_pickle=False), dtype=np.complex64, copy=True)
    ctf_raw = np.array(np.load(blind_dir / "ctf.npy", allow_pickle=False), dtype=np.float32, copy=True)
    half_ids = np.array(np.load(blind_dir / "half_ids.npy", allow_pickle=False), dtype=np.int8, copy=True)
    _half_indices(half_ids, len(obs_raw))
    if obs_raw.shape[1:] != (D, D // 2 + 1) or not np.isfinite(obs_raw).all():
        raise ValueError(f"Unexpected blind spectra shape/values: {obs_raw.shape}")
    if ctf_raw.shape != (len(obs_raw), 9) or not np.isfinite(ctf_raw).all():
        raise ValueError(f"Unexpected blind CTF shape/values: {ctf_raw.shape}")
    if not np.allclose(ctf_raw[:, 6], PIXEL, atol=1e-5):
        raise ValueError("Pixel size mismatch in blind CTF")

    obs_raw[:, 0, 0] = 0.0
    stage0_tmp_mosaics = None
    reused_mosaics_dir = None
    if args.reuse_shifts_npy is not None:
        shifts_src = args.reuse_shifts_npy.expanduser().resolve()
        s0_shifts = np.array(np.load(shifts_src, allow_pickle=False), dtype=np.float32, copy=True)
        if s0_shifts.shape != (len(obs_raw), 2) or not np.isfinite(s0_shifts).all():
            raise ValueError(f"Invalid reused Stage 0 shifts shape/values in {shifts_src}")
        src_sum_path = shifts_src.parent / "stage0_v4_summary.json"
        if not src_sum_path.is_file():
            raise FileNotFoundError(f"Missing companion stage0_v4_summary.json next to {shifts_src}")
        pre_diag = json.loads(src_sum_path.read_text(encoding="utf-8"))["pre_diag"]
        reused_mosaics_dir = shifts_src.parent
    else:
        stage0_tmp_mosaics = out_data.parent / f"_mosaics_{out_data.name}"
        s0_shifts, pre_diag = _compute_stage0_v4_shifts(
            obs_raw, ctf_raw, half_ids, int(args.seed), args.mass_kda, stage0_tmp_mosaics, device
        )

    t_cal = time.perf_counter()
    obs_use = obs_raw.copy()
    obs_use[:, 0, 0] = 0.0
    obs_use[:, D // 2, :] = 0.0
    obs_use[:, :, -1] = 0.0
    inv_rel_err = pf.translate(obs_use, np.asarray(s0_shifts, dtype=np.float32).copy(), device)
    curves_use = _calibrate_curves(obs_use, ctf_raw)
    cal_sec = round(time.perf_counter() - t_cal, 2)

    arm_label = f"stage0_v4_mass_{args.mass_kda:g}kda" if args.mass_kda is not None else "stage0_v4_size_free"
    _write_repro_workspace(out_data, obs_use, ctf_raw, half_ids, curves_use, f"{arm_label} seed={args.seed}")

    # Zero placeholder required by unmodified `repro10335.post` after maps and FSCs are frozen
    eval_dir = out_data / "inputs" / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=False)
    np.save(eval_dir / "jitter_yx_px.npy", np.zeros((len(obs_raw), 2), dtype=np.float32))
    _atomic_write_json(
        eval_dir / "manifest.json",
        {
            "placeholder_zero_for_blind_run": True,
            "note": "No ground-truth shift labels exist in this blind workspace; read only by post.py after maps and FSCs are frozen.",
        },
    )

    stage0_dir = out_data / "stage0_v4"
    stage0_dir.mkdir(parents=True, exist_ok=False)
    if stage0_tmp_mosaics is not None and stage0_tmp_mosaics.exists():
        for png in stage0_tmp_mosaics.glob("*.png"):
            png.replace(stage0_dir / png.name)
        stage0_tmp_mosaics.rmdir()
    elif reused_mosaics_dir is not None:
        for png in reused_mosaics_dir.glob("*.png"):
            shutil.copy2(png, stage0_dir / png.name)
    np.save(stage0_dir / "chosen_shifts_yx_px.npy", s0_shifts)

    total_sec = round(time.perf_counter() - t_total, 2)
    summary = {
        "complete": True,
        "protocol_fingerprint": _protocol_fingerprint(),
        "gpu": torch.cuda.get_device_name(device),
        "arm": arm_label,
        "mass_kda": args.mass_kda,
        "seed": int(args.seed),
        "stage0_wall_s": pre_diag["wall_s"],
        "translate_and_calib_wall_s": cal_sec,
        "total_prepare_wall_s": total_sec,
        "peak_vram_gib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3),
        "translate_roundtrip_rel_err": float(inv_rel_err),
        "pre_diag": pre_diag,
    }
    _atomic_write_json(stage0_dir / "stage0_v4_summary.json", summary)
    print(f"[Stage0v4] Workspace ready at {out_data} in {total_sec:.2f}s (Stage0={pre_diag['wall_s']:.2f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
