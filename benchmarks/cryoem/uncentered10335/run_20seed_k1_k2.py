"""Frozen 20-Seed End-to-End Batch Runner for Stage 0 v4 (`size_informed_52kda`) -> Phase 1-3 -> Post -> 6J6K."""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

from benchmarks.cryoem.repro10335 import model as model_6j6k
from benchmarks.cryoem.uncentered10335._workspace import (
    BLIND_DIR,
    DATA_ROOT as DATA,
    D,
    PDB_6J6K as PDB_6J6K_REF,
    PIXEL,
    REPO_ROOT as REPO,
    _atomic_write_json,
    _protocol_fingerprint,
)

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
REPRO_SCRIPTS_DIR = SCRIPT_DIR
VENV_SITE = DATA / ".venv_win_rocm" / "Lib" / "site-packages"
TRITON_CACHE_DIR = DATA / "overnight_20261229" / "triton_cache"
MASS_KDA = 52.0

SEEDS_20 = tuple(10335101 + i for i in range(20))
PILOT_B_SEED_OFFSET = 1000
PASS2_CUTOFF_A = 6.0
SHELL_6A = int(np.rint((D * PIXEL) / PASS2_CUTOFF_A))  # 23 (FOV / 6.0 = 22.8693 -> rint = 23)
K1_ARM = "stage0_v4_size_informed_52kda"
K2_ARM = "stage0_v4_size_informed_52kda_2start_k2"


def pair_pilot_seeds(seed_a: int) -> tuple[int, int]:
    """Deterministic two-start seed pair `(Pilot A = s, Pilot B = s + 1000)`."""
    sa = int(seed_a)
    return sa, sa + PILOT_B_SEED_OFFSET


def extract_c1_pass2_fsc_6a(c1_traj_path: pathlib.Path) -> float:
    """Read pure-C1 Pass-2 (`6.0 A`) unmasked cross-half FSC at shell `SHELL_6A` (zero `< 6.0 A` shells read)."""
    traj = json.loads(c1_traj_path.read_text(encoding="utf-8"))
    if not isinstance(traj, list) or len(traj) < 2:
        raise ValueError(f"Expected >= 2 C1 passes in {c1_traj_path}")
    row = traj[1]
    if int(row.get("pass_index", -1)) != 1 or row.get("symmetry") != "C1":
        raise ValueError(f"Expected pure-C1 pass_index=1 record in {c1_traj_path}")
    fsc = row.get("unmasked_fsc")
    if not isinstance(fsc, list) or len(fsc) <= SHELL_6A:
        raise ValueError(f"Invalid unmasked_fsc in {c1_traj_path}")
    val = float(fsc[SHELL_6A])
    if not math.isfinite(val):
        raise ValueError(f"Non-finite Pass-2 6A FSC in {c1_traj_path}")
    return val


def choose_pilot_by_fsc_6a(score_a: float, score_b: float) -> str:
    """Zero-threshold deterministic selection: `A` wins ties (`score_a >= score_b`), else `B`."""
    if not (math.isfinite(score_a) and math.isfinite(score_b)):
        raise ValueError(f"Non-finite FSC_6A scores: {score_a}, {score_b}")
    return "A" if float(score_a) >= float(score_b) else "B"


def validate_pilot_a(panel: pathlib.Path, seed: int, fp: str) -> tuple[dict, float]:
    """Preflight check that `Pilot A` is a complete single-start (`K=1`, `BRANCH_B_C1`) run."""
    src = panel / f"seed_{seed}"
    row = json.loads((panel / "rows" / f"seed_{seed}.json").read_text(encoding="utf-8"))
    s0 = json.loads((src / "stage0_v4" / "stage0_v4_summary.json").read_text(encoding="utf-8"))
    if (
        row.get("status") != "completed"
        or row.get("arm") != K1_ARM
        or "pilot_selection" in row
        or int(row.get("seed", -1)) != int(seed)
        or row.get("protocol_fingerprint") != fp
        or float(row.get("mass_kda", -1.0)) != MASS_KDA
        or row.get("p1_route") != "BRANCH_B_C1"
        or not s0.get("complete")
        or int(s0.get("seed", -1)) != int(seed)
        or s0.get("protocol_fingerprint") != fp
        or float(s0.get("mass_kda", -1.0)) != MASS_KDA
    ):
        raise RuntimeError(f"Incompatible Pilot A record for seed {seed}")
    for req in (src / "stage0_v4" / "chosen_shifts_yx_px.npy", src / "phase3" / "final.mrc"):
        if not req.is_file():
            raise FileNotFoundError(req)
    score = extract_c1_pass2_fsc_6a(src / "phase2_c1_screen" / "c1_trajectory.json")
    return row, score


def validate_cached_row(row: dict, seed: int, fp: str, pilot_a_dir: pathlib.Path | None) -> None:
    """Enforce strict arm isolation (`K=1` vs `K=2`) and preserve recorded trials on restart."""
    is_k2 = pilot_a_dir is not None
    if (
        int(row.get("seed", -1)) != int(seed)
        or row.get("protocol_fingerprint") != fp
        or float(row.get("mass_kda", -1.0)) != MASS_KDA
        or row.get("arm") != (K2_ARM if is_k2 else K1_ARM)
        or row.get("status") not in {"completed", "failed"}
        or row.get("pilot_a_dir") != (str(pilot_a_dir) if is_k2 else None)
    ):
        raise RuntimeError(f"Incompatible cached trial for seed {seed}")
    if is_k2 and row["status"] == "completed":
        ps = row.get("pilot_selection", {})
        sa, sb = pair_pilot_seeds(seed)
        if (
            ps.get("k_starts") != 2
            or ps.get("seed_a") != sa
            or ps.get("seed_b") != sb
            or ps.get("shell_6a") != SHELL_6A
            or ps.get("cutoff_A") != PASS2_CUTOFF_A
        ):
            raise RuntimeError(f"Invalid K=2 selection metadata for seed {seed}")


def _verify_frozen_code(*, require_pdb: bool = True, pdb_path: pathlib.Path = PDB_6J6K_REF) -> str:
    fp = _protocol_fingerprint()
    if require_pdb and not pdb_path.is_file():
        raise FileNotFoundError(f"Missing reference PDB: {pdb_path}")
    return fp


def _child_env(panel_dir: pathlib.Path | None = None) -> dict[str, str]:
    triton_cache = pathlib.Path(
        os.environ.get("TRITON_CACHE_DIR")
        or ((panel_dir / "_triton_cache") if panel_dir is not None else TRITON_CACHE_DIR)
    )
    triton_cache.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.pop("PYTHONUTF8", None)
    tcc = VENV_SITE / "triton" / "runtime" / "tcc" / "tcc.exe"
    py_entries = [str(REPO), str(REPRO_SCRIPTS_DIR), str(SCRIPT_DIR)]
    if DATA.exists():
        py_entries.append(str(DATA))
    if VENV_SITE.exists():
        py_entries.append(str(VENV_SITE))
    if env.get("PYTHONPATH"):
        py_entries.append(env["PYTHONPATH"])
    env.update(
        PYTHONPATH=os.pathsep.join(py_entries),
        PYTHONIOENCODING="utf-8:replace",
        PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1",
        TRITON_DEFAULT_FP_FUSION="1",
        TRITON_CACHE_DIR=str(triton_cache),
        HIP_LAUNCH_BLOCKING="0",
        AMD_SERIALIZE_KERNEL="0",
        AMD_SERIALIZE_COPY="0",
    )
    if tcc.is_file():
        env["CC"] = str(tcc)
    return env


def _run_subproc(cmd: list[str], *, cwd: pathlib.Path, env: dict[str, str], step_name: str) -> tuple[float, str]:
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    dt = round(time.perf_counter() - t0, 2)
    if proc.returncode != 0:
        tail = ((proc.stdout or "") + "\n" + (proc.stderr or ""))[-4000:]
        raise RuntimeError(f"{step_name} failed (exit={proc.returncode}, {dt:.2f}s):\n{tail}")
    return dt, (proc.stdout or "")


def prune_phase1_intermediates(work_dir: pathlib.Path) -> None:
    p1 = work_dir / "phase1"
    if not p1.is_dir():
        return
    keep = {"phase1_600.pt", "phase1_600.mrc", "shift_mean_600.npy", "coarse_mean.npy"}
    for f in p1.iterdir():
        if f.is_file() and f.suffix.lower() in {".png", ".mrc", ".pt", ".npy"} and f.name not in keep:
            f.unlink(missing_ok=True)


def prune_workspace_keep_final_only(work_dir: pathlib.Path) -> float:
    if not work_dir.is_dir():
        return 0.0
    for sub in ("inputs", "blind", "triton-cache"):
        p = work_dir / sub
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)
    for sub in ("phase1", "phase2", "phase2_c1_screen"):
        p = work_dir / sub
        if p.is_dir():
            for f in p.rglob("*"):
                if f.is_file() and f.suffix.lower() != ".json":
                    f.unlink(missing_ok=True)
    p3 = work_dir / "phase3"
    if p3.is_dir():
        for f in p3.rglob("*"):
            if f.is_file() and f.suffix.lower() != ".json" and f.name != "final.mrc":
                f.unlink(missing_ok=True)
    total_bytes = sum(f.stat().st_size for f in work_dir.rglob("*") if f.is_file())
    return round(total_bytes / (1024.0 * 1024.0), 3)


@torch.no_grad()
def eval_final_mrc_6j6k(work_dir: pathlib.Path, pdb_path: pathlib.Path = PDB_6J6K_REF) -> dict:
    """Evaluate unmodified `repro10335.model` rigid-body fit directly on `phase3/final.mrc`."""
    t0 = time.perf_counter()
    final_mrc = work_dir / "phase3" / "final.mrc"
    if not final_mrc.is_file():
        raise FileNotFoundError(f"Missing final refined map: {final_mrc}")
    vol, apix, _, _ = model_6j6k.load_mrc(final_mrc)
    if vol.shape != (128, 128, 128) or abs(apix - 1.072) > 1e-5:
        raise ValueError(f"Unexpected final.mrc shape={vol.shape} or apix={apix}")
    coords, meta, _ = model_6j6k.parse_pdb_atoms(pdb_path)
    if {item[0] for item in meta} != set("ABCD") or len(coords) < 3000:
        raise ValueError("Expected complete 6J6K tetramer chains A-D")

    model_6j6k.DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    coarse = model_6j6k.gpu_global_rigid_search(vol, coords, apix)
    fixed = vol if coarse["hand"] == 1 else vol[::-1].copy()
    rot, shift, _ = model_6j6k.refine_rigid_atom_fit(fixed, coords, apix, coarse["R"], coarse["t"])
    metrics = model_6j6k.compute_map_model_metrics(fixed, coords @ rot.T + shift, apix, meta)
    wall_s = round(time.perf_counter() - t0, 2)

    payload = {
        "input_map": "phase3/final.mrc",
        "pdb": str(pdb_path),
        "wall_s": wall_s,
        "coarse_cc": float(coarse["cc"]),
        "hand": int(coarse["hand"]),
        "R": rot.tolist(),
        "t": shift.tolist(),
        "cc_mask": float(metrics["cc_mask"]),
        "map_model_fsc05_A": None if metrics["map_model_fsc05_A"] is None else float(metrics["map_model_fsc05_A"]),
        "map_model_fsc0143_A": None if metrics["map_model_fsc0143_A"] is None else float(metrics["map_model_fsc0143_A"]),
        "n_aromatics": int(metrics["n_aromatics"]),
        "arom_median_cc": float(metrics["arom_median_cc"]),
        "arom_median_ring_z": float(metrics["arom_median_ring_z"]),
        "metrics_full": metrics,
    }
    out_dir = work_dir / "phase3" / "postprocess"
    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(out_dir / "model_final_mrc_fit.json", payload)
    # Remove old j3_native_masked-based model/fit.json if present so there is zero confusion
    old_model_dir = out_dir / "model"
    if old_model_dir.exists():
        shutil.rmtree(old_model_dir, ignore_errors=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


def _collect_seed_row(
    work_dir: pathlib.Path,
    seed_idx: int,
    seed: int,
    fp: str,
    p1_route: str,
    fit_res: dict,
    *,
    stage0_prep_wall_s: float,
    p1_wall_s: float,
    p23_post_wall_s: float,
    total_wall_s: float,
    disk_mib: float,
) -> dict:
    s0_sum = json.loads((work_dir / "stage0_v4" / "stage0_v4_summary.json").read_text(encoding="utf-8"))
    p3_met = json.loads((work_dir / "phase3" / "metrics.json").read_text(encoding="utf-8"))
    post_sum = json.loads((work_dir / "phase3" / "postprocess" / "summary.json").read_text(encoding="utf-8"))

    p_sec = post_sum.get("phase_seconds", {})
    p1_compute_s = float(p_sec.get("p1", p1_wall_s))
    p2_c1_s = float(p_sec.get("p2_c1_screen", 0.0))
    p2_s = float(p_sec.get("p2", 0.0))
    p3_s = float(p_sec.get("p3", p3_met.get("seconds", 0.0)))
    post_only_s = round(max(0.0, float(p23_post_wall_s) - p2_c1_s - p2_s - p3_s), 2)

    corr = post_sum.get("corrected_fsc0143_A", {})
    nat_128 = p3_met.get("native_128_A", {})
    pad_192 = p3_met.get("resolutions_A", {})
    sym_src = post_sum.get("symmetry_source") or ("phase1_early_d2" if p1_route == "BRANCH_A_D2" else "unknown")

    halves = s0_sum.get("pre_diag", {}).get("halves", [{}, {}])
    return {
        "seed_index": int(seed_idx),
        "seed": int(seed),
        "protocol_fingerprint": fp,
        "arm": "stage0_v4_size_informed_52kda",
        "mass_kda": MASS_KDA,
        "status": "completed",
        "work_dir": str(work_dir),
        "stage0_models": [halves[0].get("selected_model"), halves[1].get("selected_model")],
        "stage0_median_shift_px": [halves[0].get("median_shift_px"), halves[1].get("median_shift_px")],
        "p1_route": p1_route,
        "selected_symmetry": post_sum.get("symmetry"),
        "symmetry_source": sym_src,
        "corrected_fsc0143_phase2_A": corr.get("phase2"),
        "corrected_fsc0143_native_A": corr.get("native"),
        "corrected_fsc0143_padded_A": corr.get("padded"),
        "native_MC95_A": post_sum.get("native_MC95_A"),
        "unmasked_fsc05_native_A": nat_128.get("unmasked", {}).get("0.5"),
        "unmasked_fsc0143_native_A": nat_128.get("unmasked", {}).get("0.143"),
        "fsc_true_05_native_A": nat_128.get("FSC_true", {}).get("0.5"),
        "fsc_true_0143_native_A": nat_128.get("FSC_true", {}).get("0.143"),
        "fsc_true_05_padded_A": pad_192.get("FSC_true", {}).get("0.5"),
        "fsc_true_0143_padded_A": pad_192.get("FSC_true", {}).get("0.143"),
        "model_input_map": fit_res["input_map"],
        "hand": fit_res["hand"],
        "coarse_cc": round(fit_res["coarse_cc"], 5),
        "cc_mask": round(fit_res["cc_mask"], 5),
        "map_model_fsc05_A": None if fit_res["map_model_fsc05_A"] is None else round(fit_res["map_model_fsc05_A"], 5),
        "map_model_fsc0143_A": None if fit_res["map_model_fsc0143_A"] is None else round(fit_res["map_model_fsc0143_A"], 5),
        "arom_median_cc": round(fit_res["arom_median_cc"], 5),
        "arom_median_ring_z": round(fit_res["arom_median_ring_z"], 4),
        "wall_seconds": {
            "stage0_only": float(s0_sum.get("stage0_wall_s", 0.0)),
            "stage0_prepare": round(float(stage0_prep_wall_s), 2),
            "phase1_wall": round(float(p1_wall_s), 2),
            "phase1_compute": round(p1_compute_s, 2),
            "phase2_c1_screen": round(p2_c1_s, 2),
            "phase2_main": round(p2_s, 2),
            "phase3": round(p3_s, 2),
            "post_fsc": post_only_s,
            "phase2_phase3_post_wall": round(float(p23_post_wall_s), 2),
            "model_6j6k": float(fit_res["wall_s"]),
            "total_end_to_end": round(float(total_wall_s), 2),
        },
        "retained_disk_mib": disk_mib,
    }


def _metric_stats(vals: list[float]) -> dict | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return None
    arr = np.asarray(clean, dtype=np.float64)
    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    std_s = float(np.std(arr, ddof=1)) if len(arr) >= 2 else 0.0
    return {
        "n": int(len(arr)),
        "mean": round(float(np.mean(arr)), 5),
        "std": round(std_s, 5),
        "median": round(float(med), 5),
        "q25": round(float(q25), 5),
        "q75": round(float(q75), 5),
        "iqr": round(float(q75 - q25), 5),
        "min": round(float(np.min(arr)), 5),
        "max": round(float(np.max(arr)), 5),
    }


def _write_incremental_summaries(panel_dir: pathlib.Path, rows: list[dict], fp: str) -> None:
    completed = [r for r in rows if r.get("status") == "completed"]
    failed = [r for r in rows if r.get("status") != "completed"]

    tracked_metrics = {
        "corrected_fsc0143_phase2_A": [r.get("corrected_fsc0143_phase2_A") for r in completed],
        "corrected_fsc0143_native_A": [r.get("corrected_fsc0143_native_A") for r in completed],
        "corrected_fsc0143_padded_A": [r.get("corrected_fsc0143_padded_A") for r in completed],
        "fsc_true_05_native_A": [r.get("fsc_true_05_native_A") for r in completed],
        "fsc_true_0143_native_A": [r.get("fsc_true_0143_native_A") for r in completed],
        "unmasked_fsc0143_native_A": [r.get("unmasked_fsc0143_native_A") for r in completed],
        "cc_mask": [r.get("cc_mask") for r in completed],
        "map_model_fsc05_A": [r.get("map_model_fsc05_A") for r in completed],
        "map_model_fsc0143_A": [r.get("map_model_fsc0143_A") for r in completed],
        "arom_median_cc": [r.get("arom_median_cc") for r in completed],
        "stage0_only_s": [r.get("wall_seconds", {}).get("stage0_only") for r in completed],
        "phase1_wall_s": [r.get("wall_seconds", {}).get("phase1_wall") for r in completed],
        "phase2_c1_screen_s": [r.get("wall_seconds", {}).get("phase2_c1_screen") for r in completed],
        "phase2_main_s": [r.get("wall_seconds", {}).get("phase2_main") for r in completed],
        "phase3_s": [r.get("wall_seconds", {}).get("phase3") for r in completed],
        "model_6j6k_s": [r.get("wall_seconds", {}).get("model_6j6k") for r in completed],
        "total_end_to_end_s": [r.get("wall_seconds", {}).get("total_end_to_end") for r in completed],
        "retained_disk_mib": [r.get("retained_disk_mib") for r in completed],
    }
    agg = {k: _metric_stats(v) for k, v in tracked_metrics.items()}
    sym_counts: dict[str, int] = {}
    route_counts: dict[str, int] = {}
    winner_counts: dict[str, int] = {}
    is_k2 = any(r.get("arm") == K2_ARM for r in rows)
    if is_k2:
        tracked_metrics["fsc_6a_winner"] = [r.get("pilot_selection", {}).get("winner_fsc_6a") for r in completed]
        tracked_metrics["fsc_6a_pilot_a"] = [r.get("pilot_selection", {}).get("score_a_fsc_6a") for r in completed]
        tracked_metrics["fsc_6a_pilot_b"] = [r.get("pilot_selection", {}).get("score_b_fsc_6a") for r in completed]
        tracked_metrics["k2_incremental_wall_s"] = [r.get("pilot_selection", {}).get("k2_incremental_wall_s") for r in completed]
        agg = {k: _metric_stats(v) for k, v in tracked_metrics.items()}
    for r in completed:
        sg = str(r.get("selected_symmetry"))
        rt = str(r.get("p1_route"))
        sym_counts[sg] = sym_counts.get(sg, 0) + 1
        route_counts[rt] = route_counts.get(rt, 0) + 1
        if "pilot_selection" in r:
            wp = str(r["pilot_selection"].get("winner_pilot"))
            winner_counts[wp] = winner_counts.get(wp, 0) + 1

    summary_payload = {
        "updated_at_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol_fingerprint": fp,
        "arm": "stage0_v4_size_informed_52kda_2start_k2" if is_k2 else "stage0_v4_size_informed_52kda",
        "mass_kda": MASS_KDA,
        "k_starts": 2 if is_k2 else 1,
        "autosym_min_cross_gate": 0.1,
        "locked_model_eval_input": "phase3/final.mrc",
        "target_seeds": len(SEEDS_20),
        "attempted_so_far": len(rows),
        "completed_count": len(completed),
        "failed_count": len(failed),
        "symmetry_counts": sym_counts,
        "p1_route_counts": route_counts,
        "winner_pilot_counts": winner_counts if is_k2 else None,
        "aggregate_stats": agg,
        "rows": rows,
    }
    _atomic_write_json(panel_dir / "summary_20seed_52kda_full_p123.json", summary_payload)

    # Incremental TSV
    tsv_cols = [
        "seed_index", "seed", "status", "winner_pilot", "winner_p1_seed", "fsc_6a_a", "fsc_6a_b",
        "p1_route", "selected_symmetry", "symmetry_source",
        "corrected_fsc0143_native_A", "corrected_fsc0143_padded_A", "fsc_true_0143_native_A",
        "fsc_true_05_native_A", "hand", "cc_mask", "map_model_fsc05_A", "map_model_fsc0143_A",
        "stage0_s", "p1_s", "p2_c1_s", "p2_s", "p3_s", "model_s", "total_s", "disk_mib",
    ]
    tsv_lines = ["\t".join(tsv_cols)]
    for r in rows:
        ws = r.get("wall_seconds", {})
        ps = r.get("pilot_selection", {})
        vals = [
            r.get("seed_index"), r.get("seed"), r.get("status"),
            ps.get("winner_pilot"), ps.get("winner_p1_seed"), ps.get("score_a_fsc_6a"), ps.get("score_b_fsc_6a"),
            r.get("p1_route"), r.get("selected_symmetry"), r.get("symmetry_source"),
            r.get("corrected_fsc0143_native_A"), r.get("corrected_fsc0143_padded_A"),
            r.get("fsc_true_0143_native_A"), r.get("fsc_true_05_native_A"),
            r.get("hand"), r.get("cc_mask"), r.get("map_model_fsc05_A"), r.get("map_model_fsc0143_A"),
            ws.get("stage0_only"), ws.get("phase1_wall"), ws.get("phase2_c1_screen"),
            ws.get("phase2_main"), ws.get("phase3"), ws.get("model_6j6k"),
            ws.get("total_end_to_end"), r.get("retained_disk_mib"),
        ]
        tsv_lines.append("\t".join("" if v is None else str(v) for v in vals))
    tmp_tsv = panel_dir / "summary_20seed_52kda_full_p123.tsv.tmp"
    tmp_tsv.write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")
    tmp_tsv.replace(panel_dir / "summary_20seed_52kda_full_p123.tsv")

    # Incremental Markdown table
    def _f(val, nd: int = 3) -> str:
        if val is None or (isinstance(val, float) and not math.isfinite(val)):
            return "—"
        return f"{float(val):.{nd}f}"

    md = [
        f"# EMPIAR-10335 `size_informed_52kda` 20-Seed End-to-End Summary (`{len(rows)}/{len(SEEDS_20)}` attempted, `{len(completed)}` completed)",
        "",
        f"- Updated: `{summary_payload['updated_at_local']}`",
        f"- Frozen protocol fingerprint: `{fp}`",
        f"- Locked 6J6K evaluation input: `phase3/final.mrc`",
        "",
        "## Per-Seed Incremental Results",
        "",
        "| # | Seed | Status | Route / Sym | Corr FSC 0.143 (nat / pad, Å) | Unmasked FSC_true (0.5 / 0.143, Å) | Hand | CC_mask | Map-Model FSC (0.5 / 0.143, Å) | S0 / P1 / P2 / P3 / Total (s) | Disk (MiB) |",
        "|---:|---:|---|---|---|---|---:|---:|---|---|---:|",
    ]
    for r in rows:
        if r.get("status") != "completed":
            md.append(f"| {r.get('seed_index')} | `{r.get('seed')}` | `{r.get('status')}` | — | — | — | — | — | — | — | {_f(r.get('retained_disk_mib'), 2)} |")
            continue
        ws = r["wall_seconds"]
        ps = r.get("pilot_selection")
        p2_tot = float(ws.get("phase2_c1_screen", 0.0)) + float(ws.get("phase2_main", 0.0))
        sym_cell = f"`{r['selected_symmetry']}` (`{r['symmetry_source']}`)"
        if ps:
            sym_cell = f"`{r['selected_symmetry']}` (win=`{ps['winner_pilot']}`, FSC6A=`{_f(ps['score_a_fsc_6a'], 4)}` vs `{_f(ps['score_b_fsc_6a'], 4)}`)"
        md.append(
            f"| {r['seed_index']} | `{r['seed']}` | `ok` | {sym_cell} | "
            f"`{_f(r['corrected_fsc0143_native_A'])}` / `{_f(r['corrected_fsc0143_padded_A'])}` | "
            f"`{_f(r['fsc_true_05_native_A'])}` / `{_f(r['fsc_true_0143_native_A'])}` | "
            f"`{r['hand']:+d}` | `{_f(r['cc_mask'], 4)}` | "
            f"`{_f(r['map_model_fsc05_A'])}` / `{_f(r['map_model_fsc0143_A'])}` | "
            f"`{_f(ws['stage0_only'], 1)}` / `{_f(ws['phase1_wall'], 1)}` / `{p2_tot:.1f}` / `{_f(ws['phase3'], 1)}` / `{_f(ws['total_end_to_end'], 1)}` | "
            f"`{_f(r['retained_disk_mib'], 2)}` |"
        )

    md.extend([
        "",
        "## Aggregate Statistics Across Completed Seeds",
        "",
        "| Metric | N | Mean | Std (ddof=1) | Median | IQR (Q75 - Q25) | Min | Max |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for k, st in agg.items():
        if st is None:
            continue
        md.append(
            f"| `{k}` | {st['n']} | `{st['mean']:.4f}` | `{st['std']:.4f}` | `{st['median']:.4f}` | `{st['iqr']:.4f}` | `{st['min']:.4f}` | `{st['max']:.4f}` |"
        )
    tmp_md = panel_dir / "summary_20seed_52kda_full_p123.md.tmp"
    tmp_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    tmp_md.replace(panel_dir / "summary_20seed_52kda_full_p123.md")


def _ingest_existing_seed1_if_available(
    existing_seed1_dir: pathlib.Path | None,
    panel_dir: pathlib.Path,
    rows_dir: pathlib.Path,
    fp: str,
) -> None:
    seed1 = int(SEEDS_20[0])
    row1_path = rows_dir / f"seed_{seed1}.json"
    if row1_path.is_file():
        return
    dest_dir = panel_dir / f"seed_{seed1}"
    src_dir = dest_dir if dest_dir.is_dir() else existing_seed1_dir
    if src_dir is None or not src_dir.is_dir():
        return

    s0_json = src_dir / "stage0_v4" / "stage0_v4_summary.json"
    post_json = src_dir / "phase3" / "postprocess" / "summary.json"
    final_mrc = src_dir / "phase3" / "final.mrc"
    times_json = src_dir / "pipeline_wall_times.json"
    if not (s0_json.is_file() and post_json.is_file() and final_mrc.is_file() and times_json.is_file()):
        return

    s0_meta = json.loads(s0_json.read_text(encoding="utf-8"))
    if s0_meta.get("protocol_fingerprint") != fp or int(s0_meta.get("seed", -1)) != seed1 or float(s0_meta.get("mass_kda", -1.0)) != MASS_KDA:
        raise RuntimeError("Existing seed 1 workspace does not match frozen protocol fingerprint or seed/mass")

    if src_dir != dest_dir:
        shutil.move(str(src_dir), str(dest_dir))

    times_meta = json.loads((dest_dir / "pipeline_wall_times.json").read_text(encoding="utf-8-sig"))
    ws_old = times_meta["wall_seconds"]
    fit_res = eval_final_mrc_6j6k(dest_dir)
    disk_mib = prune_workspace_keep_final_only(dest_dir)
    total_adj = float(ws_old["stage0_prepare"]) + float(ws_old["phase1"]) + float(ws_old["phase2_phase3_post"]) + float(fit_res["wall_s"])
    row1 = _collect_seed_row(
        dest_dir,
        seed_idx=1,
        seed=seed1,
        fp=fp,
        p1_route=str(times_meta["p1_route"]),
        fit_res=fit_res,
        stage0_prep_wall_s=float(ws_old["stage0_prepare"]),
        p1_wall_s=float(ws_old["phase1"]),
        p23_post_wall_s=float(ws_old["phase2_phase3_post"]),
        total_wall_s=total_adj,
        disk_mib=disk_mib,
    )
    _atomic_write_json(row1_path, row1)
    print(
        f"[INGEST SEED 1] seed={seed1} sym={row1['selected_symmetry']} corr_fsc143={row1['corrected_fsc0143_native_A']:.3f}A "
        f"cc_mask={row1['cc_mask']:.4f} fsc05={row1['map_model_fsc05_A']:.3f}A disk={disk_mib:.2f}MiB",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--panel-dir",
        type=pathlib.Path,
        default=DATA / "overnight_20261229" / "panel_20seed_52kda_gate01_s101",
    )
    ap.add_argument(
        "--ingest-seed1-dir",
        type=pathlib.Path,
        default=None,
    )
    ap.add_argument(
        "--two-start-from-pilot-a",
        type=pathlib.Path,
        default=None,
        help="Reuse completed Pilot A (seed=s) panel dir and run Pilot B (seed=s+1000) with Pass-2 6.0 A cross-half FSC selection.",
    )
    ap.add_argument(
        "--blind-dir",
        type=pathlib.Path,
        default=BLIND_DIR,
        help="Directory containing sanitized blind spectra.npy, ctf.npy, and half_ids.npy.",
    )
    ap.add_argument(
        "--pdb",
        type=pathlib.Path,
        default=PDB_6J6K_REF,
        help="External PDB 6J6K path opened only after phase3/final.mrc is frozen.",
    )
    ap.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Optional subset of seeds (e.g. --seeds 10335103); defaults to all 20 seeds (10335101..10335120).",
    )
    args = ap.parse_args()

    blind_dir = args.blind_dir.expanduser().resolve()
    pdb_path = args.pdb.expanduser().resolve()
    active_seeds = tuple(int(s) for s in args.seeds) if args.seeds is not None else SEEDS_20
    if not active_seeds or len(set(active_seeds)) != len(active_seeds):
        raise ValueError("--seeds must specify distinct integers")
    fp = _verify_frozen_code(pdb_path=pdb_path)
    pilot_a_dir = args.two_start_from_pilot_a.expanduser().resolve() if args.two_start_from_pilot_a is not None else None
    panel_dir = args.panel_dir.expanduser().resolve()
    if pilot_a_dir is not None and pilot_a_dir == panel_dir:
        raise ValueError("--panel-dir must differ from --two-start-from-pilot-a so Pilot A outputs remain untouched")
    rows_dir = panel_dir / "rows"
    fail_dir = panel_dir / "failure_logs"
    rows_dir.mkdir(parents=True, exist_ok=True)
    fail_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== FROZEN 20-SEED 52 kDa FULL PIPELINE START (fp={fp}) ===", flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("ROCm GPU is not visible in this process session")
    print(f"GPU={torch.cuda.get_device_name(0)} | PanelDir={panel_dir}", flush=True)

    is_k2 = pilot_a_dir is not None
    expected_arm = K2_ARM if is_k2 else K1_ARM
    pilot_a_cache: dict[int, tuple[dict, float]] = {}
    if is_k2:
        if args.ingest_seed1_dir is not None:
            raise ValueError("K=1 ingestion (--ingest-seed1-dir) is incompatible with K=2 mode")
        pilot_a_cache = {s: validate_pilot_a(pilot_a_dir, s, fp) for s in active_seeds}
    else:
        _ingest_existing_seed1_if_available(args.ingest_seed1_dir, panel_dir, rows_dir, fp)

    env = _child_env(panel_dir)
    py_exe = sys.executable
    rows_accum: list[dict] = []

    for idx0, seed in enumerate(active_seeds):
        seed_idx = idx0 + 1
        row_path = rows_dir / f"seed_{seed}.json"
        if row_path.is_file():
            existing = json.loads(row_path.read_text(encoding="utf-8"))
            validate_cached_row(existing, seed, fp, pilot_a_dir)
            rows_accum.append(existing)
            _write_incremental_summaries(panel_dir, rows_accum, fp)
            print(
                f"[RETAIN {seed_idx:02d}/20] seed={seed} status={existing.get('status')} sym={existing.get('selected_symmetry')} "
                f"corr_fsc143={existing.get('corrected_fsc0143_native_A')} cc_mask={existing.get('cc_mask')}",
                flush=True,
            )
            continue

        work_dir = panel_dir / f"seed_{seed}"
        work_b = panel_dir / f"_pilotB_{seed + PILOT_B_SEED_OFFSET}"
        for d_clean in (work_dir, work_b):
            if d_clean.exists():
                shutil.rmtree(d_clean, ignore_errors=True)

        print(f"\n--- [START {seed_idx:02d}/20] seed={seed} at {time.strftime('%Y-%m-%d %H:%M:%S')} ---", flush=True)
        t_seed0 = time.perf_counter()
        committed_row: dict | None = None
        try:
            pilot_sel = None
            if pilot_a_dir is None:
                # Single-start (K=1) full pipeline
                t_s0, _ = _run_subproc(
                    [
                        py_exe, str(SCRIPT_DIR / "prepare_stage0.py"),
                        "--blind-dir", str(blind_dir),
                        "--out-data", str(work_dir), "--mass-kda", "52.0", "--seed", str(seed),
                    ],
                    cwd=REPO,
                    env=env,
                    step_name="Stage0v4_prepare",
                )
                print(f"  [Seed {seed}] Step 1 Stage0+prep done in {t_s0:.2f}s", flush=True)

                t_p1, _ = _run_subproc(
                    [py_exe, str(SCRIPT_DIR / "_run_p1_seeded.py"), "--data", str(work_dir), "--seed", str(seed)],
                    cwd=REPO,
                    env=env,
                    step_name="Phase1_Q49",
                )
                _, route_out = _run_subproc(
                    [py_exe, str(REPRO_SCRIPTS_DIR / "check_p1_route.py"), str(work_dir)],
                    cwd=REPO,
                    env=env,
                    step_name="check_p1_route",
                )
                p1_route = [ln.strip() for ln in route_out.splitlines() if ln.strip()][-1]
                prune_phase1_intermediates(work_dir)
                print(f"  [Seed {seed}] Step 2 Phase1 done in {t_p1:.2f}s -> route={p1_route}", flush=True)

                if p1_route == "BRANCH_A_D2":
                    cmd_p23 = [py_exe, "-m", "benchmarks.cryoem.repro10335", "--data", str(work_dir), "--from-step", "p2", "--through", "post"]
                elif p1_route == "BRANCH_B_C1":
                    cmd_p23 = [py_exe, str(SCRIPT_DIR / "phase2_c1_autosym.py"), "--data", str(work_dir)]
                else:
                    raise RuntimeError(f"Unexpected Phase 1 route: {p1_route}")
                t_p23, _ = _run_subproc(cmd_p23, cwd=REPO, env=env, step_name=f"Phase2_3_Post({p1_route})")
                print(f"  [Seed {seed}] Step 3 Phase2+3+Post done in {t_p23:.2f}s", flush=True)
            else:
                # Two-start (K=2) mode: reuse Stage 0 shifts + Pilot A (`seed`) and run Pilot B (`seed + 1000`) to Pass 2 (6.0 A)
                seed_a, seed_b = pair_pilot_seeds(seed)
                src_a = pilot_a_dir / f"seed_{seed_a}"
                row_a, score_a = pilot_a_cache[seed_a]

                t_mat_b, _ = _run_subproc(
                    [
                        py_exe, str(SCRIPT_DIR / "prepare_stage0.py"),
                        "--blind-dir", str(blind_dir),
                        "--out-data", str(work_b), "--mass-kda", "52.0", "--seed", str(seed_a),
                        "--reuse-shifts-npy", str(src_a / "stage0_v4" / "chosen_shifts_yx_px.npy"),
                    ],
                    cwd=REPO,
                    env=env,
                    step_name="PilotB_reuse_stage0_shifts",
                )
                t_p1_b, _ = _run_subproc(
                    [py_exe, str(SCRIPT_DIR / "_run_p1_seeded.py"), "--data", str(work_b), "--seed", str(seed_b)],
                    cwd=REPO,
                    env=env,
                    step_name="PilotB_Phase1_Q49",
                )
                _, route_out_b = _run_subproc(
                    [py_exe, str(REPRO_SCRIPTS_DIR / "check_p1_route.py"), str(work_b)],
                    cwd=REPO,
                    env=env,
                    step_name="PilotB_check_p1_route",
                )
                p1_route_b = [ln.strip() for ln in route_out_b.splitlines() if ln.strip()][-1]
                if p1_route_b not in {"BRANCH_A_D2", "BRANCH_B_C1"}:
                    raise RuntimeError(f"Unexpected Pilot B route: {p1_route_b}")
                prune_phase1_intermediates(work_b)

                t_c1p2_b, _ = _run_subproc(
                    [py_exe, str(SCRIPT_DIR / "phase2_c1_autosym.py"), "--data", str(work_b), "--stop-after-c1-pass2"],
                    cwd=REPO,
                    env=env,
                    step_name=f"PilotB_C1Pass12({p1_route_b})",
                )
                score_b = extract_c1_pass2_fsc_6a(work_b / "phase2_c1_screen" / "c1_trajectory.json")
                winner_pilot = choose_pilot_by_fsc_6a(score_a, score_b)
                print(
                    f"  [Seed {seed_a}] Pass-2 6.0 A FSC (shell {SHELL_6A}): PilotA={score_a:.4f} vs PilotB={score_b:.4f} "
                    f"(B screen={t_mat_b + t_p1_b + t_c1p2_b:.1f}s, routeB={p1_route_b}) -> WINNER=Pilot {winner_pilot}",
                    flush=True,
                )

                ws_a = row_a["wall_seconds"]
                t_s0 = float(ws_a["stage0_prepare"])
                if winner_pilot == "A":
                    shutil.rmtree(work_b, ignore_errors=True)
                    shutil.copytree(src_a, work_dir)
                    p1_route = str(row_a["p1_route"])
                    t_p1 = float(ws_a["phase1_wall"])
                    t_p23 = float(ws_a["phase2_phase3_post_wall"])
                    t_resume_b = 0.0
                    winner_p1_seed = seed_a
                else:
                    t_resume_b, _ = _run_subproc(
                        [py_exe, str(SCRIPT_DIR / "phase2_c1_autosym.py"), "--data", str(work_b), "--resume-after-c1-pass2"],
                        cwd=REPO,
                        env=env,
                        step_name="PilotB_Resume_P23_Post",
                    )
                    t_p23 = round(t_c1p2_b + t_resume_b, 2)
                    shutil.move(str(work_b), str(work_dir))
                    p1_route = p1_route_b
                    t_p1 = t_p1_b
                    winner_p1_seed = seed_b

                pilot_sel = {
                    "k_starts": 2,
                    "seed_a": seed_a,
                    "seed_b": seed_b,
                    "cutoff_A": PASS2_CUTOFF_A,
                    "shell_6a": SHELL_6A,
                    "score_a_fsc_6a": round(score_a, 6),
                    "score_b_fsc_6a": round(score_b, 6),
                    "winner_pilot": winner_pilot,
                    "winner_p1_seed": winner_p1_seed,
                    "winner_fsc_6a": round(score_a if winner_pilot == "A" else score_b, 6),
                    "p1_route_a": str(row_a["p1_route"]),
                    "p1_route_b": p1_route_b,
                    "pilot_a_single_start_symmetry": row_a.get("selected_symmetry"),
                    "pilot_b_materialize_s": t_mat_b,
                    "pilot_b_p1_s": t_p1_b,
                    "pilot_b_c1_pass12_s": t_c1p2_b,
                    "pilot_b_resume_p23_post_s": round(t_resume_b, 2),
                }

            # 4. Locked 6J6K evaluation directly on `phase3/final.mrc`
            fit_res = eval_final_mrc_6j6k(work_dir, pdb_path=pdb_path)
            incr_s = round(time.perf_counter() - t_seed0, 2)
            if pilot_sel is not None:
                ws_a = row_a["wall_seconds"]
                c1p12_a = float(ws_a.get("phase2_c1_screen", 0.0))
                rem_win = max(0.0, float(ws_a["phase2_phase3_post_wall"]) - c1p12_a) if pilot_sel["winner_pilot"] == "A" else pilot_sel["pilot_b_resume_p23_post_s"]
                total_s = round(
                    t_s0 + float(ws_a["phase1_wall"]) + c1p12_a + pilot_sel["pilot_b_p1_s"] + pilot_sel["pilot_b_c1_pass12_s"] + rem_win + float(fit_res["wall_s"]),
                    2,
                )
                pilot_sel["k2_incremental_wall_s"] = incr_s
                pilot_sel["k2_full_2start_equiv_wall_s"] = total_s
                _atomic_write_json(work_dir / "pilot_selection.json", pilot_sel)
            else:
                total_s = incr_s
            disk_mib = prune_workspace_keep_final_only(work_dir)

            row = _collect_seed_row(
                work_dir,
                seed_idx=seed_idx,
                seed=seed,
                fp=fp,
                p1_route=p1_route,
                fit_res=fit_res,
                stage0_prep_wall_s=t_s0,
                p1_wall_s=t_p1,
                p23_post_wall_s=t_p23,
                total_wall_s=total_s,
                disk_mib=disk_mib,
            )
            row["arm"] = expected_arm
            if is_k2:
                row["pilot_a_dir"] = str(pilot_a_dir)
            if pilot_sel is not None:
                row["pilot_selection"] = pilot_sel
            committed_row = row
            cf_str = "None" if row["corrected_fsc0143_native_A"] is None else f"{row['corrected_fsc0143_native_A']:.3f}A"
            ft_str = "None" if row["fsc_true_0143_native_A"] is None else f"{row['fsc_true_0143_native_A']:.3f}A"
            mm_str = "None" if row["map_model_fsc05_A"] is None else f"{row['map_model_fsc05_A']:.3f}A"
            print(
                f"  [DONE {seed_idx:02d}/20] seed={seed} | sym={row['selected_symmetry']} | "
                f"corr_FSC143={cf_str} | FSC_true143={ft_str} | "
                f"CC_mask={row['cc_mask']:.4f} | MapModel_FSC05={mm_str} | "
                f"total={total_s:.1f}s | disk={disk_mib:.2f}MiB",
                flush=True,
            )
        except Exception as exc:
            tb = traceback.format_exc()
            (fail_dir / f"seed_{seed}.log").write_text(tb, encoding="utf-8")
            disk_mib = prune_workspace_keep_final_only(work_dir)
            fail_row = {
                "seed_index": int(seed_idx),
                "seed": int(seed),
                "protocol_fingerprint": fp,
                "arm": expected_arm,
                "mass_kda": MASS_KDA,
                "status": "failed",
                "error": f"{type(exc).__name__}: {str(exc)[:500]}",
                "wall_seconds": {"total_end_to_end": round(time.perf_counter() - t_seed0, 2)},
                "retained_disk_mib": disk_mib,
            }
            if is_k2:
                fail_row["pilot_a_dir"] = str(pilot_a_dir)
            committed_row = fail_row
            print(f"  [FAIL {seed_idx:02d}/20] seed={seed} logged to failure_logs/seed_{seed}.log and continuing: {exc}", flush=True)
        finally:
            if work_b.exists():
                shutil.rmtree(work_b, ignore_errors=True)
            prune_workspace_keep_final_only(work_dir)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if committed_row is not None:
            _atomic_write_json(row_path, committed_row)
            rows_accum.append(committed_row)
            _write_incremental_summaries(panel_dir, rows_accum, fp)

    _write_incremental_summaries(panel_dir, rows_accum, fp)
    done_flag = panel_dir / "ALL_20_SEEDS_DONE.flag"
    complete = (
        tuple(r["seed"] for r in rows_accum) == active_seeds
        and all(r.get("status") == "completed" and r.get("arm") == expected_arm for r in rows_accum)
    )
    if not complete:
        done_flag.unlink(missing_ok=True)
        print("=== PANEL INCOMPLETE ===", flush=True)
        return 1
    if active_seeds == SEEDS_20:
        done_flag.write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n", encoding="utf-8")
        print("=== ALL 20 SEEDS FINISHED ===", flush=True)
    else:
        print(f"=== COMPLETED {len(active_seeds)} REQUESTED SEED(S) ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
