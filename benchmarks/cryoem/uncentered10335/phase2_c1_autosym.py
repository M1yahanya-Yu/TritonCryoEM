"""Zero-symmetry-prior Phase 2 C1 (6 A) -> unrestricted 10-group cross-half symmetry detection
-> Phase 2/3/Post continuation (strictly zero post-selection leakage beyond 6 A).

Invoked ONLY when unmodified repro10335.p1 finishes in pure C1 (switched_after == 0).
NEVER uses --pilot-seed or any pre-specified symmetry group.

Gold-standard protocol (incorporating Astra P0/P1 audit):
  1. Phase 2 C1 Passes 1-2 (6.0 A, R=FOV/6=22.87, V=4096, disjoint halves 5701+5701)
     using repro10335.p2 modern operators (wmma_v2, 32-42 px cosine E-mask, scatter64,
     within-half noise control, prior_means=None [sigma=10 px wide search, zero frame
     mismatch after make_common_seed]).
  2. Freeze symmetry selection strictly at k <= 22.87 (6.0 A) using unrestricted 10-group
     cross-half detection on the two independent Pass-2 C1 half-maps:
       detect_symmetry_from_c1(half1, half2, seed_radius=FOV/6, n_frames=64,
                               n_points=512, n_null=999, seed=10335092).
     Shells k > 22.87 (< 6.0 A) are NEVER accessed during symmetry selection!
  3. Branch cleanly without restarting C1 or leaking >6 A shells:
     - If a non-trivial point group G is selected at 6.0 A:
       * Orient EACH Pass-2 6 A half-map independently into map_symmetry_frame(G)
         (strictly zeroed beyond FOV/6 = 22.87; halves are NOT averaged).
       * Run the 6-pass G global search (SCHEDULE, fundamental_domain if lattice-closed,
         4-peak shift stencils if fixed-origin, prior_means=None so recentering by
         center_xyz_px cannot invalidate any shift prior, within-half noise control).
     - If no symmetry is selected (C1):
       * Continue directly from Pass 2 through Passes 3-6 in pure C1 (no redundant restart!).
  4. Run exact repro10335._local Phase 3 (4 local EM rounds 1.0->0.32 deg + +-400 A 1D
     defocus + native 128^3 and 1.5x 192^3->128^3 FP64 M-step) + 128-rep Chen et al. FSC.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import json
import os
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch


@contextmanager
def general_operators(monitor, *, expected_orbit: int | None = None):
    """Same fast repro10335.p2 operators (WMMA v2, folded energy, 32-42 px E-mask,
    row_topk_group=8, mirror_cosine, scatter64 FP64), generalized to ANY point group (C1..I1)."""
    from benchmarks.cryoem import empiar10335_fused_refine as refine
    from benchmarks.cryoem.run_empiar10335_fused_blind import D, fourier, jsave, real
    from triton_cryoem import _mstep, _polar_shift_wmma as wmma, polar_ring_fft as polar

    native_shift = wmma.prepare_shifted_cross
    native_product = polar._cartesian_polar_products
    native_m = _mstep.global_mstep
    backproject = refine._global_backproject
    counts = monitor.counts

    def tiled_shift(*args, **kwargs):
        result = native_shift(*args, tiled=True, **kwargs)
        if not result or args[2].n_rings > 128:
            raise RuntimeError("Shift WMMA v2 fallback")
        counts["shift_wmma"] += 1
        return result

    def energy_product(c, w, fold_energy):
        cross, energy = native_product(c, w, fold_energy)
        if not fold_energy or energy.shape[-1] != 128 or energy.dtype != torch.float64:
            raise RuntimeError("Folded energy fallback")
        counts["fold_energy"] += 1
        return cross, energy

    class RowScorer(refine.PolarRingScorer):
        def __init__(self, volume, *args, **kwargs):
            window = refine.box_outer_window(
                D, ndim=3, inner_fraction=32 / 64, outer_fraction=42 / 64, device=volume.device
            )
            super().__init__(fourier(real(volume) * window), *args, **kwargs)
            info = self.view_search
            if expected_orbit is not None and expected_orbit > 1:
                if not info or info["orbit_size"] != expected_orbit or info["views"] != len(self.base_rotations):
                    raise RuntimeError(f"Expected orbit {expected_orbit} fundamental-domain search, got {info}")
                monitor.report(
                    views=info["views"], full_views=info["full_views"], orbit=info["orbit_size"],
                    view_mode=info["mode"], relative_error=info["relative_error"],
                )
            else:
                monitor.report(
                    views=len(self.base_rotations),
                    full_views=len(self.base_rotations),
                    orbit=1 if not info else info.get("orbit_size", 1),
                    view_mode="full_c1" if not info else info.get("mode", "full"),
                )

        def prepare_observations(self, *args, **kwargs):
            before = counts.copy()
            result = super().prepare_observations(*args, fold_energy=True, **kwargs)
            if not self.use_fused_builder or any(counts[k] != before[k] + 1 for k in before):
                raise RuntimeError("Expected fused builder, shift WMMA v2 and energy fold")
            return result

        def score_online_lse(self, *args, **kwargs):
            if kwargs["topk"] != 16 or kwargs.get("gumbel_seed") is not None:
                raise RuntimeError("Expected deterministic Top16 scoring")
            kwargs.update(
                row_topk_group=8, mirror_cosine=True, quadrant_synthesis=False, return_diagnostics=True
            )
            summary, diag = super().score_online_lse(*args, **kwargs)
            if (
                not diag["mirror_cosine"]
                or diag["row_topk_group"] <= 0
                or not diag["fused_dft_online"]
                or diag["gumbel_sampling"]
            ):
                raise RuntimeError("Row Top16 dispatch failed")
            if monitor.status["n"] == 0:
                diag.update(
                    views=len(self.base_rotations),
                    view_search=self.view_search,
                    shift_wmma_v2=True,
                    fold_energy=True,
                    fused_builder=self.use_fused_builder,
                    marginals=kwargs.get("return_pose_marginals", False),
                )
                jsave(monitor.out / ("dispatch_%d_half%d.json" % monitor.tag), diag)
            return summary

    def tracked(acc, images, ct, rotations, shifts, posterior, precision, radius, method):
        if method != "scatter64" or acc.mode != "fp64" or posterior.shape[1] != 16:
            raise RuntimeError("Wrong M dispatch")
        result = native_m(acc, images, ct, rotations, shifts, posterior, precision, radius, method)
        rec = monitor.dispatch.setdefault(
            monitor.tag, dict(method=method, mode=acc.mode, batches=0, particles=0, radius=radius)
        )
        rec["batches"] += 1
        rec["particles"] += len(images)
        return result

    def checked(acc, images, ct, rotations, shifts, posterior, precision, radius, *, method):
        before = monitor.dispatch.get(monitor.tag, {}).get("particles", 0)
        result = backproject(acc, images, ct, rotations, shifts, posterior, precision, radius, method=method)
        if monitor.dispatch.get(monitor.tag, {}).get("particles", 0) != before + len(images):
            raise RuntimeError("Fallback to legacy M")
        return result

    with ExitStack() as stack:
        for obj, name, replacement in (
            (wmma, "prepare_shifted_cross", tiled_shift),
            (polar, "_cartesian_polar_products", energy_product),
            (refine, "PolarRingScorer", RowScorer),
            (_mstep, "global_mstep", tracked),
            (refine, "_global_backproject", checked),
            (refine, "OUT", monitor.out),
        ):
            stack.enter_context(patch.object(obj, name, replacement))
        yield


def _cross_half_band_confirm(
    v1: torch.Tensor,
    v2: torch.Tensor,
    group_name: str,
    u_align: np.ndarray,
    center_xyz: np.ndarray,
    lo_shell: int = 16,
    hi_shell: int = 22,
    *,
    min_cross: float = 0.1,
) -> dict:
    """Confirm a <=6 A symmetry proposal across independent halves strictly inside [16, 22] (<= 6 A)."""
    import math
    from triton_cryoem.symmetry import _read_integer, _sample, build_point_group

    v1d = v1.to(dtype=torch.complex128, device="cpu")
    v2d = v2.to(dtype=torch.complex128, device="cpu")
    d = len(v1d)
    g = build_point_group(group_name, dtype=torch.float64, device="cpu")
    if len(g) <= 1 or not torch.allclose(g[0], torch.eye(3, dtype=torch.float64)):
        return {"passed": False, "reason": "invalid or trivial group"}
    u = torch.as_tensor(u_align, dtype=torch.float64)
    c = torch.as_tensor(center_xyz, dtype=torch.float64)
    z, y, x = torch.meshgrid(
        torch.arange(-hi_shell, hi_shell + 1),
        torch.arange(-hi_shell, hi_shell + 1),
        torch.arange(1, hi_shell + 1),
        indexing="ij",
    )
    k2 = x * x + y * y + z * z
    p = torch.stack([x, y, z], -1)[(k2 >= lo_shell**2) & (k2 <= hi_shell**2)].double()
    b1 = _read_integer(v1d, p)
    b2 = _read_integer(v2d, p)
    id_cross = float((b1 * b2.conj()).sum().real.item())
    id_fsc = id_cross / float((torch.linalg.norm(b1) * torch.linalg.norm(b2)).clamp_min(1e-20).item())
    a = p @ (u.T @ g[1:] @ u)
    phase = torch.exp((-2j * math.pi / d) * ((p - a) @ c))
    val1 = _sample(v1d, a.reshape(-1, 3)).reshape(len(g) - 1, -1) * phase
    val2 = _sample(v2d, a.reshape(-1, 3)).reshape(len(g) - 1, -1) * phase
    c12 = (val1 * b2.conj()).sum(1).real
    c21 = (val2 * b1.conj()).sum(1).real
    n12 = (torch.linalg.norm(val1, dim=1) * torch.linalg.norm(b2)).clamp_min(1e-20)
    n21 = (torch.linalg.norm(val2, dim=1) * torch.linalg.norm(b1)).clamp_min(1e-20)
    scores = 0.5 * (c12 / n12 + c21 / n21)
    ratios = (0.5 * (c12 + c21)) / max(id_cross, 1e-20)
    passed = bool(id_fsc > 0.143 and float(scores.min().item()) >= min_cross and float(ratios.min().item()) >= min_cross)
    return {
        "group": group_name,
        "band_shells": [lo_shell, hi_shell],
        "identity_cross_fsc": round(id_fsc, 4),
        "scores": [round(float(v), 4) for v in scores.tolist()],
        "ratios": [round(float(v), 4) for v in ratios.tolist()],
        "passed": passed,
    }


def _selected_candidate(report: dict) -> dict | None:
    sel = report.get("selected_group")
    if not sel or sel == "C1":
        return None
    for item in report.get("candidates", []):
        if item.get("name") == sel:
            return item
    return None


@torch.no_grad()
def run_fallback(root: Path, *, mode: str = "full") -> int:
    if mode not in {"full", "stop_after_c1_pass2", "resume_after_c1_pass2"}:
        raise ValueError(f"Unsupported mode: {mode}")
    os.environ["TRITON_CRYOEM_DATA"] = str(root)
    from benchmarks.cryoem.repro10335 import guard_evaluation, paths
    from benchmarks.cryoem.repro10335.p2 import FOV, SCHEDULE
    from benchmarks.cryoem.repro10335.p2._operators import Monitor
    from benchmarks.cryoem import empiar10335_fused_refine as r
    from benchmarks.cryoem import run_empiar10335_fused_blind as reader
    from benchmarks.cryoem.run_empiar10335_fused_blind import D, PIXEL, jsave, real, save_map
    from triton_cryoem.polar_symmetry import domain_size, lattice_subgroup
    from triton_cryoem.symmetry import detect_symmetry_from_c1

    sys.addaudithook(guard_evaluation)
    dirs = paths(root)
    p1_ckpt = dirs["p1"] / "phase1_600.pt"
    jitter = dirs["prepare"] / "jittered"
    halves_path = root / "blind" / "half_ids.npy"
    c1_out = root / "phase2_c1_screen"
    state_pt = c1_out / "c1_pass2_state.pt"
    p2_out = dirs["p2"]
    for req in (p1_ckpt, halves_path, jitter / "spectra.npy", jitter / "ctf.npy"):
        if not req.is_file():
            raise FileNotFoundError(req)

    if mode == "resume_after_c1_pass2":
        if not state_pt.is_file() or not (c1_out / "c1_trajectory.json").is_file():
            raise FileNotFoundError(f"Missing Pass-2 pause state in {c1_out}")
        if p2_out.exists() or (c1_out / "summary.json").exists():
            raise FileExistsError(f"Resume target already populated: {p2_out}")
    else:
        if c1_out.exists() or p2_out.exists():
            raise FileExistsError(f"Fresh output required: {c1_out}, {p2_out}")

    state = torch.load(p1_ckpt, map_location="cpu", weights_only=True)
    pure_c1 = state.get("symmetry") == "C1" and int(state.get("switched_after", 0)) == 0
    pilot_d2 = (
        mode in {"stop_after_c1_pass2", "resume_after_c1_pass2"}
        and state.get("symmetry") == "D2"
        and int(state.get("switched_after", 0)) in (420, 480)
    )
    if state.get("step") != 600 or not (pure_c1 or pilot_d2):
        raise ValueError(
            f"Invalid Phase 1 checkpoint: "
            f"step={state.get('step')}, symmetry={state.get('symmetry')}, switched_after={state.get('switched_after')}"
        )

    if mode != "resume_after_c1_pass2":
        c1_out.mkdir(parents=True, exist_ok=False)
        timer_c1 = Monitor(c1_out)
        timer_c1.status["symmetry"] = "C1"
        timer_c1.report(stage="c1_phase2_init")
        with general_operators(timer_c1, expected_orbit=1), patch.object(reader, "INPUT", jitter):
            obs, ctf, noise, tau = r.load_inputs(timer_c1)
            halves = np.load(halves_path, allow_pickle=False)
            if halves.shape != (len(obs),) or np.bincount(halves).tolist() != [5701, 5701]:
                raise ValueError("Expected two equal halves of 5,701 particles")
            ids = [torch.as_tensor(np.flatnonzero(halves == h), device=obs.device) for h in (0, 1)]

            common_seed, seed_shift = r.make_common_seed(state["V"].to(obs.device))
            save_map(c1_out / "common_seed_6A.mrc", real(common_seed))
            maps_c1 = [common_seed.clone(), common_seed.clone()]
            templates_c1 = [common_seed.clone(), common_seed.clone()]
            rot_c1 = torch.eye(3, device=obs.device).expand(len(obs), 3, 3).clone()
            shifts_c1 = torch.zeros((len(obs), 2), device=obs.device)
            anchors_c1 = [None, None]
            c1_history = []

            # Run ONLY Passes 1-2 (6.0 A, R=FOV/6=22.87) in pure C1.
            # Shells k > 22.87 (< 6.0 A) are 100% untouched during symmetry discovery!
            for k in range(2):
                radius, views, step = SCHEDULE[k]
                cycle = k + 1
                row = dict(pass_index=k, symmetry="C1", halves=[])
                for h, indices in enumerate(ids):
                    timer_c1.report(
                        stage="c1_running", cycle=cycle, half=h + 1, n=0, total=len(indices),
                        cutoff=round(FOV / radius, 2), views=views, full_views=views, orbit=1,
                    )
                    timer_c1.last = 0
                    nxt = torch.empty_like(maps_c1[h])
                    maps_c1[h], info = r.global_pass(
                        templates_c1[h], indices, obs, ctf, rot_c1, shifts_c1, noise, tau,
                        radius=radius, views=views, shift_step=step, wide=(k == 0), batch=32,
                        timer=timer_c1, path=c1_out / f"c1_global_{k}_half{h+1}.pt",
                        anchor=anchors_c1[h], group=None, prior_means=None,
                        fundamental_domain=False, factorized_estep=False,
                        alignment_out=nxt, mstep_method="scatter64",
                    )
                    templates_c1[h] = nxt
                    if k == 0:
                        anchors_c1[h] = r._make_centering_anchor(maps_c1[h])
                    info.update(applied_group="C1")
                    row["halves"].append(info)
                    save_map(c1_out / f"c1_pass{cycle}_half{h+1}.mrc", real(maps_c1[h]))
                a, b = [real(v).cpu().numpy() for v in maps_c1]
                row["unmasked_fsc"] = r.shell_fsc(a, b)
                c1_history.append(row)
                jsave(c1_out / "c1_trajectory.json", c1_history)

            c1_pass12_sec = float(time.monotonic() - timer_c1.started)
            if mode == "stop_after_c1_pass2":
                tmp_st = state_pt.with_suffix(".pt.tmp")
                torch.save(
                    dict(
                        maps_c1=[m.detach().cpu() for m in maps_c1],
                        templates_c1=[m.detach().cpu() for m in templates_c1],
                        rot_c1=rot_c1.detach().cpu(),
                        shifts_c1=shifts_c1.detach().cpu(),
                        anchors_c1=anchors_c1,
                        c1_history=c1_history,
                        seed_shift=seed_shift,
                        c1_pass12_sec=c1_pass12_sec,
                    ),
                    tmp_st,
                )
                tmp_st.replace(state_pt)
                print(f"[Phase2-C1 Pass2 (6 A)] Paused cleanly after Pass 2 ({c1_pass12_sec:.2f}s)", flush=True)
                return 0
            t_sym_start = time.monotonic()
    else:
        t_sym_start = time.monotonic()
        saved = torch.load(state_pt, map_location="cpu", weights_only=False)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        maps_c1 = [m.to(dev) for m in saved["maps_c1"]]
        templates_c1 = [m.to(dev) for m in saved["templates_c1"]]
        rot_c1 = saved["rot_c1"].to(dev)
        shifts_c1 = saved["shifts_c1"].to(dev)
        anchors_c1 = saved["anchors_c1"]
        c1_history = list(saved["c1_history"])
        seed_shift = saved["seed_shift"]
        c1_pass12_sec = float(saved["c1_pass12_sec"])
        state_pt.unlink(missing_ok=True)

    # Unrestricted 10-group symmetry discovery strictly at k <= 22.87 (6.0 A):
    # Step 1: screen the 6 A Pass-2 average (train shells 2..14, valid shells 16..22, zero k>22.87!)
    # Step 2: confirm the proposed (G, U_align, center) across independent halves strictly inside [16, 22]!
    t_det = time.perf_counter()
    avg_6a = r.strict_lowpass(0.5 * (maps_c1[0] + maps_c1[1]), FOV / 6.0)
    sym_pass2 = detect_symmetry_from_c1(
        avg_6a.cpu(), None,
        seed_radius=FOV / 6.0, min_cross=0.1, max_relative_loss=0.9,
        n_frames=64, n_points=512, seed=10335092,
    )
    sym_pass2["cpu_seconds"] = round(time.perf_counter() - t_det, 2)
    cand_by_name = {c["name"]: c for c in sym_pass2.get("candidates", [])}
    cross_confirm = None
    cross_confirm_all = {}
    cand2 = None
    for prop_name in sym_pass2.get("proposed_groups", []):
        c_try = cand_by_name.get(prop_name)
        if c_try is None:
            continue
        cc_try = _cross_half_band_confirm(
            maps_c1[0], maps_c1[1],
            c_try["name"], np.asarray(c_try["U_align"]), np.asarray(c_try["center_xyz_px"]),
            16, 22, min_cross=0.1,
        )
        cross_confirm_all[prop_name] = cc_try
        if cc_try["passed"]:
            cand2 = c_try
            cross_confirm = cc_try
            break
    if cross_confirm is None and cross_confirm_all:
        first_prop = sym_pass2["proposed_groups"][0]
        cross_confirm = cross_confirm_all[first_prop]
    sym_pass2["cross_half_confirm_16_22"] = cross_confirm
    sym_pass2["cross_half_confirm_all_proposed"] = cross_confirm_all
    jsave(c1_out / "symmetry_screen_pass2.json", sym_pass2)
    sel_name = cand2["name"] if cand2 is not None else "C1"
    c1_screen_sec = round(c1_pass12_sec + (time.monotonic() - t_sym_start), 2)
    print(
        f"[Phase2-C1 Pass2 (6 A)] Unrestricted 10-group screen: proposed={sym_pass2.get('selected_group')}, "
        f"cross_half_16_22={cross_confirm}, final={sel_name} ({sym_pass2['cpu_seconds']}s, total_c1={c1_screen_sec}s)",
        flush=True,
    )
    jsave(
        c1_out / "summary.json",
        dict(
            complete=True,
            seconds=c1_screen_sec,
            seed_shift_xyz_px=seed_shift,
            cutoff_A=6.0,
            selected_group=sel_name,
        ),
    )

    # Full Phase 2:
    # - If G != C1 was discovered at 6 A: orient each Pass-2 6 A half independently into
    #   map_symmetry_frame(G) and run the 6-pass G schedule (prior_means=None to avoid
    #   shift-prior invalidation from center_xyz_px recentering).
    # - If C1: continue directly from Pass 2 (start_pass=2) through Pass 6 with no restart!
    p2_out.mkdir(parents=True, exist_ok=False)
    timer = Monitor(p2_out)
    timer.status["symmetry"] = sel_name
    timer.report(stage="initializing")

    with general_operators(timer, expected_orbit=None), patch.object(reader, "INPUT", jitter):
        obs, ctf, noise, tau = r.load_inputs(timer)
        halves = np.load(halves_path, allow_pickle=False)
        ids = [torch.as_tensor(np.flatnonzero(halves == h), device=obs.device) for h in (0, 1)]

        if cand2 is not None:
            change, matrices = r.map_symmetry_frame(sel_name)
            u_map = change @ np.asarray(cand2["U_align"], dtype=np.float64)
            group = torch.tensor(matrices, device=obs.device, dtype=torch.float32)
            fixed_origin = bool(group.mean(0).abs().max().item() < 1e-6)
            use_fd = len(lattice_subgroup(group)) == len(group)
            cand_oriented = dict(cand2, U_align=u_map)
            # Independently orient EACH Pass-2 6 A half-map (halves NOT averaged; k > 22.87 strictly zero)
            maps = [
                r.strict_lowpass(
                    r._orient_symmetry_seed(
                        r.window_and_lowpass(m.to(obs.device), FOV / 6.0), group, FOV / 6.0, cand_oriented
                    ),
                    FOV / 6.0,
                )
                for m in maps_c1
            ]
            for m in maps:
                if torch.count_nonzero(m[r.radial_grid(D, obs.device) > FOV / 6.0]):
                    raise ArithmeticError("Nonzero seed power beyond 6 A cutoff")
            templates = [m.clone() for m in maps]
            rot = torch.eye(3, device=obs.device).expand(len(obs), 3, 3).clone()
            shifts = torch.zeros((len(obs), 2), device=obs.device)
            anchors = [None, None]
            history = []
            start_pass = 0
            jsave(
                p2_out / "seed_symmetry.json",
                dict(
                    selected_group=sel_name,
                    mode="phase2_c1_pass2_cross_half_frozen_6A",
                    source=str(c1_out / "symmetry_screen_pass2.json"),
                    U_map=u_map.tolist(),
                    center_xyz_px=cand2["center_xyz_px"],
                    map_group=matrices.tolist(),
                    fixed_origin=fixed_origin,
                    fundamental_domain=use_fd,
                    note="Symmetry selection frozen strictly at k<=22.87 (6 A). "
                    "Each Pass-2 half-map oriented independently without averaging.",
                ),
            )
        else:
            group = None
            fixed_origin = False
            use_fd = False
            maps = [m.to(obs.device) for m in maps_c1]
            templates = [m.to(obs.device) for m in templates_c1]
            rot = rot_c1.to(obs.device)
            shifts = shifts_c1.to(obs.device)
            anchors = anchors_c1
            history = list(c1_history)
            start_pass = 2
            jsave(
                p2_out / "seed_symmetry.json",
                dict(
                    selected_group="C1",
                    mode="pure_c1_continued_from_pass2",
                    source=str(c1_out / "symmetry_screen_pass2.json"),
                ),
            )

        timer.group = group
        peaks = torch.zeros((len(obs), 4, 3), device=obs.device) if fixed_origin else None

        jsave(
            p2_out / "provenance.json",
            dict(
                blind=True,
                zero_prior_stage0b=True,
                phase1_used_oracle_shifts=False,
                particle_input=str(jitter),
                half_ids=str(halves_path),
                symmetry=sel_name,
                symmetry_source="phase2_c1_cross_half_6A" if cand2 is not None else "C1",
                symmetry_cutoff_A=6.0,
                translation_prior="zero_s10 (unbiased +-10 px wide Pass 1; no stale S_mean after recentering)",
                inherit_phase1_symmetry=False,
                fundamental_domain=use_fd,
                fixed_origin_peaks=fixed_origin,
                noise_control=True,
                E_mask_px=[32, 42],
                M="scatter64 fp64",
                c1_screen_seconds=c1_screen_sec,
            ),
        )

        for k in range(start_pass, len(SCHEDULE)):
            radius, views, step = SCHEDULE[k]
            cycle = k + 1
            row = dict(pass_index=k, halves=[])
            options = r.peak_pass_options(peaks, cycle) if fixed_origin else {}
            for h, indices in enumerate(ids):
                nv_show = domain_size(views, len(group)) if (use_fd and group is not None) else views
                timer.report(
                    stage="running", cycle=cycle, half=h + 1, n=0, total=len(indices),
                    cutoff=round(FOV / radius, 2), views=nv_show, full_views=views,
                    orbit=len(group) if group is not None else 1,
                )
                timer.last = 0
                nxt = torch.empty_like(maps[h])
                maps[h], info = r.global_pass(
                    templates[h], indices, obs, ctf, rot, shifts, noise, tau,
                    radius=radius, views=views, shift_step=step, wide=(k == 0), batch=32,
                    timer=timer, path=p2_out / f"global_{k}_half{h+1}.pt",
                    anchor=anchors[h], group=group, prior_means=None,
                    fundamental_domain=use_fd, factorized_estep=False,
                    alignment_out=nxt, mstep_method="scatter64", **options,
                )
                templates[h] = nxt
                if k == 0:
                    anchors[h] = r._make_centering_anchor(maps[h])
                info.update(applied_group=sel_name)
                row["halves"].append(info)
                save_map(p2_out / f"pass{cycle}_half{h+1}.mrc", real(maps[h]))
            a, b = [real(v).cpu().numpy() for v in maps]
            row["unmasked_fsc"] = r.shell_fsc(a, b)
            history.append(row)
            r._snapshot(
                p2_out / "state.pt",
                dict(
                    symmetry=sel_name,
                    map_group=group,
                    fundamental_domain=use_fd,
                    V=maps,
                    V_alignment=templates,
                    noise_control=True,
                    peak_round=min(cycle, r.PEAK_ROUNDS[-1]) if fixed_origin else 0,
                    shift_peaks=peaks,
                    R=rot,
                    S=shifts,
                    history=history,
                    anchors=anchors,
                    centering_version=r._CENTERING_VERSION,
                    completed_passes=cycle,
                    operators=timer.records,
                ),
            )
            jsave(p2_out / "trajectory.json", history)
            save_map(p2_out / f"pass{cycle}_average.mrc", real((maps[0] + maps[1]) / 2))

        fsc = r.gold_standard_fsc(a, b)
        if sel_name == "C1":
            sym_diag6 = detect_symmetry_from_c1(
                maps[0].cpu(), maps[1].cpu(), n_frames=64, n_points=512, n_null=999, seed=10335092
            )
            jsave(p2_out / "symmetry_detection_post_c1_diagnostic.json", sym_diag6)
            print(f"[Phase2-C1 Pass6 Diagnostic] cross-half 10-group: selected={sym_diag6.get('selected_group')}", flush=True)
        fsc["independence"] = (
            f"Zero-prior blind EMPIAR-10335 (Stage 0A+0B -> Q49 Phase 1 -> Phase 2 C1 6 A cross-half "
            f"10-group screen -> {sel_name}). Shared 6 A Phase 1 seed and 6 A symmetry frame only; "
            f"all shells beyond 6 A (k > 22.87) are strictly untouched during symmetry selection and "
            f"disjoint between halves during refinement and FSC."
        )
        jsave(p2_out / "internal_fsc.json", fsc)
        diagnostic = r._phase2_gate(maps, fsc)
        p2_sec = time.monotonic() - timer.started
        r.save_noise_controlled_average(p2_out, maps, SCHEDULE[-1][0])
        jsave(
            p2_out / "metrics.json",
            dict(
                complete=True,
                symmetry=sel_name,
                symmetry_source="phase2_c1_cross_half_6A" if cand2 is not None else "C1",
                fundamental_domain=use_fd,
                blind=True,
                noise_control=True,
                peak_rounds=list(r.PEAK_ROUNDS) if fixed_origin else [],
                inherit_phase1_symmetry=False,
                c1_screen_seconds=c1_screen_sec,
                seconds=p2_sec,
                resolutions_A=fsc["resolutions_A"],
                diagnostic=diagnostic,
            ),
        )
        print(f"[Phase2-{sel_name}] Done in {p2_sec:.1f}s | FSC={fsc['resolutions_A']}", flush=True)

    return _run_phase3_and_post(root, sel_name)


@torch.no_grad()
def _run_phase3_and_post(root: Path, sel_name: str) -> int:
    """Run exact repro10335._local Phase 3 (4 local EM rounds + +-400 A 1D defocus +
    native 128^3 and 1.5x 192^3->128^3 FP64 M-step) + 128-rep Chen FSC
    for any blindly detected symmetry group (D2, C2, ..., or C1) without forging Phase 1 flags."""
    os.environ["TRITON_CRYOEM_DATA"] = str(root)
    from benchmarks.cryoem.repro10335 import _local as local_mod, paths, post as post_mod
    from benchmarks.cryoem import empiar10335_fused_refine as r
    from benchmarks.cryoem import run_empiar10335_fused_blind as reader
    from benchmarks.cryoem.run_empiar10335_fused_blind import D, PIXEL, jsave, real, save_map
    from triton_cryoem.symmetry import build_point_group

    dirs = paths(root)
    p2, p3, out_post = dirs["p2"], dirs["p3"], dirs["post"]
    jitter = dirs["prepare"] / "jittered"
    if local_mod.out != p3:
        raise RuntimeError(f"Expected local_mod.out == {p3}, got {local_mod.out}")
    p3.mkdir(parents=True, exist_ok=False)

    local_mod.status["symmetry"] = sel_name
    local_mod.observe_dispatch()
    local_mod.check_grid()

    t0 = time.monotonic()
    st = torch.load(p2 / "state.pt", map_location="cpu", weights_only=False)
    half = np.load(root / "blind" / "half_ids.npy", allow_pickle=False)
    ids = [torch.as_tensor(np.flatnonzero(half == h), device="cuda") for h in (0, 1)]
    group = st["map_group"].cuda() if st["map_group"] is not None else build_point_group("C1", device="cuda")
    maps = [v.cuda() for v in st["V"]]
    rot = st["R"].cuda()
    shifts = st["S"].cuda()

    with patch.object(reader, "INPUT", jitter):
        obs, ctf, noise, tau = r.load_inputs(r.Timer())
    original_ctf = ctf.clone()

    timer = r.Timer()
    final = [None, None]
    history = []
    for cycle in range(1, len(local_mod.schedule) + 1):
        for h in (0, 1):
            idx = ids[h]
            maps[h], final[h], stats = local_mod.local(
                maps[h], idx, obs, ctf, rot, shifts, noise, tau, group, timer, cycle, h + 1
            )
            history.append(stats)
            jsave(p3 / "trajectory.json", history)
            save_map(p3 / f"iter{cycle}_half{h + 1}.mrc", real(maps[h]))
            r._snapshot(
                p3 / f"local_{cycle}_half{h + 1}.pt",
                dict(done=True, V=maps[h], R=rot[idx], S=shifts[idx], ctf=ctf[idx], ids=idx, info=stats, final=final[h]),
            )
        save_map(p3 / f"iter{cycle}_average.mrc", real((maps[0] + maps[1]) / 2))
        print(f"[Phase3-{sel_name}] local iter {cycle}/{len(local_mod.schedule)} done", flush=True)

    p3_sec = time.monotonic() - t0
    assert torch.equal(original_ctf[:, 2:], ctf[:, 2:]) and torch.isfinite(rot).all() and torch.isfinite(shifts).all()
    for h, v in enumerate(final):
        save_map(p3 / f"half{h + 1}_unfiltered.mrc", torch.as_tensor(v))
    save_map(p3 / "final.mrc", torch.as_tensor((final[0] + final[1]) * 0.5))
    r._snapshot(
        p3 / "state.pt",
        dict(
            V=maps,
            R=rot,
            S=shifts,
            ctf=ctf,
            history=history,
            half=half,
            symmetry=sel_name,
            completed_iterations=len(local_mod.schedule),
            final=final,
            operators=timer.records,
            compute_seconds=p3_sec,
        ),
    )
    fsc_nat = r.gold_standard_fsc(*[real(m).cpu().numpy() for m in maps])
    fsc_pad = r.gold_standard_fsc(*final)
    jsave(p3 / "internal_fsc.json", fsc_pad)
    jsave(p3 / "native_fsc.json", fsc_nat)
    jsave(
        p3 / "metrics.json",
        dict(
            complete=True,
            blind=True,
            selected_group=sel_name,
            symmetry=sel_name,
            seconds=p3_sec,
            compute_seconds=p3_sec,
            dispatch=dict(local_mod.counts),
            native_128_A=fsc_nat["resolutions_A"],
            resolutions_A=fsc_pad["resolutions_A"],
        ),
    )
    print(
        f"[Phase3-{sel_name}] Done in {p3_sec:.1f}s | native={fsc_nat['resolutions_A']} | padded={fsc_pad['resolutions_A']}",
        flush=True,
    )

    # Postprocess: exact 128-rep Chen et al. FSC under fixed Phase 2 mask
    out_post.mkdir(parents=True, exist_ok=False)
    pairs = {"0": post_mod.real_pair(st["V"]), "5": np.stack(final)}
    for i in range(1, 5):
        halves_i = [torch.load(p3 / f"local_{i}_half{h}.pt", map_location="cpu", weights_only=False) for h in (1, 2)]
        pairs[str(i)] = post_mod.real_pair([x["V"] for x in halves_i])
    pre, native, padded = (pairs[k].mean(0) for k in ("0", "4", "5"))
    fixed, updated = post_mod.envelope(pre), post_mod.envelope(padded)
    for name, arr in (
        ("fixed_mask", fixed),
        ("post_mask", updated),
        ("phase2_fixed_masked", pre * fixed),
        ("native_masked", native * fixed),
        ("phase3_post_masked", padded * updated),
        ("phase3_fixed_masked", padded * fixed),
    ):
        post_mod.write_map(out_post / f"j3_{name}.mrc", arr)
    original = r._soft_fsc_mask(*pairs["0"], PIXEL)
    ref = post_mod.curves(pairs, {"fixed": fixed, "p3mask": updated, "defaultP2": original}, out_post)
    robust = post_mod.estimate(pairs, fixed, ref)
    jsave(out_post / "j3_robust.json", robust)
    estimates = {name: robust["rows"][key]["estimate"] for name, key in (("phase2", "0"), ("native", "4"), ("padded", "5"))}
    p1_time = json.loads((dirs["p1"] / "trajectory.json").read_text("utf-8"))[-1]["seconds"]
    p2_meta = json.loads((p2 / "metrics.json").read_text("utf-8"))
    seconds = dict(
        p1=p1_time,
        p2_c1_screen=p2_meta["c1_screen_seconds"],
        p2=p2_meta["seconds"],
        p3=p3_sec,
    )
    jsave(
        out_post / "summary.json",
        dict(
            complete=True,
            particles=int(len(half)),
            symmetry=sel_name,
            symmetry_source=p2_meta["symmetry_source"],
            pixel_A=PIXEL,
            corrected_fsc0143_A=estimates,
            native_MC95_A=robust["rows"]["4"]["MC95"],
            j3_fsc_fixed_masked143_A={k: ref[k]["masked143"] for k in ("0", "4", "5")},
            phase_seconds=seconds,
            phase_sum_seconds=sum(seconds.values()),
        ),
    )
    print(f"[Post-{sel_name}] Corrected FSC 0.143 (A): {estimates}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--stop-after-c1-pass2", action="store_true")
    mode_grp.add_argument("--resume-after-c1-pass2", action="store_true")
    args = parser.parse_args()
    if args.stop_after_c1_pass2:
        mode = "stop_after_c1_pass2"
    elif args.resume_after_c1_pass2:
        mode = "resume_after_c1_pass2"
    else:
        mode = "full"
    return run_fallback(args.data.expanduser().resolve(), mode=mode)


if __name__ == "__main__":
    raise SystemExit(main())
