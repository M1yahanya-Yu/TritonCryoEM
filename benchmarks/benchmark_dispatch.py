"""Compare E-step and M-step dispatch paths on the same closed-loop dataset."""

import argparse
import json
import sys
from functools import partial
from pathlib import Path
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--box", type=int, default=192, help="even box side D (default 192)")
    parser.add_argument("--particles", type=int, default=1024, help="particle count N")
    parser.add_argument("--poses", type=int, default=64, help="candidate pose count M")
    parser.add_argument("--repetitions", type=int, default=12, help="timed calls per path")
    args = parser.parse_args()
    if args.box < 4 or args.box % 2:
        parser.error("--box must be even and at least 4")
    if min(args.particles, args.poses, args.repetitions) < 1:
        parser.error("counts must be positive")

    import torch

    if not torch.cuda.is_available():
        parser.exit(1, "This benchmark requires a CUDA or ROCm GPU.\n")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import triton
    import triton_cryoem_kernels as kernels
    from cryo_bench_harness import (
        build_closed_loop_dataset, rel_l2_error, rel_l2_error_real, time_cuda_callable,
    )

    D, N, M = args.box, args.particles, args.poses
    ds = build_closed_loop_dataset(D, N, M)
    particles = ds["particles"]
    device = particles.device
    props = torch.cuda.get_device_properties(device)
    target = kernels._target_key(device)
    use_split = kernels._estep_use_split_v2(N, M, ds["num_c"], device)
    use_scatter = kernels._prefer_mstep_scatter(target, N, D)
    estep = partial(kernels.triton_estep_pose_search_v2, ds["V_gt"], particles,
                    ds["R_cand_f32"], ds["ctf_params"])
    measure = partial(time_cuda_callable, rep=args.repetitions)
    timings = {}
    scores = {}
    for label, split in (("direct", False), ("split", True)):
        with patch.object(kernels, "_estep_use_split_v2", lambda *args: split):
            stats = measure(estep)
        scores[label] = stats.pop("output")
        timings[f"estep_{label}"] = stats
    score_error = rel_l2_error_real(scores["split"], scores["direct"])

    # Use the same predicted poses for all backprojectors.
    rotations = ds["R_cand_f32"][scores["direct"].argmin(dim=1)].contiguous()
    errors = {"split_vs_direct_scores": score_error}
    for label, op in (("v2", kernels.triton_mstep_backproject_v2),
                      ("v1", kernels.triton_mstep_backproject_v1),
                      ("default", kernels.triton_mstep_backproject)):
        stats = measure(partial(op, particles, rotations, ds["ctf_params"]))
        num, den = stats.pop("output")
        timings[f"mstep_{label}"] = stats
        if label == "v2":
            ref_num, ref_den = num, den
        else:
            errors[f"{label}_vs_v2_numerator"] = rel_l2_error(num, ref_num)
            errors[f"{label}_vs_v2_denominator"] = rel_l2_error_real(den, ref_den)
    print(json.dumps({
        "device": props.name, "target": target, "multiprocessors": props.multi_processor_count,
        "torch": str(torch.__version__), "triton": triton.__version__,
        "D": D, "N": N, "M": M, "K": ds["num_c"], "repetitions": args.repetitions,
        "default_estep": "split" if use_split else "direct",
        "default_mstep": "v1" if use_scatter else "v2",
        "timings": timings, "relative_l2_errors": errors,
    }, indent=2))
    if not (score_error < 1e-4 and all(error < 2e-4 for error in errors.values())):
        raise SystemExit("Dispatch paths exceeded the benchmark accuracy tolerances.")


if __name__ == "__main__":
    main()
