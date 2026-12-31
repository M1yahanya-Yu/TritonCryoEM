"""Thin wrapper invoking unmodified repro10335.p1.runner.run with a specified random seed."""
from __future__ import annotations

import argparse
from functools import partial
import os
from pathlib import Path
import sys


def _assert_checkout(repo: Path) -> None:
    repo = Path(repo).resolve()
    for name, module in tuple(sys.modules.items()):
        top = name.partition(".")[0]
        if top not in {"triton_cryoem", "benchmarks"}:
            continue
        if module is None:
            continue
        root = (repo / top).resolve()
        origins: list[Path] = []
        file_name = getattr(module, "__file__", None)
        if file_name:
            origins.append(Path(file_name).resolve())
        package_paths = getattr(module, "__path__", ())
        origins.extend(Path(p).resolve() for p in package_paths)
        if not origins or any(not p.is_relative_to(root) for p in origins):
            raise RuntimeError(f"Phase-1 source mismatch: {name}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--seed", required=True, type=int)
    args = ap.parse_args(argv)

    repo = Path.cwd().resolve()
    sys.path.insert(0, str(repo))

    root = args.data.expanduser().resolve()
    from benchmarks.cryoem.repro10335 import guard_evaluation
    from benchmarks.cryoem.repro10335.p1 import JITTER, RUN, load_inputs
    _assert_checkout(repo)

    sys.addaudithook(guard_evaluation)
    source = root / JITTER / "jittered"
    output = root / RUN
    arrays = load_inputs(source)

    os.environ["TRITON_CRYOEM_DATA"] = str(root)
    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    os.environ.setdefault("HIP_LAUNCH_BLOCKING", "0")
    os.environ.setdefault("AMD_SERIALIZE_KERNEL", "0")
    os.environ.setdefault("AMD_SERIALIZE_COPY", "0")

    from benchmarks.cryoem.repro10335.p1 import runner as rn
    _assert_checkout(repo)
    orig_fit = rn._fit
    rn._fit = partial(orig_fit, seed=args.seed)
    try:
        rn.run(source, output, arrays, pilot_seed=None)
    finally:
        _assert_checkout(repo)
        marker = root / "stage0_origin.ok"
        with marker.open("x", encoding="utf-8") as f:
            f.write(str(repo))
            f.flush()
            os.fsync(f.fileno())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
