"""Disk-backed Triton JIT smoke test (inspect.getsourcelines requires a real .py file, not <stdin>)."""

import torch
import triton
import triton.language as tl


@triton.jit
def _selfcheck_kernel(ptr):
    tl.store(ptr, tl.load(ptr) + 1.0)


def main() -> None:
    assert torch.cuda.is_available(), "CUDA/ROCm GPU not available"
    x = torch.zeros(1, device="cuda", dtype=torch.float32)
    _selfcheck_kernel[(1,)](x)
    torch.cuda.synchronize()
    assert float(x.item()) == 1.0, "Triton kernel output mismatch"
    print("READY_OK")


if __name__ == "__main__":
    main()
