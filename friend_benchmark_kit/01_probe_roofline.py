#!/usr/bin/env python3
"""
Step 1.2: Cross-Platform Hardware & Roofline Probe (AMD ROCm / NVIDIA CUDA)
Measures:
  - GPU device identity, architecture code (gfx* / sm_*), VRAM, Wave/Warp size, CU/SM count
  - Software stack versions (Python, PyTorch, ROCm/CUDA, Triton)
  - 8 MiB (in-cache / Infinity Cache / L2) and 512 MiB (DRAM) memory copy peak bandwidth (GB/s)
    via both PyTorch native copy and a JIT-compiled Triton vectorized copy kernel
  - FP32, FP16, and BF16 GEMM throughput (TFLOPS)
Outputs:
  - hardware_probe.json
  - HARDWARE_FACTS.md
"""

import json
import os
import platform
import time
from pathlib import Path

import torch
import triton
import triton.language as tl


@triton.jit
def _triton_copy_kernel(
    src_ptr,
    dst_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    val = tl.load(src_ptr + offs, mask=mask)
    tl.store(dst_ptr + offs, val, mask=mask)


def measure_copy_bandwidth_gbps(num_bytes: int, warmup: int = 15, rep: int = 60) -> dict:
    """
    Measures effective device-to-device memory copy bandwidth (read + write = 2 * num_bytes)
    using both torch Tensor.copy_ and a compiled Triton kernel.
    """
    n_elem = num_bytes // 4  # float32
    src = torch.randn(n_elem, dtype=torch.float32, device="cuda")
    dst = torch.empty_like(src)

    # 1. PyTorch native D2D copy
    for _ in range(warmup):
        dst.copy_(src)
    torch.cuda.synchronize()

    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    start_ev.record()
    for _ in range(rep):
        dst.copy_(src)
    end_ev.record()
    torch.cuda.synchronize()
    ms_torch = start_ev.elapsed_time(end_ev) / rep
    gbps_torch = (2.0 * num_bytes) / (ms_torch * 1e-3) / 1e9

    # 2. Triton JIT vectorized copy kernel
    block_size = 1024
    grid = ((n_elem + block_size - 1) // block_size,)
    for _ in range(warmup):
        _triton_copy_kernel[grid](src, dst, n_elem, BLOCK_SIZE=block_size, num_warps=8)
    torch.cuda.synchronize()

    start_ev.record()
    for _ in range(rep):
        _triton_copy_kernel[grid](src, dst, n_elem, BLOCK_SIZE=block_size, num_warps=8)
    end_ev.record()
    torch.cuda.synchronize()
    ms_triton = start_ev.elapsed_time(end_ev) / rep
    gbps_triton = (2.0 * num_bytes) / (ms_triton * 1e-3) / 1e9

    # Verify numerical fidelity of Triton JIT kernel
    max_err = float((dst - src).abs().max().item())
    del src, dst
    torch.cuda.empty_cache()

    return {
        "tensor_bytes": num_bytes,
        "tensor_mib": round(num_bytes / (1024 * 1024), 2),
        "traffic_bytes_per_iter": 2 * num_bytes,
        "torch_copy_ms": round(ms_torch, 5),
        "torch_copy_gbps": round(gbps_torch, 2),
        "triton_copy_ms": round(ms_triton, 5),
        "triton_copy_gbps": round(gbps_triton, 2),
        "peak_gbps": round(max(gbps_torch, gbps_triton), 2),
        "triton_max_abs_err": max_err,
    }


def measure_gemm_tflops(dtype: torch.dtype, m: int = 4096, warmup: int = 10, rep: int = 30) -> dict:
    """Measures square GEMM (M x M x M) throughput in TFLOPS."""
    if dtype == torch.float32:
        torch.backends.cuda.matmul.allow_tf32 = False
    a = torch.randn((m, m), dtype=dtype, device="cuda")
    b = torch.randn((m, m), dtype=dtype, device="cuda")

    for _ in range(warmup):
        c = torch.matmul(a, b)
    torch.cuda.synchronize()

    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    start_ev.record()
    for _ in range(rep):
        c = torch.matmul(a, b)
    end_ev.record()
    torch.cuda.synchronize()

    ms = start_ev.elapsed_time(end_ev) / rep
    flops = 2.0 * (m ** 3)
    tflops = (flops / (ms * 1e-3)) / 1e12

    del a, b, c
    torch.cuda.empty_cache()
    return {
        "matrix_dim": m,
        "dtype": str(dtype).replace("torch.", ""),
        "avg_ms": round(ms, 4),
        "tflops": round(tflops, 2),
    }


def main():
    assert torch.cuda.is_available(), "No ROCm/CUDA GPU detected by PyTorch!"
    is_hip = torch.version.hip is not None
    props = torch.cuda.get_device_properties(0)

    arch_code = getattr(props, "gcnArchName", None)
    if not arch_code:
        arch_code = f"sm_{props.major}{props.minor}"
    else:
        arch_code = str(arch_code).split(":")[0]

    gpu_name = props.name
    # Under WSL2 librocdxg, props.name may report generic device string or marketing name; record both
    total_mem_bytes = props.total_memory
    total_mem_gib = total_mem_bytes / (1024 ** 3)
    l2_cache_bytes = getattr(props, "L2_cache_size", 0)
    warp_size = getattr(props, "warp_size", 32 if "gfx12" in arch_code or not is_hip else 64)

    print(f"[Probe] Backend: {'AMD ROCm (HIP)' if is_hip else 'NVIDIA CUDA'}")
    print(f"[Probe] GPU: {gpu_name} | Arch: {arch_code} | VRAM: {total_mem_gib:.2f} GiB")
    print(f"[Probe] MP/WGP/SM Count: {props.multi_processor_count} | Warp/Wave Size: {warp_size}")

    # Measure 4 MiB tensor (8 MiB total R+W footprint), 8 MiB tensor (16 MiB R+W footprint), and 512 MiB tensor (DRAM)
    bw_4mb_ws8mb = measure_copy_bandwidth_gbps(4 * 1024 * 1024, warmup=20, rep=100)
    bw_8mb = measure_copy_bandwidth_gbps(8 * 1024 * 1024, warmup=20, rep=100)
    bw_512mb = measure_copy_bandwidth_gbps(512 * 1024 * 1024, warmup=10, rep=30)

    print(f"[Probe] 8MB Copy Bandwidth (in-cache): Torch={bw_8mb['torch_copy_gbps']} GB/s, Triton={bw_8mb['triton_copy_gbps']} GB/s (4MBx2={bw_4mb_ws8mb['peak_gbps']} GB/s)")
    print(f"[Probe] 512MB Copy Bandwidth (DRAM):   Torch={bw_512mb['torch_copy_gbps']} GB/s, Triton={bw_512mb['triton_copy_gbps']} GB/s")

    gemm_fp32 = measure_gemm_tflops(torch.float32, m=4096, warmup=8, rep=25)
    gemm_fp16 = measure_gemm_tflops(torch.float16, m=4096, warmup=10, rep=30)
    gemm_bf16 = measure_gemm_tflops(torch.bfloat16, m=4096, warmup=10, rep=30)

    print(f"[Probe] GEMM 4096^3: FP32={gemm_fp32['tflops']} TFLOPS | FP16={gemm_fp16['tflops']} TFLOPS | BF16={gemm_bf16['tflops']} TFLOPS")

    cache_peak_gbps = max(bw_8mb["peak_gbps"], bw_4mb_ws8mb["peak_gbps"])
    dram_peak_gbps = bw_512mb["peak_gbps"]

    ridge_fp32_dram = round((gemm_fp32["tflops"] * 1000.0) / dram_peak_gbps, 2)
    ridge_fp32_cache = round((gemm_fp32["tflops"] * 1000.0) / cache_peak_gbps, 2)
    ridge_fp16_dram = round((gemm_fp16["tflops"] * 1000.0) / dram_peak_gbps, 2)

    facts = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": {
            "os": platform.system(),
            "platform": platform.platform(),
            "python_version": platform.python_version(),
        },
        "software": {
            "torch_version": torch.__version__,
            "is_hip": is_hip,
            "rocm_hip_version": torch.version.hip,
            "cuda_version": torch.version.cuda,
            "triton_version": triton.__version__,
        },
        "device": {
            "name": gpu_name,
            "arch_code": arch_code,
            "total_memory_bytes": total_mem_bytes,
            "total_memory_gib": round(total_mem_gib, 2),
            "multi_processor_count": props.multi_processor_count,
            "warp_size": warp_size,
            "l2_cache_bytes_reported": l2_cache_bytes,
            "max_threads_per_multi_processor": getattr(props, "max_threads_per_multi_processor", None),
        },
        "bandwidth": {
            "in_cache_4mb_x2_8mb_footprint": bw_4mb_ws8mb,
            "in_cache_8mb_tensor": bw_8mb,
            "dram_512mb_tensor": bw_512mb,
            "measured_cache_peak_gbps": cache_peak_gbps,
            "measured_dram_peak_gbps": dram_peak_gbps,
            "cache_to_dram_speedup": round(cache_peak_gbps / dram_peak_gbps, 2),
        },
        "compute": {
            "fp32_gemm": gemm_fp32,
            "fp16_gemm": gemm_fp16,
            "bf16_gemm": gemm_bf16,
        },
        "roofline": {
            "fp32_dram_ridge_flop_per_byte": ridge_fp32_dram,
            "fp32_cache_ridge_flop_per_byte": ridge_fp32_cache,
            "fp16_dram_ridge_flop_per_byte": ridge_fp16_dram,
        },
    }

    out_dir = Path(__file__).resolve().parent
    json_path = out_dir / "hardware_probe.json"
    md_path = out_dir / "HARDWARE_FACTS.md"

    json_path.write_text(json.dumps(facts, indent=2, ensure_ascii=False), encoding="utf-8")

    backend_str = f"AMD ROCm / HIP `{torch.version.hip}`" if is_hip else f"NVIDIA CUDA `{torch.version.cuda}`"
    mp_note = (
        f"{props.multi_processor_count} (RDNA 4 reports 32 WGPs = 64 CUs, native Wave{warp_size})"
        if is_hip and props.multi_processor_count == 32
        else f"{props.multi_processor_count} (Wave/Warp size = {warp_size})"
    )

    md_content = f"""# Cross-Platform GPU Hardware & Roofline Facts (`HARDWARE_FACTS.md`)

> Auto-generated by `01_probe_roofline.py` at `{facts['timestamp_utc']}`.

## 1. Device & Software Stack

| Property | Measured Value |
| :--- | :--- |
| **GPU Device Name** | `{gpu_name}` |
| **Architecture Target** | `{arch_code}` |
| **Execution Backend** | {backend_str} (`IS_HIP = {is_hip}`) |
| **Compute Units / WGPs / SMs** | {mp_note} |
| **VRAM Capacity** | `{facts['device']['total_memory_gib']:.2f} GiB` (`{total_mem_bytes:,}` bytes) |
| **Reported L2 / LLC Size** | `{l2_cache_bytes / (1024*1024):.1f} MiB` (RDNA 4 RX 9070 XT features **64 MiB Infinity Cache**) |
| **PyTorch Version** | `{torch.__version__}` |
| **Triton Version** | `{triton.__version__}` |
| **Python / Host OS** | Python `{platform.python_version()}` on `{platform.platform()}` |

## 2. Memory Hierarchy Bandwidth Measurements

Copy bandwidth is measured via `torch.cuda.Event` as $B_{{\\text{{eff}}}} = \\frac{{2 \\times N_{{\\text{{bytes}}}}}}{{t_{{\\text{{iter}}}}}}$ (counting read + write traffic):

| Working Set Regime | Tensor Size | Total R+W Traffic / Iter | PyTorch `copy_` (GB/s) | Triton `@triton.jit` Copy (GB/s) | Peak Measured (GB/s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **In-Cache (8 MiB Footprint)** | 4.0 MiB | 8.0 MiB | {bw_4mb_ws8mb['torch_copy_gbps']:.2f} | {bw_4mb_ws8mb['triton_copy_gbps']:.2f} | **{bw_4mb_ws8mb['peak_gbps']:.2f}** |
| **In-Cache (8 MiB Tensor)** | 8.0 MiB | 16.0 MiB | {bw_8mb['torch_copy_gbps']:.2f} | {bw_8mb['triton_copy_gbps']:.2f} | **{bw_8mb['peak_gbps']:.2f}** |
| **Off-Chip DRAM (512 MiB Tensor)** | 512.0 MiB | 1024.0 MiB | {bw_512mb['torch_copy_gbps']:.2f} | {bw_512mb['triton_copy_gbps']:.2f} | **{bw_512mb['peak_gbps']:.2f}** |

- **Cache-to-DRAM Bandwidth Multiplier**: **{facts['bandwidth']['cache_to_dram_speedup']:.2f}x** (`{cache_peak_gbps:.2f} GB/s` in-cache vs `{dram_peak_gbps:.2f} GB/s` DRAM).
- **Cryo-EM Volume Working-Set Implications**:
  - At $D = 128$, complex64 half-volume $V_{{\\text{{ref}}}}$ has shape $[128, 128, 65] \\times 8\\text{{ B}} \\approx 8.13\\text{{ MiB}}$ — **100% resident inside 64 MiB Infinity Cache**.
  - At $D = 192$, complex64 half-volume $V_{{\\text{{ref}}}}$ has shape $[192, 192, 97] \\times 8\\text{{ B}} \\approx 27.28\\text{{ MiB}}$ — **100% resident inside 64 MiB Infinity Cache** (on RX 9070 XT), whereas on NVIDIA Tesla T4 (4 MiB L2) it spills to GDDR6 DRAM and relies heavily on spatial locality across pose/frequency tiles.

## 3. Compute Throughput & Roofline Ridge Points ($4096 \\times 4096 \\times 4096$ GEMM)

| Precision | Avg Latency (ms) | Measured Compute (TFLOPS) | DRAM Ridge Point (FLOP/Byte) | Cache Ridge Point (FLOP/Byte) |
| :--- | :---: | :---: | :---: | :---: |
| **IEEE FP32** | {gemm_fp32['avg_ms']:.3f} | **{gemm_fp32['tflops']:.2f}** | {ridge_fp32_dram:.2f} | {ridge_fp32_cache:.2f} |
| **FP16** | {gemm_fp16['avg_ms']:.3f} | **{gemm_fp16['tflops']:.2f}** | {ridge_fp16_dram:.2f} | {round(gemm_fp16['tflops']*1000.0/cache_peak_gbps, 2):.2f} |
| **BF16** | {gemm_bf16['avg_ms']:.3f} | **{gemm_bf16['tflops']:.2f}** | {round(gemm_bf16['tflops']*1000.0/dram_peak_gbps, 2):.2f} | {round(gemm_bf16['tflops']*1000.0/cache_peak_gbps, 2):.2f} |
"""
    md_path.write_text(md_content, encoding="utf-8")
    print(f"[Probe] Saved {json_path.name} and {md_path.name} successfully.")


if __name__ == "__main__":
    main()
