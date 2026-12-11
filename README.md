# TritonCryoEM (`v0.1.1`)

**English | [中文文档 (README_ZH.md)](README_ZH.md) | [中文实验总报告 (BENCHMARK_REPORT_ZH.md)](BENCHMARK_REPORT_ZH.md)**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1AtxKD1TFsxyppoJvQfzZQDQEpY5BNyFt)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25093950.svg)](https://doi.org/10.5281/zenodo.25093950)
[![License: MIT](https://img.shields.io/badge/License-MIT-004B87.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-2E6A9B.svg)](pyproject.toml)
[![Backends: AMD ROCm & NVIDIA CUDA](https://img.shields.io/badge/Triton-AMD%20ROCm%20%7C%20NVIDIA%20CUDA-C78A49.svg)](triton_cryoem_kernels.py)

**Zero-C++-build, single-source OpenAI Triton operators for Cryo-EM 3D Fourier E-M pose search and lock-free weighted 3D backprojection across consumer AMD RDNA 4 (`ROCm`) and NVIDIA (`CUDA`) GPUs.**

![Figure 1 — Overview & Real EMPIAR-10028 80S Ribosome Reconstruction](figures/fig1_overview_and_80S_ribosome.png)

---

## Key Capabilities & Technical Contributions

While existing cryo-EM Fourier projection libraries such as [`warpem/torch-projectors`](https://github.com/warpem/torch-projectors) provide fast C++/CUDA/MPS forward and backward projection primitives, integrating them into iterative E-M pose search pipelines typically requires (1) maintaining C++/CUDA wheel build matrices across PyTorch/CUDA ABI releases and (2) materializing 4D intermediate slice tensors `[N, M, D, D//2+1]` when scoring $N$ particles against $M$ candidate orientations.

`TritonCryoEM` addresses both bottlenecks in pure Python + OpenAI Triton:

1. **Cross-Stage Stream & Register Fusion (`triton_estep_pose_search`)**:
   Fuses 2D Morton-ordered 3D Fourier slice extraction (with exact Friedel conjugation on $k'_x < 0$), optional 2D in-plane phase shifts (`HAS_SHIFTS`), hoisted 8-coefficient algebraic 2D astigmatic CTF evaluation, and Hermitian-weighted $L_2$ log-likelihood reduction directly into `[N, M]` score matrices — reducing $D=320$ ($N=1024, M=64$) working VRAM from **`25.16 GiB` (OOM on 16 GiB GPUs) to `486 MiB` (`-98.1%`)** and accelerating E-step throughput by **34.8×–40.1×** over `torch-projectors` on the same NVIDIA Tesla T4 GPU.
2. **Lock-Free CSR Plane-to-Brick Gather Backprojection (`triton_mstep_backproject_v2`)**:
   Replaces heavily serialized DC spherical-core `tl.atomic_add` scatter writes with an $O(N \cdot D^2)$ two-axis plane-to-brick Compressed Sparse Row (CSR) Gather backprojector plus exact $k_x = 0$ & Nyquist Hermitian symmetrization — delivering a **10.1×–10.5× M-step speedup** over atomic Scatter on AMD Radeon RX 9070 XT and **2.43×–3.30×** over CUDA C++ `torch-projectors` on Tesla T4 ($D=192\dots 320$).
3. **Zero-Edit ROCm & CUDA Hardware Portability**:
   Dynamically adapts `@triton.autotune` configurations via `IS_HIP = (torch.version.hip is not None)` — searching `waves_per_eu in {1, 2, 4}` on AMD RDNA 4 (`gfx1201`, Wave32, **64 MiB Infinity Cache**) to prevent VGPR spills while strictly omitting `waves_per_eu` and searching `num_stages in {1, 2}` on NVIDIA CUDA (`sm_75` Turing through `sm_89` / `sm_120`).
4. **Compile-Time `tl.constexpr` Hooks (`shifts` & $1\times$ `cubic`)**:
   Supports per-particle 2D translations `shifts` (`(shift_r, shift_c)` in pixels) and $1\times$ original-box separable $4\times 4\times 4$ Catmull-Rom tricubic interpolation (`interpolation="cubic"` — avoiding the $8\times$ memory blowup of $2\times$ real-space zero-padding so $D=192$ stays `27.28 MiB` inside a 64 MiB Infinity Cache), with **0 extra registers or instructions** when disabled.
5. **Formal Adjointness & Referee-Isolated Verification**:
   Verified to satisfy the exact discrete real inner-product adjointness identity $\langle \mathcal{P}V, Y \rangle_{\mathbb{R},2} = \langle V, \mathcal{P}^*Y \rangle_{\mathbb{R},3}$ to **$\varepsilon_{\text{pair}} < 10^{-7}$** in GPU FP32 on both AMD `gfx1201` (`9.25e-8`) and NVIDIA `sm_75` (`9.15e-8`), alongside Gold-Standard Half-Map validation on real experimental **EMPIAR-10028** *P. falciparum* 80S ribosome particles (**$\text{FSC}_{0.143} = 7.23\text{ Å}$**, `Cross-FSC = 1.000000`).

---

## Cross-Vendor 5-GPU Benchmark Highlights ($N = 1,024$ Particles, $M = 64$ Poses)

Evaluated with **zero kernel source modifications** across **five GPUs spanning four distinct microarchitectures** and four on-chip last-level cache tiers (`4 MiB` $\to$ `32 MiB` $\to$ `64 MiB` [`RTX 4080` & `RX 9070 XT`] $\to$ `96 MiB`) under the identical SHA-256 locked referee (`cryo_bench_harness.py`):

| Box $D$ (`3D Vol`) | Tesla T4 (`4MB` L2) `torch-projectors` C++ | Tesla T4 (`4MB` L2) `Triton V2` | RTX 4060 Ti (`32MB` L2) `Triton V2` | RTX 4080 (`64MB` L2, Win11) `Triton V2` [Best `V1`] | RX 9070 XT (`64MB` IC) `Triton V2` | RTX 5090 (`96MB` L2) `Triton V2` |
|---:|---:|---:|---:|---:|---:|---:|
| **64** (`1.03 MiB`) | `34.13 / 4.16 ms` | `0.89 / 8.01 ms` | `0.44 / 3.98 ms` | `0.56 / 8.58 ms` [`1.42 ms`] | **`0.38 / 1.48 ms`** | **`0.23 / 2.01 ms`** |
| **128** (`8.12 MiB`) | `122.78 / 24.75 ms` | `3.06 / 22.09 ms` | `1.62 / 13.21 ms` | `1.73 / 21.40 ms` [`4.55 ms`] | **`1.21 / 4.36 ms`** | **`0.66 / 3.28 ms`** |
| **192** (`27.28 MiB`) | `292.17 / 89.47 ms` | `8.00 / 36.78 ms` | `3.69 / 30.56 ms` | `4.31 / 21.79 ms` [`10.07 ms`] | **`2.27 / 9.89 ms`** | **`1.46 / 5.36 ms`** |
| **256** (`64.50 MiB`) | `576.20 / 154.68 ms` | `15.35 / 63.12 ms` | `6.28 / 47.61 ms` | `7.48 / 30.81 ms` [`19.93 ms`] | **`4.10 / 16.22 ms`** | **`2.58 / 9.76 ms`** |
| **320** (`125.78 MiB`) | `897.49 / 327.78 ms` | `25.81 / 99.48 ms` | `9.87 / 69.91 ms` | `11.55 / 39.19 ms` [`40.01 ms`] | **`6.78 / 28.41 ms`** | **`4.08 / 14.20 ms`** |

*(Entries report `E-step / M-step` latency in ms; for Windows 11 **RTX 4080**, bracketed values show `triton_v1` E+M combined latency utilizing Ada's in-L2 hardware `atomicAdd`. Comparing `$599` **RX 9070 XT** (`8 MiB L2 + 64 MiB Infinity Cache`) against `$1,199` **RTX 4080** (`64 MiB L2`): RX 9070 XT wins E-step by **1.43×–1.90×** across every box size, reaches M-step parity at $D=320$ (`28.41 ms` V2 vs `27.88 ms` V1), and wins combined $D=320$ E+M (`35.19 ms` vs `40.01 ms` eager / `38.87 ms` CUDA Graph) at **half the MSRP**! Even on an **AMD Radeon 780M (`gfx1103`, RDNA 3 laptop integrated APU iGPU)**, `TritonCryoEM V2` runs all 5 boxes up to $D=320$ in under `2.0 GiB` shared RAM (`1.69/14.82 ms` at $D=64$, `14.87/105.97 ms` at $D=192$, `42.30/295.05 ms` at $D=320$) — outrunning datacenter Tesla T4 CUDA C++ `torch-projectors` by **3.16×–3.63×** end-to-end! See [`benchmarks/MULTI_GPU_MATRIX.md`](benchmarks/MULTI_GPU_MATRIX.md).)*

![Figure 2 — Cross-Vendor Bridge & Roofline](figures/fig2_cross_vendor_bridge_and_roofline.png)

![Figure 3 — Infinity Cache Phase Transition & Working VRAM Compression](figures/fig3_infinity_cache_phase_transition.png)

See [`BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md) for the complete Roofline, `.amdgcn` ISA register/spill telemetry, ablation matrix, and EMPIAR-10028 structural biology metrics.

---

## Installation (Zero C++ Compilation Required)

### Option A — NVIDIA CUDA (Linux / Windows / Google Colab, `sm_75`+)
```bash
pip install "torch>=2.4" "triton>=3.0" numpy
git clone https://github.com/M1yahanya-Yu/TritonCryoEM.git
cd TritonCryoEM
pip install -e ".[dev]"
```

### Option B — AMD ROCm (Linux / WSL2 DXG, RDNA 3 / RDNA 4 `gfx1201` / CDNA)
```bash
# Install ROCm PyTorch + Triton wheels matching your architecture (e.g., gfx120X-all for RX 9070 XT):
pip install --pre torch triton --index-url https://rocm.nightlies.amd.com/v2/gfx120X-all/
pip install numpy pytest scipy mrcfile
pip install --no-build-isolation --no-deps -e .
```

---

## Quickstart API (`torch-projectors` Coordinate Contract)

`TritonCryoEM` follows the exact real-space `fftshift` -> `rfftn` / `rfft2` coordinate contract of `warpem/torch-projectors` (DC at `[0, 0, 0]`, non-negative $k_x \in [0, D/2]$ stored in the last axis):

```python
import torch
from triton_cryoem import (
    triton_project,
    triton_estep_pose_search,
    triton_mstep_backproject,
    wiener_reconstruct_3d,
)

D, N, M = 192, 1024, 64
H = D // 2 + 1
device = "cuda"  # Works identically on NVIDIA CUDA and AMD ROCm!

# 1. Prepare centered real-space reference -> rfftn half-volume [D, D, D//2+1]
real_map = torch.randn((D, D, D), device=device, dtype=torch.float32)
V_ref = torch.fft.rfftn(torch.fft.fftshift(real_map)).to(torch.complex64).contiguous()

# 2. Observed particle half-spectra [N, D, D//2+1], candidate poses [M, 3, 3],
#    9-col CTF [du_A, dv_A, astig_rad, lambda_A, cs_A, amp_contrast, apix_A, bfac_A2, phase_rad],
#    and optional 2D pixel shifts [N, 2] as (shift_row, shift_col)
particles = torch.randn((N, D, H), device=device, dtype=torch.complex64)
R_candidates = torch.eye(3, device=device).unsqueeze(0).repeat(M, 1, 1).contiguous()
ctf_params = torch.tensor(
    [[15000.0, 15500.0, 0.35, 0.019687, 2.0e7, 0.10, 1.34, 0.0, 0.0]],
    device=device,
).repeat(N, 1).contiguous()
shifts_px = torch.zeros((N, 2), device=device, dtype=torch.float32)

# 3. Fused E-step pose likelihood search -> [N, M] squared residual matrix (zero 4D intermediates!)
scores = triton_estep_pose_search(
    V_ref, particles, R_candidates, ctf_params,
    shifts=shifts_px,          # Pass None for 0-register compile-time static pruning
    interpolation="linear",    # "linear" or "cubic" (1x Catmull-Rom 4x4x4)
)
best_pose_idx = torch.argmin(scores, dim=1)
R_best = R_candidates[best_pose_idx].contiguous()

# 4. Lock-free M-step weighted 3D backprojection + regularized Wiener reconstruction
G_num, G_den = triton_mstep_backproject(
    particles, R_best, ctf_params,
    shifts=shifts_px,
    interpolation="linear",
)
reconstructed_map = wiener_reconstruct_3d(G_num, G_den, regularization=1.0)
```

---

## Reproducing Benchmarks & Tests

The default E-step uses V2. On Ada (`sm_89`), it selects direct reduction once the score grid at the largest tile size covers all SMs. At `N=1024, M=64`, that gives 128 tiles for the RTX 4080's 76 SMs. Smaller grids can still use Split-K when there are more than 256 active frequencies.

For linear backprojection with `shifts=None` and up to 1,024 particles, the default M-step selects V1 scatter on `sm_89` and `sm_120` for boxes up to 320, and on `sm_75` for boxes up to 128. All other cases use V2. To choose an implementation explicitly, call `triton_mstep_backproject_v1` or `triton_mstep_backproject_v2`.

Run `python benchmarks/benchmark_dispatch.py --box 192` on a CUDA or ROCm GPU to compare both E-step reductions and the default, V1 and V2 M-steps on identical inputs. The report includes per-path latencies and relative numerical errors.

```bash
# 1. Run pytest unit verification suite (adjointness < 1e-5, chirality, kx=0 Hermitian, shifts, cubic, CUDA config audit)
pytest tests/ -v

# 2. Portable 1-click 5-box benchmark (D in {64, 128, 192, 256, 320}) on any ROCm or CUDA GPU
bash benchmarks/run_portable_benchmark.sh

# 3. Google Colab Tesla T4 cross-vendor bridge (auto-builds CUDA torch-projectors==0.13.1 & exports benchmark_results_T4.json)
bash run_colab_t4_bridge.sh

# 4. Real EMPIAR-10028 80S ribosome Gold-Standard Half-Map refinement & .mrc reconstruction
python benchmarks/validate_empiar10028_ribosome.py --data-dir /path/to/empiar10028 --box 192

# 5. Regenerate all 300-DPI paper figures (PNG + vector PDF)
python benchmarks/generate_paper_figures.py
```

---

## Community Multi-GPU Benchmark Call (1-Click Portable Kit)

We are mapping how **on-chip last-level cache capacity (`4 MiB` $\to$ `32 MiB` $\to$ `48 MiB` $\to$ `64+ MiB` L2 / Infinity Cache)** and memory subsystem bandwidth (`GDDR6` / `GDDR6X` / `GDDR7` / `HBM`) govern 3D Fourier slice projection and CSR brick-gather backprojection across consumer and workstation GPUs (e.g., **RTX 4070 Ti SUPER, RTX 4080 / 4080 SUPER, RTX 5070, RTX 5070 Ti, RTX 5080, RTX 4090, RX 7900 XTX, RX 9070 / 9070 XT**).

Anyone can run the SHA-256 referee-locked 5-box suite ($D \in \{64, 128, 192, 256, 320\}$) in **~2–4 minutes with zero C++ toolchain or environment pollution**:

1. **Download [`TritonCryoEM_Friend_Bench_v0.1.1.zip`](TritonCryoEM_Friend_Bench_v0.1.1.zip)** (also attached on the [`v0.1.1` Release](../../releases/tag/v0.1.1) page, or use [`friend_benchmark_kit/`](friend_benchmark_kit/)) and extract it anywhere.
2. **One-Click Launch**:
   * **Windows 10/11**: Double-click **`一键测试显卡性能_Windows.bat`** (uses disk-backed `_triton_selfcheck.py` to detect existing GPU PyTorch+Triton, or auto-bootstraps an isolated `.bench_venv` with `cu128` Blackwell support inside the folder, and runs per-box subprocess isolation to prevent Windows pagefile/commit exhaustion at $D=320$ — **zero Visual Studio / CUDA Toolkit required, zero global changes**).
   * **Linux / WSL2 / Cloud**: Run `bash run_friend_benchmark.sh`.
3. **Submit Your ~40 KB Result Bundle**:
   Open a [**GPU Benchmark Submission Issue**](../../issues/new?template=gpu_benchmark_submission.yml) and drag-and-drop the generated `results_out/回传结果包_<GPU>_<TIMESTAMP>.zip`! Maintainers can ingest all community zips in one command via `python benchmarks/summarize_4gpu_matrix.py --friend-zips <dir>/*.zip`.

---

## Repository Structure

```text
triton-cryoem/
├── pyproject.toml                       # Zero-C++-dependency Python package config (v0.1.1)
├── LICENSE                              # MIT License
├── CITATION.cff                         # Zenodo / GitHub citation metadata
├── SPEC.md                              # Immutable mathematical specification (SHA-256 locked)
├── HARDWARE_FACTS.md                    # Measured RX 9070 XT Roofline & microarchitecture facts
├── 01_probe_roofline.py                 # 8 MiB cache vs 512 MiB DRAM bandwidth & GEMM probe
├── cryo_bench_harness.py                # SHA-256 locked physical adjointness & benchmark referee
├── triton_cryoem_kernels.py             # Single-source Triton V1 & V2 ROCm/CUDA kernels
├── run_colab_t4_bridge.sh               # 1-click Google Colab Tesla T4 cross-vendor runner
├── triton_cryoem/                       # Standard importable Python package (`import triton_cryoem`)
│   ├── __init__.py
│   └── kernels.py
├── tests/                               # Pytest unit test suite
│   └── test_cryoem_operators.py
├── benchmarks/                          # Portable multi-GPU & real-data validation suite
│   ├── probe_gpu_telemetry.py           # Extended power/clock/bandwidth JSON probe
│   ├── run_portable_benchmark.sh        # 4-GPU 16 GiB matrix runner (9070 XT / 4070 TiS / 5070 Ti / T4)
│   ├── summarize_4gpu_matrix.py         # Roofline, cache-spill, perf/W & perf/$1k aggregator
│   ├── validate_empiar10028_ribosome.py # Real EMPIAR-10028 80S ribosome Gold-Standard pipeline
│   ├── generate_paper_figures.py        # Reproducible 300-DPI figure generator
│   └── hw_telemetry/                    # Archived .amdgcn ISA registers, autotune winners & ADL power
├── results_empiar10028/                 # Reconstructed 80S ribosome .mrc maps, .pse & ChimeraX .cxc
└── figures/                             # 300-DPI PNG + vector PDF main figures & style profile
```

---

## Code & Data Availability

* **Source Code**: Released under the [MIT License](LICENSE) (`v0.1.1`; Zenodo archival Concept DOI [`10.5281/zenodo.25093950`](https://doi.org/10.5281/zenodo.25093950) provided in [`CITATION.cff`](CITATION.cff)).
* **Experimental Cryo-EM Data**: Real macromolecular validation uses publicly deposited *Plasmodium falciparum* 80S ribosome particle stacks and CTF metadata from **EMPIAR-10028** (Wong et al., *eLife* 2014; reference map **EMD-2660**).
* **Baseline Acknowledgments**: Cross-vendor C++/CUDA baseline comparisons use [`warpem/torch-projectors`](https://github.com/warpem/torch-projectors) (`v0.13.1`, Tegunov et al.).
