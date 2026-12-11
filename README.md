# TritonCryoEM (`v0.1.1`)

**English | [中文文档 (README_ZH.md)](README_ZH.md) | [中文实验总报告 (BENCHMARK_REPORT_ZH.md)](BENCHMARK_REPORT_ZH.md) | [🚀 `v0.2.0` NVIDIA Speedup Roadmap](ROADMAP.md)**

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

## Cross-Vendor 7-GPU / 5-Architecture Benchmark Highlights ($N = 1,024$ Particles, $M = 64$ Poses)

Evaluated with **zero kernel source modifications** across **seven GPU models (8 independent systems) spanning five distinct microarchitectures** (`RDNA 3`, `RDNA 4`, `Turing`, `Ada Lovelace`, `Blackwell`) and six cache tiers (`Laptop APU` $\to$ `4 MiB` $\to$ `32 MiB` $\to$ `64 MiB` $\to$ `72 MiB` $\to$ `96 MiB`) under the identical SHA-256 locked referee (`cryo_bench_harness.py`):

| Box $D$ (`3D Vol`) | Radeon 780M (`gfx1103` iGPU) `V2` | Tesla T4 (`4MB` L2) C++ / `V2` | RTX 4060 Ti (`32MB` L2) `V2` | RTX 4080 (`64MB` L2) `V2` [`V1`] | RX 9070 XT (`64MB` IC) `V2` | RTX 4090 (`72MB` L2) `V2` | RTX 5090 (`96MB` L2) `cu128` / `cu132` `V2` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **64** (`1.03 MiB`) | `1.69 / 14.82` | `34.13/4.16` \| `0.89/8.01` | `0.44 / 3.98` | `0.56 / 8.58` [`1.42`] | **`0.38 / 1.48`** | `0.59 / 1.78` | **`0.23/2.01`** \| `0.46/1.50` |
| **128** (`8.12 MiB`) | `6.30 / 46.92` | `122.8/24.8` \| `3.06/22.1` | `1.62 / 13.21` | `1.73 / 21.40` [`4.55`] | **`1.21 / 4.36`** | `1.19 / 2.68` | **`0.66/3.28`** \| `1.10/2.45` |
| **192** (`27.28 MiB`) | `14.87 / 105.97` | `292.2/89.5` \| `8.00/36.8` | `3.69 / 30.56` | `4.31 / 21.79` [`10.07`] | **`2.27 / 9.89`** | **`3.05 / 5.09`** | **`1.46/5.36`** \| **`1.68/3.99`** |
| **256** (`64.50 MiB`) | `33.24 / 179.47` | `576.2/154.7` \| `15.4/63.1` | `6.28 / 47.61` | `7.48 / 30.81` [`19.93`] | **`4.10 / 16.22`** | **`5.04 / 8.32`** | **`2.58/9.76`** \| **`3.61/6.13`** |
| **320** (`125.78 MiB`) | `42.30 / 295.05` | `897.5/327.8` \| `25.8/99.5` | `9.87 / 69.91` | `11.55 / 39.19` [`40.01`] | **`6.78 / 28.41`** | **`7.50 / 12.90`** | **`4.08/14.20`** \| **`5.60/9.57`** |

*(Entries report `E-step / M-step` latency in ms. Key highlights: **[1]** On **RTX 4090** & **RTX 5090 (`cu132`)**, our lock-free CSR Brick Gather (`V2`) beats `V1` Atomic Scatter on **both** E-step and M-step across all production box sizes $D \ge 192$ (up to **1.71× faster** at $D=320$, reaching **`13.01 ms` [`76.9 iter/s`]** full $320^3$ E+M with CUDA Graph on RTX 5090 `cu132`!); **[2]** On fused E-step, the `$599` **RX 9070 XT** beats both `$1,199` **RTX 4080** and `$1,599` **RTX 4090** across $D=192\dots 320$, and delivers **1.79× higher E+M throughput per `$1,000` MSRP** than RTX 4090 at $D=192$ (`137.4` vs `76.9 iter/s/$1k`); **[3]** Even a **Radeon 780M laptop integrated GPU** runs $D=320$ in `<2.0 GiB` shared RAM, outrunning datacenter Tesla T4 CUDA C++ by **3.16×–3.63×**! All raw JSONs are organized in [`benchmarks/results/`](benchmarks/results/) and [`benchmarks/MULTI_GPU_MATRIX.md`](benchmarks/MULTI_GPU_MATRIX.md).)*

> **🚀 Next-Version Preview (`v0.2.0` NVIDIA Speedup Roadmap — [`ROADMAP.md`](ROADMAP.md))**: Code-level audit across our 7-GPU dataset revealed why RX 9070 XT (`32` WGPs) beat 76–128 SM NVIDIA GPUs on E-step: $T = 128 < 2 \cdot \text{SM}$ pushed RTX 4080 / 4090 / 5090 into a narrow `(4, 8, 128)` Split-K fallback (`20.38M` atomic additions at $D=320$), whereas RX 9070 XT took the zero-atomic `(16, 32, 32)` unsplit register path (`4×` lower operand traffic). Eliminating this Split-K cliff, adding per-operator `algorithm="auto"` dispatch, and fusing 4 CSR setup launches are scheduled for **`v0.2.0`** — see **[`ROADMAP.md`](ROADMAP.md)** for full mathematical & ISA details!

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

The M-step uses the following V1 scatter defaults for full-radius, unshifted linear inputs with CTF parameters and no particle weights. The device and box entries come from earlier benchmarks. **Hardware validation of the revised dispatch is pending** for every row.

| Device | Particles | Box sides using V1 scatter |
| --- | ---: | --- |
| RTX 4060 Ti | 1,024 | 64, 128, 192, 256 |
| RTX 4060 Ti | 512 | 192 |
| RTX 4080 | 1,024 | 64, 128, 192, 256, 320 |
| RTX 4090 | 1,024 | 64 |
| RTX 5090 | 1,024 | 64, 128 |
| Tesla T4 | 1,024 | 64, 128 |

Other device/shape combinations and other input options default to V2, including HIP devices. Explicit V1 and V2 entry points remain available. On a 4060 Ti at D=320, explicit V1 is an option when working memory is the priority.

Run `python benchmarks/benchmark_dispatch.py --box 192` to compare the E-step and M-step paths on the same inputs. On an RTX 5090 with 1,024 particles, add `--calibrate-mstep` for D=192, 256 or 320 to save a local choice for that box. After the accuracy checks pass, the benchmark saves the path with lower warm median latency. The report lists the default used during measurement and the newly saved choice separately. Profiles live under `$XDG_CACHE_HOME/triton-cryoem` (default `~/.cache/triton-cryoem`) and match the device, OS release, PyTorch/CUDA build, Triton version and input shape. Restart existing workers to pick up a recalibration. Rerun calibration after a driver change.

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

1. **Download [`friend_benchmark_kit/TritonCryoEM_Friend_Bench_v0.1.1.zip`](friend_benchmark_kit/TritonCryoEM_Friend_Bench_v0.1.1.zip)** (also attached on the [`v0.1.1` Release](../../releases/tag/v0.1.1) page, or use [`friend_benchmark_kit/`](friend_benchmark_kit/)) and extract it anywhere.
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
├── ROADMAP.md                           # v0.2.0 NVIDIA Split-K, auto-dispatch & CSR fusion roadmap
├── BENCHMARK_REPORT.md                  # Full English Roofline, ISA & macromolecular report
├── BENCHMARK_REPORT_ZH.md               # Full Chinese report
├── SPEC.md                              # Immutable mathematical specification (SHA-256 locked)
├── HARDWARE_FACTS.md                    # Measured RX 9070 XT baseline hardware dossier (SHA-256 locked)
├── 01_probe_roofline.py                 # 8 MiB cache vs 512 MiB DRAM probe (SHA-256 locked)
├── cryo_bench_harness.py                # Physical adjointness & benchmark referee (SHA-256 locked)
├── triton_cryoem_kernels.py             # Single-source Triton V1 & V2 ROCm/CUDA kernels
├── triton_cryoem/                       # Standard importable Python package (`import triton_cryoem`)
├── tests/                               # Pytest unit test suite (`test_cryoem_operators.py`)
├── benchmarks/                          # Multi-GPU benchmark suite, results & hardware telemetry
│   ├── results/                         # Verified per-GPU JSON results (7 GPUs / 8 systems)
│   ├── hw_telemetry/                    # .amdgcn ISA registers, ADL2 & nvidia-smi live power/clocks
│   ├── audits/                          # Offline CUDA sm_75 compilation & codegen audits
│   ├── MULTI_GPU_MATRIX.md              # Auto-generated 110-row cross-vendor summary table
│   ├── validate_empiar10028_ribosome.py # Real EMPIAR-10028 80S ribosome Gold-Standard pipeline
│   ├── reconstruct_empiar10028_full_360.py # Full 93,852-particle native D=360 streaming pipeline
│   └── generate_paper_figures.py        # Reproducible 300-DPI figure generator
├── friend_benchmark_kit/                # Self-contained 1-click Windows/Linux community benchmark kit
├── results_empiar10028/                 # Reconstructed 80S ribosome metrics & ChimeraX .cxc scripts
├── figures/                             # 300-DPI PNG + vector PDF main figures & style profile
└── docs/                                # Extended V2 kernel design notes
```

---

## Code & Data Availability

* **Source Code**: Released under the [MIT License](LICENSE) (`v0.1.1`; Zenodo archival Concept DOI [`10.5281/zenodo.25093950`](https://doi.org/10.5281/zenodo.25093950) provided in [`CITATION.cff`](CITATION.cff)).
* **Experimental Cryo-EM Data**: Real macromolecular validation uses publicly deposited *Plasmodium falciparum* 80S ribosome particle stacks and CTF metadata from **EMPIAR-10028** (Wong et al., *eLife* 2014; reference map **EMD-2660**).
* **Baseline Acknowledgments**: Cross-vendor C++/CUDA baseline comparisons use [`warpem/torch-projectors`](https://github.com/warpem/torch-projectors) (`v0.13.1`, Tegunov et al.).
