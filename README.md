# TritonCryoEM (`v0.1.2`)

**English | [中文文档 (README_ZH.md)](README_ZH.md) | [中文实验总报告 (BENCHMARK_REPORT_ZH.md)](BENCHMARK_REPORT_ZH.md) | [🚀 `v0.2.0` Speedup & High-Res Math Roadmap](ROADMAP.md)**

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
5. **Formal Adjointness & Full-Dataset `3.35 Å` Atomic-Detail Macromolecular Validation**:
   Verified to satisfy the exact discrete real inner-product adjointness identity $\langle \mathcal{P}V, Y \rangle_{\mathbb{R},2} = \langle V, \mathcal{P}^*Y \rangle_{\mathbb{R},3}$ to **$\varepsilon_{\text{pair}} < 10^{-7}$** in GPU FP32 across AMD `gfx906`/`gfx1201` and NVIDIA `sm_75`–`sm_120`, and validated end-to-end across all **93,650 curated native $360 \times 360$ (`1.34 Å/px`) particles** of **EMPIAR-10028** (*P. falciparum* 80S ribosome) on a `$599` RX 9070 XT — reaching a Chen et al. (2013) phase-randomized **`FSC_true = 3.35 Å`** (`21.62 s` combined E+M pure GPU kernel time; external map-to-map `FSC_0.143 = 3.17 Å` / `FSC_0.5 = 3.62 Å` against published RELION **EMD-2660**).
6. **Trading 98% Saved Working VRAM & Compute Time for Higher Physical Resolution (`D = 360 → 1024³` + Fourier Oversampling)**:
   Eliminating 4D intermediate slice materialization frees **tens to hundreds of gigabytes of VRAM** (`31.8 GiB` at $D=360$ up to `256.5 GiB` at $D=1024$), allowing single **16 GiB consumer GPUs** to directly run **large anti-delocalization particle boxes up to $D = 1024^3$** (`5.31 / 7.54 GiB` E/M peak VRAM) and **$1.5{\times}/2.0{\times}$ Fourier-oversampled gridding** ($540^3$ / $720^3$) with zero kernel modifications.

![Workflow Comparison — Unfused 4D DRAM Materialization vs. TritonCryoEM Zero-Materialization Stream & CSR Gather](figures/fig_workflow_comparison.png)

---

## Cross-Vendor 8-GPU (9 Systems) × 6-Architecture Benchmark Highlights ($N = 1,024$ Particles, $M = 64$ Poses)

Evaluated with **zero kernel source modifications** across **eight GPU models (9 independent systems, 2018–2026) spanning six distinct microarchitectures** (`Vega 20 GCN 5.1 Wave64`, `RDNA 3`, `RDNA 4`, `Turing`, `Ada Lovelace`, `Blackwell`) and seven memory/cache tiers (`Laptop APU` $\to$ `4 MiB` $\to$ `32 MiB` $\to$ `64 MiB` $\to$ `72 MiB` $\to$ `96 MiB` + `HBM2`) under the identical SHA-256 locked referee (`cryo_bench_harness.py`):

| Box $D$ (`3D Vol`) | Radeon 780M (`gfx1103` iGPU) `V2` | Instinct MI50 (`gfx906` Wave64) `V2` | Tesla T4 (`4MB` L2) C++ / `V2` | RTX 4060 Ti (`32MB` L2) `V2` | RTX 4080 (`64MB` L2) `V2` [`V1`] | RX 9070 XT (`64MB` IC) `V2` | RTX 4090 (`72MB` L2) `V2` | RTX 5090 (`96MB` L2) `cu128` / `cu132` `V2` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **64** (`1.03 MiB`) | `1.69 / 14.82` | `0.67 / 4.47` | `34.13/4.16` \| `0.89/8.01` | `0.44 / 3.98` | `0.56 / 8.58` [`1.42`] | **`0.38 / 1.48`** | `0.59 / 1.78` | **`0.23/2.01`** \| `0.46/1.50` |
| **128** (`8.12 MiB`) | `6.30 / 46.92` | `1.94 / 10.27` | `122.8/24.8` \| `3.06/22.1` | `1.62 / 13.21` | `1.73 / 21.40` [`4.55`] | **`1.21 / 4.36`** | `1.19 / 2.68` | **`0.66/3.28`** \| `1.10/2.45` |
| **192** (`27.28 MiB`) | `14.87 / 105.97` | `4.28 / 21.92` | `292.2/89.5` \| `8.00/36.8` | `3.69 / 30.56` | `4.31 / 21.79` [`10.07`] | **`2.27 / 9.89`** | **`3.05 / 5.09`** | **`1.46/5.36`** \| **`1.68/3.99`** |
| **256** (`64.50 MiB`) | `33.24 / 179.47` | `7.45 / 38.49` | `576.2/154.7` \| `15.4/63.1` | `6.28 / 47.61` | `7.48 / 30.81` [`19.93`] | **`4.10 / 16.22`** | **`5.04 / 8.32`** | **`2.58/9.76`** \| **`3.61/6.13`** |
| **320** (`125.78 MiB`) | `42.30 / 295.05` | `11.84 / 57.27` | `897.5/327.8` \| `25.8/99.5` | `9.87 / 69.91` | `11.55 / 39.19` [`40.01`] | **`6.78 / 28.41`** | **`7.50 / 12.90`** | **`4.08/14.20`** \| **`5.60/9.57`** |

*(Entries report `E-step / M-step` latency in ms. Key highlights: **[1]** On **RTX 4090** & **RTX 5090 (`cu132`)**, lock-free CSR Brick Gather (`V2`) beats `V1` Atomic Scatter on **both** E-step and M-step across all production box sizes $D \ge 192$ (up to **1.71× faster** at $D=320$, reaching **`13.01 ms` [`76.9 iter/s`]** full $320^3$ E+M with CUDA Graph on RTX 5090 `cu132`!), and `v0.1.2` incorporates **PR #1**'s Ada 1-wave unsplit E-step threshold + device-scoped M-step auto-dispatcher; **[2]** On fused E-step, the `$599` **RX 9070 XT** delivers **1.79× higher E+M throughput per `$1,000` MSRP** than RTX 4090 at $D=192$ (`137.4` vs `76.9 iter/s/$1k`); **[3]** Backward compatibility spans all the way to a **2018 AMD Instinct MI50 (`gfx906`, Wave64 HBM2)** (`eps_pair = 3.88e-8`, `11.84 / 57.27 ms` at $D=320$) and a **Radeon 780M laptop iGPU** (`<2.0 GiB` shared RAM, **3.16×–3.63×** faster than datacenter Tesla T4 CUDA C++)! All raw JSONs/logs live in [`benchmarks/results/`](benchmarks/results/).)*

---

## Full 93,650-Particle `3.35 Å` Atomic-Detail Reconstruction & Trading Saved VRAM/Time for Higher Resolution

![Full 93,650-Particle EMPIAR-10028 80S Ribosome 3.35 Å Atomic Fit & Guinier Sharpening](figures/fig4_full94k_80S_atomic_fit_and_guinier.png)

### 1. Full-Dataset `EMPIAR-10028` 80S Ribosome at `3.35 Å` (`21.62 s` Combined E+M Pure GPU Time)
Streaming all **93,650 curated native $360 \times 360$ (`1.34 Å/px`) particles** across all 1,079 hosted `.mrcs` stacks on the 16 GiB **RX 9070 XT** (`M=64, HAS_SHIFTS=True`) achieves:
* **Pure GPU Kernel Wall Time**: **`0.85 s`** (Fused E-Step across 93,650 particles × 64 poses) + **`20.77 s`** (Lock-Free CSR Gather M-Step across Half-A & Half-B) = **`21.62 s` combined E+M** (`26.45 s` total GPU time including 2D `rfft2`).
* **Rigorous Resolution & Atomic Fit**: **`FSC_true = 3.35 Å`** after Chen et al. (2013) high-resolution phase randomization (`< 7.0 Å`, 2-shell transition guard), automatic Rosenthal–Henderson $C_{\text{ref}}$-weighted Guinier sharpening (**`B_auto = -139.7 Å²`**, $R^2 = 0.975$), external map-to-map **`FSC_0.143 = 3.17 Å`** (`FSC_0.5 = 3.62 Å`) against published RELION **EMD-2660**, crisp canonical Watson–Crick rRNA base-pair rungs (**PDB 3J79** Chain A), and `Phe50`/`Trp51` aromatic rings refined in headless **Coot 1.3.3** (`0.526 Å` RMS displacement, `+2.62%` mean map density).

### 2. New Discovery: Trading 98% Saved VRAM & Speed for Ultra-Large Boxes ($D \to 1024^3$) and Fourier Oversampling
In high-resolution cryo-EM, **high-defocus CTF delocalization** radially shifts 2–3 Å signal outward by $\delta(f) \approx |\lambda \Delta f\, f - C_s \lambda^3 f^3|$ ($> 120\text{–}240\text{ Å}$ per side), while 3D Fourier gridding accuracy benefits from $1.5{\times}\text{–}2.0{\times}$ zero-padded oversampling. Unfused `[N, M, D, H]` pipelines hit a hard memory wall (`71.5–256.5 GiB`), preventing laboratories with 16–24 GiB cards from extracting large unclipped particle boxes or running oversampled grids.

Because `TritonCryoEM` eliminates 4D intermediate slice buffers entirely, **a single 16 GiB consumer RX 9070 XT directly executes up to $D = 1024^3$ with zero kernel edits** ([`benchmarks/results/largebox_and_oversampling_gfx1201.json`](benchmarks/results/largebox_and_oversampling_gfx1201.json)):

| Box Size $D$ | Cryo-EM Regime (`M=64, HAS_SHIFTS=True`) | 3D Complex Half-Volume | Unfused 4D Slice Tensor ($N=1024$) | Triton V2 E-Step Peak VRAM / Throughput | Triton V2 M-Step Peak VRAM / Throughput | Est. 93.7k-Particle Single-Pass E+M |
|---:|---|---:|---:|---:|---:|---:|
| **`360³`** | Native $1.0\times$ 80S Ribosome (`1.34 Å/px`) | `179.0 MiB` | `31.8 GiB` *(OOM 16G)* | **`0.48 GiB`** / `5.94 MPose-P/s` | **`0.63 GiB`** / `23.97 kSlices/s` | `~4.9 s` |
| **`512³`** | Large Anti-Delocalization Extraction Box | `514.0 MiB` | `64.2 GiB` *(OOM 48G)* | **`1.11 GiB`** / `2.64 MPose-P/s` | **`1.49 GiB`** / `13.15 kSlices/s` | `~9.4 s` |
| **`540³`** | **$1.5\times$ Fourier Oversampling** ($\varepsilon_{\text{pair}} = 5.77\times 10^{-7}$) | `602.9 MiB` | `71.5 GiB` *(OOM 64G)* | **`1.26 GiB`** / `2.48 MPose-P/s` | **`1.71 GiB`** / `12.80 kSlices/s` | `~9.7 s` |
| **`720³`** | **$2.0\times$ Oversampling** (RELION `pad=2`, $\varepsilon_{\text{pair}} = 3.61\times 10^{-8}$) | `1.39 GiB` | `126.9 GiB` *(OOM 80G)* | **`2.58 GiB`** / `1.40 MPose-P/s` | **`3.55 GiB`** / `7.15 kSlices/s` | `~17.4 s` |
| **`1024³`** | **Giant Viral Capsid / Full CTF Delocalization Box** ($N=128$) | **`4.01 GiB`** | **`256.5 GiB`** *(>3× H100)* | **`5.31 GiB`** / `0.42 MPose-P/s` | **`7.54 GiB`** / `2.85 kSlices/s` | `~47.1 s` |

On a **2,947-particle native $360 \times 360$ `EMPIAR-10028` ablation** with fixed poses/CTF, trading a fraction of saved VRAM/time for higher-order interpolation or Fourier oversampling + $\operatorname{sinc}^2$ gridding correction measurably improves peripheral density fidelity and external agreement with published RELION **EMD-2660**:

| Gridding Mode (`2,947` Native `360×360` Particles) | Padded 3D Grid | Pure GPU M-Step | Unmasked Half-Map $\text{FSC}_{0.143}$ | External `vs EMD-2660` $\text{FSC}_{0.143}$ | High-Freq $\overline{\text{FSC}}_{8\to 3.6\text{ Å}}$ | Outer-Shell ($95\text{–}145\text{ Å}$) Real-Space CC |
|---|---:|---:|---:|---:|---:|---:|
| **`1.0×` Trilinear** | $360^3$ | **`0.60 s`** | `21.28 Å` | `4.596 Å` | `0.1829` | `0.4105` |
| **`1.0×` Catmull–Rom Tricubic** | $360^3$ | `8.49 s` | **`14.81 Å`** | **`4.479 Å` (`+0.12 Å`)** | **`0.1876`** | `0.4102` |
| **`1.5×` Oversampled + $\operatorname{sinc}^2$** | $540^3$ | **`3.57 s`** | `20.33 Å` | **`4.481 Å` (`+0.12 Å`)** | `0.1839` | **`0.4131`** |
| **`2.0×` Oversampled + $\operatorname{sinc}^2$** (RELION `pad=2`) | $720^3$ | **`2.71 s`** | `20.34 Å` | **`4.482 Å` (`+0.12 Å`)** | `0.1832` | **`0.4131`** |

*(Notably, **$1.5\times$ oversampling ($540^3$) already 100% saturates the peripheral anti-aliasing correlation gain of $2.0\times$ ($720^3$)** at **$2.37\times$ smaller 3D voxel memory**!)*

> **🚀 Quantified `v0.2.0` Speedup & High-Resolution Roadmap ([`ROADMAP.md`](ROADMAP.md))**: First-principles headroom modeling (`Carbon × Astra`) pruned low-yield branches (`~1–2×10⁻⁴ Å` from heavy Kaiser–Bessel kernels beyond $1.5\times$ padding, `0` ideal continuum gain from unmasked Fourier PCG, and `0.018–0.024 Å` from continuous Newton refinement below $0.35^\circ$) to focus `v0.2.0` on highest-leverage extensions: **(1)** decoupling re-extracted anti-delocalization particle windows ($L_p$) from compact 3D volumes ($L_v$) via $\mathbf{q} = (L_v/L_p)R\mathbf{k}$ (**`6.58×–18.90×` 3D VRAM reduction** while recovering `15%–84%` clipped high-defocus / sub-2 Å signal); **(2)** coarse-to-fine per-particle local $SO(3)$ search stopping at $0.35^\circ$ (**`~0.10–0.14 Å`** sensitivity over $0.9^\circ$) + $2D^2\sigma_{\text{pix}}^2$-calibrated posterior integration (`99.9%` retained mass, `0×` 2D spectrum duplication); **(3)** single-volume CSR **Ewald sphere curvature correction** ($X_s(-\mathbf{k}) = \overline{X_{-s}(\mathbf{k})}$) targeting 200 kV sub-2.5 Å (`51%–72%` flat-slice SNR loss) and `500–800 Å` viral capsids (`80%–98%` shell coherence loss at `3.5–3.0 Å`); and **(4)** Blackwell `sm_120` (`170 SMs`) unsplit E-step dispatch + 4-launch CSR setup fusion (`≤ 1.44×` launch ceiling).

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

1. **Download [`friend_benchmark_kit/TritonCryoEM_Friend_Bench_v0.1.2.zip`](friend_benchmark_kit/TritonCryoEM_Friend_Bench_v0.1.2.zip)** (also attached on the [`v0.1.2` Release](../../releases/tag/v0.1.2) page, or use [`friend_benchmark_kit/`](friend_benchmark_kit/)) and extract it anywhere.
2. **One-Click Launch**:
   * **Windows 10/11**: Double-click **`一键测试显卡性能_Windows.bat`** (uses disk-backed `_triton_selfcheck.py` to detect existing GPU PyTorch+Triton, or auto-bootstraps an isolated `.bench_venv` with `cu128` Blackwell support inside the folder, and runs per-box subprocess isolation to prevent Windows pagefile/commit exhaustion at $D=320$ — **zero Visual Studio / CUDA Toolkit required, zero global changes**).
   * **Linux / WSL2 / Cloud**: Run `bash run_friend_benchmark.sh`.
3. **Submit Your ~40 KB Result Bundle**:
   Open a [**GPU Benchmark Submission Issue**](../../issues/new?template=gpu_benchmark_submission.yml) and drag-and-drop the generated `results_out/回传结果包_<GPU>_<TIMESTAMP>.zip`! Maintainers can ingest all community zips in one command via `python benchmarks/summarize_4gpu_matrix.py --friend-zips <dir>/*.zip`.

---

## Repository Structure

```text
triton-cryoem/
├── pyproject.toml                       # Zero-C++-dependency Python package config (v0.1.2)
├── LICENSE                              # MIT License
├── CITATION.cff                         # Zenodo / GitHub citation metadata
├── ROADMAP.md                           # v0.2.0 GPU speedup & high-resolution math roadmap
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
│   ├── results/                         # Verified per-GPU JSON/logs (8 GPUs / 9 systems + D=1024)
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

* **Source Code**: Released under the [MIT License](LICENSE) (`v0.1.2`; Zenodo archival Concept DOI [`10.5281/zenodo.25093950`](https://doi.org/10.5281/zenodo.25093950) provided in [`CITATION.cff`](CITATION.cff)).
* **Experimental Cryo-EM Data**: Real macromolecular validation uses publicly deposited *Plasmodium falciparum* 80S ribosome particle stacks and CTF metadata from **EMPIAR-10028** (Wong et al., *eLife* 2014; reference map **EMD-2660**).
* **Baseline Acknowledgments**: Cross-vendor C++/CUDA baseline comparisons use [`warpem/torch-projectors`](https://github.com/warpem/torch-projectors) (`v0.13.1`, Tegunov et al.).
