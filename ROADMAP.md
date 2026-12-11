# TritonCryoEM `v0.2.0` Roadmap & Next-Version NVIDIA / Cross-Vendor Optimization Preview

*(English & 中文双语技术路线预告 — Derived from 8-system bare-metal & cloud telemetry across RDNA 3, RDNA 4, Turing, Ada Lovelace, and Blackwell GPUs)*

---

## Why a `$599` RX 9070 XT Outran `$1,199` RTX 4080 & `$1,599` RTX 4090 on `v0.1.x` Fused E-Step — And How `v0.2.0` Unlocks Massive Free NVIDIA Speedups

During our 7-GPU community benchmark campaign (`v0.1.0`–`v0.1.1`) under the immutable SHA-256 referee (`cryo_bench_harness.py`), bare-metal measurements revealed a striking microarchitectural surprise on Fused E-Step pose search ($N = 1,024$ particles, $M = 64$ poses):

| Box $D$ | RX 9070 XT (`64 CUs / 32 WGPs`, `$599`) | RTX 4080 (`76 SMs`, `$1,199`) | RTX 4090 (`128 SMs`, `$1,599`) | RTX 5090 (`170 SMs`, `$1,999`) |
|---:|---:|---:|---:|---:|
| **192** | **`2.267 ms`** (`28.9 MPose/s`) | `4.306 ms` (`15.2 MPose/s`) | `3.046 ms` (`21.5 MPose/s`) | `1.457 ms` (`45.0 MPose/s`) |
| **256** | **`4.100 ms`** (`16.0 MPose/s`) | `7.479 ms` (`8.76 MPose/s`) | `5.038 ms` (`13.0 MPose/s`) | `2.580 ms` (`25.4 MPose/s`) |
| **320** | **`6.779 ms`** (`9.67 MPose/s`) | `11.551 ms` (`5.67 MPose/s`) | `7.503 ms` (`8.73 MPose/s`) | `4.075 ms` (`16.1 MPose/s`) |

Joint code-level & ISA audit (`Carbon × Astra`) uncovered **four concrete, non-overfitted optimizations** scheduled for **`v0.2.0`** that will unlock substantial free performance on high-SM NVIDIA Ada (`sm_89`) and Blackwell (`sm_120`) GPUs while further accelerating AMD ROCm:

---

### 1. Eliminating the High-SM `Split-K` Threshold Cliff on NVIDIA (`RTX 4080 / 4090 / 5090`)
* **Root Cause Identified**: In `v0.1.x`, `triton_estep_pose_search_v2` partitions the `[N, M] = [1024, 64]` score matrix into $T = \lceil N/16 \rceil \cdot \lceil M/32 \rceil = 128$ tiles and triggers `Split-K` whenever $T < 2 \times \texttt{multi\_processor\_count}$:
  * On **RX 9070 XT** (`multi_processor_count = 32` WGPs $\implies 2 \times 32 = 64 \le 128$), execution selects the **unsplit `(16, 32, 32)` 2D register-accumulated kernel**: **128 CTAs**, **0 atomic additions**, `65,536` final stores, and only **`0.875 B`** of ideal operand requests per frequency residual.
  * On **RTX 4080 (`76 SMs`)**, **RTX 4090 (`128 SMs`)**, and **RTX 5090 (`170 SMs`)**, $T = 128 < 2 \times \text{SMs}$ forces the **Split-K `(4, 8, 128)` fallback**: spawning **`636,928` CTAs** and executing **`20,381,696` global FP32 `tl.atomic_add` score updates** at $D=320$, with **`3.50 B`** (`4×` higher!) operand request traffic per residual!
* **`v0.2.0` Fix**: Replace the naive $T < 2 \cdot \text{SM}$ heuristic with wave-quantized tile sizing (`(16, 16)` / `(16, 32)` / `(32, 16)` unsplit tiles whenever $T \ge 0.75 \cdot \text{SM}$, or bounded `SPLIT_K in {2, 4}` static partial reduction without narrow `4×8` tiles), eliminating >20 million atomic additions per E-step on RTX 4080 / 4090 / 5090.

### 2. Per-Operator Hardware-Aware Dispatch (`algorithm="auto"`)
* **Empirical Discovery Across 7 GPUs**:
  * **E-Step**: `V2` (2D Morton slice cache + compact 3-component particle feature contraction) beats `V1` across **every tested GPU and every box size** (`1.5×–6.4×`).
  * **M-Step**:
    * On **AMD RDNA 3 (`780M`) & RDNA 4 (`RX 9070 XT`)**, `V2` Lock-Free CSR Plane-to-Brick Gather wins across **all box sizes** (`10.1×–10.5×` over `V1`).
    * On **NVIDIA RTX 4090 (`torch 2.11+cu128`) & RTX 5090 (`torch 2.12+cu132`)**, `V2` CSR Brick Gather **also beats `V1` Atomic Scatter across all production Cryo-EM sizes $D \ge 192$** (`RTX 4090` $D=320$: `12.90 ms` V2 vs `22.08 ms` V1, **`1.71×` faster**; `RTX 5090 cu132` $D=320$: `9.57 ms` V2 vs `15.12 ms` V1, **`1.58×` faster**, CUDA Graph full E+M = **`13.01 ms`**!).
    * At small cached box sizes ($D \le 128$) on NVIDIA Ada/Blackwell, dedicated in-L2 hardware `atomicAdd` units allow `V1` Scatter (`0.49–1.81 ms`) to avoid CSR setup overhead.
* **`v0.2.0` Feature**: Introduce `algorithm="auto"` in `triton_cryoem` high-level wrappers (selecting optimal **per-operator** `V2 E-step` + `V1/V2 M-step` outside CUDA/HIP Graph capture while respecting `V2`-exclusive `shifts` and `interpolation="cubic"` capabilities, and keeping explicit `v1`/`v2` entry points 100% intact for ablation benchmarks).

### 3. Four-Launch CSR Setup Fusion in Lock-Free `V2` M-Step
* **Target**: Reduce Windows WDDM and small-$D$ eager launch overhead in `triton_mstep_backproject_v2` (currently 8 Triton kernels + 4 buffer zeroings + 1 prefix scan) without introducing host synchronization or breaking `CUDAGraph` capture:
  1. Fuse `_ctf_coeff_kernel` and `_gather_geometry_v2` (identical `ceil(N / 128)` per-particle grid) into a single preparation kernel;
  2. Combine multi-buffer zero initialization;
  3. Replace the post-`cumsum` `counts.zero_()` launch + upward atomic cursor with a **countdown CSR insertion cursor** (`old = tl.atomic_add(counts + brick_id, -1); slot = ends[brick_id] - old`), eliminating an entire global buffer reset pass.

### 4. `CUDA 13.2` (`cu132`) Recommendation for NVIDIA Blackwell (`sm_120`)
* Comparing our two independent **RTX 5090** submissions (`Linux PyTorch 2.10+cu128` vs `Windows PyTorch 2.12+cu132`): moving from `cu128` to **`cu132`** accelerated `_brick_gather_v2` (`D=192..320` M-step) by **33%–49%** (`14.20 ms -> 9.57 ms` at $D=320$) due to improved `ptxas` register allocation on Blackwell `sm_120` 64-voxel brick accumulators.

---

## 中文版新版本 (`v0.2.0`) N 卡与跨平台提速路线预告

基于目前收集到的 **7 款显卡、8 套实测环境**（覆盖轻薄本核显 `Radeon 780M`、`Tesla T4`、`RTX 4060 Ti`、`RTX 4080`、`RX 9070 XT`、`RTX 4090` 以及两台不同系统/CUDA 版本的 `RTX 5090`），我们与 **Astra** 联合定位了 N 卡在下一版本（`v0.2.0`）可直接解锁的三大性能富矿：

1. **解除高 SM 数量 N 卡（4080 / 4090 / 5090）上的 `Split-K` 阈值悬崖**：
   当前 `v0.1.x` 在 $N=1024, M=64$ 下共有 $T=128$ 个二维分块；`RX 9070 XT`（ROCm 报告 `32` WGP）恰好命中**无原子写 `(16, 32, 32)` 整块寄存器累加路径**（这也是为什么 `$599` 的 9070 XT 在 E-step 上以 `2.27 ms` 反超了 `$1,599` 的 RTX 4090 `3.05 ms`！），而 `76~170 SM` 的高端 N 卡因 $T < 2\times \text{SM}$ 跌入了 `Split-K (4, 8, 128)` 分支，产生了 **2,038 万次 `atomic_add`** 与 4 倍操作数请求流量。`v0.2.0` 优化该分派启发式与二维分块尺寸后，**RTX 4080 / 4090 / 5090 的 E-step 吞吐将迎来大幅免费跃升**！
2. **`CUDA 13.2 (cu132)` 对 Blackwell (`RTX 5090`) 无锁 Gather 的巨大加成 & `V2` 在 4090/5090 大尺寸上的全面反超**：
   最新合入的 **RTX 4090** 与第二张 **RTX 5090 (`cu132`)** 实测证实：在真实电镜主流生产尺寸（$D \ge 192$）下，**`Triton V2`（无锁 CSR 砖块 Gather）绝非“仅对 A 卡有效”——它在 RTX 4090 与 RTX 5090 (`cu132`) 的 M-step 上同样全面击败了 `V1` 原子写 Scatter**（在 $D=320$ 下，RTX 4090 `V2` `12.90 ms` vs `V1` `22.08 ms` 快 **1.71×**；RTX 5090 `cu132` `V2` `9.57 ms` vs `V1` `15.12 ms` 快 **1.58×**，较 `cu128` 更是提速 **48%**，开启 CUDA Graph 后单卡每秒可跑 **76.9 轮**完整 $320^3$ E+M 精修！）。
3. **按算子独立混合自适应调度（`algorithm="auto"`）与 CSR 前置 4 算子融合**：
   在 `v0.2.0` 中支持小盒尺寸（$D \le 128$）N 卡自动采用 `V2 E-step + V1 L2-Atomic M-step`、中大尺寸与全尺寸 A 卡自动采用 `V2 E-step + V2 Gather M-step`，并通过倒计时原子游标（`atomic_add(counts, -1)`）与几何/CTF 预计算融合削减 Windows WDDM 下的小算子启动开销。
