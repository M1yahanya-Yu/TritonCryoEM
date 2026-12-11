# TritonCryoEM (`v0.1.1`) —— 中文说明文档

**[English README](README.md) | 中文文档 | [中文实验总报告](BENCHMARK_REPORT_ZH.md) | [🚀 `v0.2.0` N卡提速路线预告 (ROADMAP.md)](ROADMAP.md)**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1AtxKD1TFsxyppoJvQfzZQDQEpY5BNyFt)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25093950.svg)](https://doi.org/10.5281/zenodo.25093950)
[![License: MIT](https://img.shields.io/badge/License-MIT-004B87.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-2E6A9B.svg)](pyproject.toml)
[![Backends: AMD ROCm & NVIDIA CUDA](https://img.shields.io/badge/Triton-AMD%20ROCm%20%7C%20NVIDIA%20CUDA-C78A49.svg)](triton_cryoem_kernels.py)

**零 C++ 编译依赖、单源跨平台（消费级 AMD RDNA 4 `ROCm` 与 NVIDIA `CUDA`）的冷冻电镜三维傅里叶 E-M 姿态搜索与无锁加权反投影 OpenAI Triton 算子库。**

![Figure 1 — 架构总览与真实 EMPIAR-10028 80S 核糖体重构](figures/fig1_overview_and_80S_ribosome.png)

---

## 核心特性

1. **跨阶段流式与寄存器融合（`triton_estep_pose_search`）**：
   将二维 Morton 曲线重排的三维频域切片插值（含 $k'_x < 0$ Friedel 共轭反演）、可选二维面内平移相位（`HAS_SHIFTS`）、8 系数代数化简二维像散 CTF 以及厄米加权 $L_2$ 似然归约合成为一体——彻底消除 `[N, M, D, D//2+1]` 四维中间切片张量落盘（在 $D=320, N=1024, M=64$ 下将工作显存从 `25.16 GiB` OOM 压缩 **-98.1%** 至 `486 MiB`），在**同一张 NVIDIA Tesla T4** 上较手写 CUDA C++ `warpem/torch-projectors` 提速 **34.8×–40.1×**。
2. **无锁平面到砖块 CSR Gather 三维反投影（`triton_mstep_backproject_v2`）**：
   以 $O(N \cdot D^2)$ 双非主轴平面到 $4^3$ 体素砖块稀疏关联表（CSR）无锁 Gather 替代传统 DC 球心高频冲突的 `tl.atomic_add` 原子写 Scatter，并精确维护 $k_x=0$ 与 Nyquist 厄米共轭边界面——在 **AMD Radeon RX 9070 XT** 上较原子写 Scatter 提速 **10.1×–10.5×**，在 Tesla T4 中大盒尺寸（$D=192\dots 320$）上较 `torch-projectors` CUDA C++ 提速 **2.43×–3.30×**。
3. **零源码修改横跨 AMD ROCm 与 NVIDIA CUDA**：
   通过 `IS_HIP = (torch.version.hip is not None)` 动态自适应生成 Autotune 配置：在 AMD RDNA 4（`gfx1201`，原生 Wave32，**64 MiB Infinity Cache**）上自动搜索 `waves_per_eu in {1, 2, 4}` 实现 **`0` VGPR 溢出**；在 NVIDIA CUDA（Turing `sm_75`、Ada `sm_89`、Blackwell `sm_120`）上严禁注入 `waves_per_eu` 并覆盖 `num_stages in {1, 2}`。
4. **编译期 `tl.constexpr` 零开销功能钩子（`shifts` 与 $1\times$ `cubic`）**：
   原生支持颗粒二维平移 `shifts`（`(shift_row, shift_col)` 像素单位）以及**不进行 $2\times$ 零填充（避免体积暴涨 8 倍击穿 64 MiB 缓存）的 $1\times$ 原盒尺寸可分离 $4\times 4\times 4$ Catmull-Rom 三次插值**（`interpolation="cubic"`）；默认不启用时由编译器静态剪枝，**0 额外寄存器与 0 指令开销**。
5. **物理伴随恒等式形式验证与真实 80S 核糖体闭环**：
   在 SHA-256 锁定的独立物理裁判（[`cryo_bench_harness.py`](cryo_bench_harness.py)）下，双平台 GPU FP32 实内积伴随误差均小于 $10^{-7}$（`gfx1201` `9.25e-8`，`sm_75` `9.15e-8`）；在 **EMPIAR-10028** 真实 80S 核糖体颗粒上完成金标准双半图重构，分辨率达 **$\text{FSC}_{0.143} = 7.23\text{ Å}$**，`Cross-FSC = 1.000000`。

---

## 跨阵营七卡（八套系统）× 五代架构缓存天梯一览（$N = 1,024$ 颗粒，$M = 64$ 候选姿态）

**零行算子源码修改**，在同一把 SHA-256 锁定物理裁判下横跨 **7 款代表性 GPU（8 套独立软硬件系统）**、**五代微架构**（`RDNA 3`、`RDNA 4`、`Turing`、`Ada`、`Blackwell`）与**六级缓存阶梯**（`轻薄本核显` $\to$ `4 MiB` $\to$ `32 MiB` $\to$ `64 MiB` $\to$ `72 MiB` $\to$ `96 MiB`）：

| 盒尺寸 $D$（3D 半体） | Radeon 780M (`gfx1103` 核显) `V2` | Tesla T4 (`4MB` L2) C++ \| `V2` | RTX 4060 Ti (`32MB` L2) `V2` | RTX 4080 (`64MB` L2) `V2` [`V1`] | RX 9070 XT (`64MB` IC) `V2` | RTX 4090 (`72MB` L2) `V2` | RTX 5090 (`96MB` L2) `cu128` \| `cu132` `V2` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **64** (`1.03 MiB`) | `1.69 / 14.82` | `34.13/4.16` \| `0.89/8.01` | `0.44 / 3.98` | `0.56 / 8.58` [`1.42`] | **`0.38 / 1.48`** | `0.59 / 1.78` | **`0.23/2.01`** \| `0.46/1.50` |
| **128** (`8.12 MiB`) | `6.30 / 46.92` | `122.8/24.8` \| `3.06/22.1` | `1.62 / 13.21` | `1.73 / 21.40` [`4.55`] | **`1.21 / 4.36`** | `1.19 / 2.68` | **`0.66/3.28`** \| `1.10/2.45` |
| **192** (`27.28 MiB`) | `14.87 / 105.97` | `292.2/89.5` \| `8.00/36.8` | `3.69 / 30.56` | `4.31 / 21.79` [`10.07`] | **`2.27 / 9.89`** | **`3.05 / 5.09`** | **`1.46/5.36`** \| **`1.68/3.99`** |
| **256** (`64.50 MiB`) | `33.24 / 179.47` | `576.2/154.7` \| `15.4/63.1` | `6.28 / 47.61` | `7.48 / 30.81` [`19.93`] | **`4.10 / 16.22`** | **`5.04 / 8.32`** | **`2.58/9.76`** \| **`3.61/6.13`** |
| **320** (`125.78 MiB`) | `42.30 / 295.05` | `897.5/327.8` \| `25.8/99.5` | `9.87 / 69.91` | `11.55 / 39.19` [`40.01`] | **`6.78 / 28.41`** | **`7.50 / 12.90`** | **`4.08/14.20`** \| **`5.60/9.57`** |

*(注：表中为 `E-step / M-step` 耗时 [ms]。三大新亮点：**[1]** 在电镜实验室主力卡 **RTX 4090** 与 **RTX 5090 (`CUDA 13.2`)** 上，`Triton V2` 无锁 CSR 砖块 Gather 在所有生产级尺寸 $D \ge 192$ 上**全面击败 `V1` 原子写 Scatter**（$D=320$ M-step 快 **1.58×–1.71×**，RTX 5090 `cu132` 开启 CUDA Graph 后完整 $320^3$ E+M 仅需 **`13.01 ms` [`76.9 iter/s`]**！）；**[2]** 在融合 E-step 上，`$599` 的 **RX 9070 XT** 全线反超 `$1,199` 的 **RTX 4080** 与 `$1,599` 的 **RTX 4090**（$D=192$ 每 `$1,000` 预算总吞吐为 4090 的 **1.79×**）；**[3]** **Radeon 780M 轻薄本核显**仅占 `<2.0 GiB` 共享内存跑通 $D=320$，端到端反超 Tesla T4 CUDA C++ 达 **3.16×–3.63×**！全部原始 JSON 统一整理于 [`benchmarks/results/`](benchmarks/results/) 与 [`benchmarks/MULTI_GPU_MATRIX.md`](benchmarks/MULTI_GPU_MATRIX.md)。)*

> **🚀 新版本预告（`v0.2.0` N 卡与跨平台提速路线图 —— [`ROADMAP.md`](ROADMAP.md)）**：我们与 Astra 对 7 卡实测数据做源码级审计后，发现了高端 N 卡（76–170 SM）还可白捡一截大幅提速的根因：当前 $T=128 < 2\times \text{SM}$ 使 4080/4090/5090 落入窄块 `(4,8,128)` Split-K 分支（产生 2,038 万次 `atomic_add`），而 32 WGP 的 9070 XT 命中了无原子写的 `(16,32,32)` 大分块寄存器路径！消除该 Split-K 阈值悬崖、引入按算子 `algorithm="auto"` 自适应调度及 CSR 前置 4 算子融合已列入 **[`ROADMAP.md`](ROADMAP.md)**！

完整微架构剖析、ISA 寄存器计数表与真实核糖体数据请见中文总报告 [`BENCHMARK_REPORT_ZH.md`](BENCHMARK_REPORT_ZH.md)（英文版 [`BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md)）。

---

## 快速安装（无需任何 C++/CUDA 编译工具链）

### 方案 A —— NVIDIA CUDA（Windows / Linux / Google Colab，`sm_75` 至 Blackwell `sm_120`）
```bash
# RTX 50 系 (5070 / 5070 Ti / 5080 / 5090) 推荐安装 cu128 版 PyTorch 2.7+；Windows 原生需同时确保 triton-windows 可用
pip install "torch>=2.4" "triton>=3.0" numpy
pip install -e ".[dev]"
```

### 方案 B —— AMD ROCm（Linux / WSL2 DXG，RDNA 3 / RDNA 4 `gfx1201` / CDNA）
```bash
pip install --pre torch triton --index-url https://rocm.nightlies.amd.com/v2/gfx120X-all/
pip install numpy pytest scipy mrcfile
pip install --no-build-isolation --no-deps -e .
```

---

## 发给朋友的一键显卡跨卡测试包（RTX 4080 / 5070 Ti / 5070 等）

默认 E-step 使用 V2。在 Ada（`sm_89`）上，按最大分块计算，只要分块数达到 SM 数就采用寄存器直接归约。`N=1024, M=64` 时有 128 个分块，可覆盖 RTX 4080 的 76 个 SM。分块数不足且有效频点数大于 256 时仍使用 Split-K。

M-step 对带 CTF、无颗粒权重、无平移、使用完整半径的线性反投影按下表选择 V1 scatter。表中默认值依据历史基准制定，**新版调度在各设备上的实测均为待验证**。

| 设备 | 颗粒数 | 默认使用 V1 scatter 的盒边长 |
| --- | ---: | --- |
| RTX 4060 Ti | 1,024 | 64、128、192、256 |
| RTX 4060 Ti | 512 | 192 |
| RTX 4080 | 1,024 | 64、128、192、256、320 |
| RTX 4090 | 1,024 | 64 |
| RTX 5090 | 1,024 | 64、128 |
| Tesla T4 | 1,024 | 64、128 |

其余设备、形状和输入选项默认走 V2，包括 HIP 设备。调用者仍可显式选择 V1 或 V2。在 4060 Ti 上计算 D=320 时，若优先节省工作显存，可显式使用 V1。

从源码目录运行 `python benchmarks/benchmark_dispatch.py --box 192`，可用同一组输入比较 E-step 和 M-step 各路径。对于 RTX 5090、1,024 个颗粒，D=192、256、320 三档可分别加 `--calibrate-mstep` 做本机校准。基准在数值误差通过检查后，保存预热后耗时中位数较低的实现，并分别输出本次测量时的默认路径和新保存的选择。缓存位于 `$XDG_CACHE_HOME/triton-cryoem`（默认为 `~/.cache/triton-cryoem`），按设备、操作系统版本、PyTorch/CUDA 构建、Triton 版本和输入形状匹配。重新校准后，重启已有工作进程以加载新选择。更新显卡驱动后应重新校准。

仓库内置了**零污染、免配置的朋友一键测速分发包** [`friend_benchmark_kit/TritonCryoEM_Friend_Bench_v0.1.1.zip`](friend_benchmark_kit/TritonCryoEM_Friend_Bench_v0.1.1.zip)（源码目录 [`friend_benchmark_kit/`](friend_benchmark_kit/)）：
* **Windows 朋友**：解压后直接双击 **`一键测试显卡性能_Windows.bat`**（`v0.1.1` 已改用磁盘 `.py` 自检脚本 `_triton_selfcheck.py` 完美适配 Triton `inspect.getsourcelines` 机制，且自动按盒尺寸隔离独立子进程，彻底避免 Windows 页面文件在 $D=320$ 提交耗尽；若无现成环境则自动在文件夹内建立 `.bench_venv`，绝不污染原有环境，无需安装 Visual Studio 或 CUDA Toolkit！）。
* **Linux / WSL2 / 云主机朋友**：解压后执行 `bash run_friend_benchmark.sh`。
* **自动回传与开源社区共建**：约 3–5 分钟跑完五档（$D=64\dots 320$）后，自动弹出 `results_out/` 文件夹，内含一份直观的**中文对比战报 `性能测试报告_<显卡名>.md`** 以及一个仅约 40 KB 的 **`回传结果包_<显卡名>_<时间>.zip`**。
  * **朋友私发**：直接把该 `.zip` 微信/QQ 发回，放入 [`benchmarks/friend_returns/`](benchmarks/friend_returns/) 执行 `python benchmarks/summarize_4gpu_matrix.py` 即可自动合入多卡总表；
  * **GitHub 社区提交**：任何感兴趣的开发者均可直接通过仓库内置的 [**提交显卡跑分结果 Issue 表单**](../../issues/new?template=gpu_benchmark_submission.yml) 拖入该 ~40 KB `.zip` 参与多卡缓存相变天梯共建！
