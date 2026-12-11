# TritonCryoEM (`v0.1.2`) —— 中文说明文档

**[English README](README.md) | 中文文档 | [中文实验总报告](BENCHMARK_REPORT_ZH.md) | [🚀 `v0.2.0` 提速与高分辨数理路线图 (ROADMAP.md)](ROADMAP.md)**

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
5. **物理伴随恒等式形式验证与全集 9.37 万颗粒 `3.35 Å` 原子级 80S 核糖体闭环**：
   在 SHA-256 锁定的独立物理裁判（[`cryo_bench_harness.py`](cryo_bench_harness.py)）下，跨平台 GPU FP32 实内积伴随误差均小于 $10^{-7}$（`gfx906` `3.88e-8`、`gfx1201` `9.25e-8`、`sm_75` `9.15e-8`）；在 **EMPIAR-10028** 全部 **93,650 张原生 $360 \times 360$（`1.34 Å/px`）真实核糖体颗粒**上，单张 `$599` RX 9070 XT 仅需 **`21.62 s` 纯 GPU 算子耗时**（E-step `0.85 s` + M-step `20.77 s`）即重构出经 Chen et al. (2013) 高频相位随机化去伪相关的 **`FSC_true = 3.35 Å`** 密度图（对齐官方 RELION **EMD-2660** 外部 `FSC_0.143 = 3.17 Å` / `FSC_0.5 = 3.62 Å`）。
6. **核心新发现 —— 用省下的 98% 显存与算力换取更高物理分辨率（$D = 360 \to 1024^3$ 超大框防离域 + 频域超采样）**：
   彻底消灭四维中间切片张量释放了 **数十至数百 GiB 的显存空间**（$D=360$ 省下 `31.8 GiB`，$D=1024$ 省下 `256.5 GiB`），使单张 **16 GiB 消费级显卡**零代码修改即可直跑 **$D = 1024^3$ 超大防 CTF 离域框**（E/M 峰值仅 `5.31 / 7.54 GiB`）以及 **$1.5{\times}/2.0{\times}$ 频域超采样网格**（$540^3 / 720^3$）。

![算法流程直观对比 — 传统未融合 4D 显存爆炸 vs. TritonCryoEM 零落盘流式融合 + 无锁 CSR 砖块搜集](figures/fig_workflow_comparison.png)

---

## 跨阵营八卡（九套系统，2018–2026）× 六代微架构缓存天梯一览（$N = 1,024$ 颗粒，$M = 64$ 候选姿态）

**零行算子源码修改**，在同一把 SHA-256 锁定物理裁判下横跨 **8 款代表性 GPU（9 套独立软硬件系统，跨越 2018–2026 八年硬件跨度）**、**六代微架构**（`Vega 20 GCN 5.1 Wave64`、`RDNA 3`、`RDNA 4`、`Turing`、`Ada`、`Blackwell`）与**七级缓存/显存阶梯**（`轻薄本核显` $\to$ `4 MiB` $\to$ `32 MiB` $\to$ `64 MiB` $\to$ `72 MiB` $\to$ `96 MiB` + `HBM2`）：

| 盒尺寸 $D$（3D 半体） | Radeon 780M (`gfx1103` 核显) `V2` | Instinct MI50 (`gfx906` Wave64) `V2` | Tesla T4 (`4MB` L2) C++ \| `V2` | RTX 4060 Ti (`32MB` L2) `V2` | RTX 4080 (`64MB` L2) `V2` [`V1`] | RX 9070 XT (`64MB` IC) `V2` | RTX 4090 (`72MB` L2) `V2` | RTX 5090 (`96MB` L2) `cu128` \| `cu132` `V2` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **64** (`1.03 MiB`) | `1.69 / 14.82` | `0.67 / 4.47` | `34.13/4.16` \| `0.89/8.01` | `0.44 / 3.98` | `0.56 / 8.58` [`1.42`] | **`0.38 / 1.48`** | `0.59 / 1.78` | **`0.23/2.01`** \| `0.46/1.50` |
| **128** (`8.12 MiB`) | `6.30 / 46.92` | `1.94 / 10.27` | `122.8/24.8` \| `3.06/22.1` | `1.62 / 13.21` | `1.73 / 21.40` [`4.55`] | **`1.21 / 4.36`** | `1.19 / 2.68` | **`0.66/3.28`** \| `1.10/2.45` |
| **192** (`27.28 MiB`) | `14.87 / 105.97` | `4.28 / 21.92` | `292.2/89.5` \| `8.00/36.8` | `3.69 / 30.56` | `4.31 / 21.79` [`10.07`] | **`2.27 / 9.89`** | **`3.05 / 5.09`** | **`1.46/5.36`** \| **`1.68/3.99`** |
| **256** (`64.50 MiB`) | `33.24 / 179.47` | `7.45 / 38.49` | `576.2/154.7` \| `15.4/63.1` | `6.28 / 47.61` | `7.48 / 30.81` [`19.93`] | **`4.10 / 16.22`** | **`5.04 / 8.32`** | **`2.58/9.76`** \| **`3.61/6.13`** |
| **320** (`125.78 MiB`) | `42.30 / 295.05` | `11.84 / 57.27` | `897.5/327.8` \| `25.8/99.5` | `9.87 / 69.91` | `11.55 / 39.19` [`40.01`] | **`6.78 / 28.41`** | **`7.50 / 12.90`** | **`4.08/14.20`** \| **`5.60/9.57`** |

*(注：表中为 `E-step / M-step` 耗时 [ms]。核心亮点：**[1]** 在电镜实验室主力卡 **RTX 4090** 与 **RTX 5090 (`CUDA 13.2`)** 上，`Triton V2` 无锁 CSR 砖块 Gather 在所有生产级尺寸 $D \ge 192$ 上**全面击败 `V1` 原子写 Scatter**（$D=320$ M-step 快 **1.58×–1.71×**，RTX 5090 `cu132` 开启 CUDA Graph 后完整 $320^3$ E+M 仅需 **`13.01 ms` [`76.9 iter/s`]**！），且 `v0.1.2` 已合入 **PR #1** 的 Ada 单波不切分 E-step 阈值与设备级 M-step 自动分发器；**[2]** `$599` 的 **RX 9070 XT** 在 $D=192$ 下每 `$1,000` 硬件预算总吞吐达 RTX 4090 的 **1.79×**；**[3]** 向下无缝兼容 **2018 年远古计算卡 AMD Instinct MI50 (`gfx906`, Wave64 HBM2)**（伴随误差 `3.88e-8`，$D=320$ `11.84 / 57.27 ms`）以及 **Radeon 780M 轻薄本核显**（仅占 `<2.0 GiB` 共享内存，端到端反超 Tesla T4 CUDA C++ 达 **3.16×–3.63×**）！全部原始记录均归档于 [`benchmarks/results/`](benchmarks/results/)。)*

---

## 全集 93,650 颗粒 `3.35 Å` 原子级核糖体重建 & 核心新发现：用省下的显存/时间换取更高物理分辨率

![全集 93,650 颗粒 EMPIAR-10028 80S 核糖体 3.35 Å 原子模型嵌合与 Guinier 自动锐化](figures/fig4_full94k_80S_atomic_fit_and_guinier.png)

### 1. `EMPIAR-10028` 全集 93,650 张颗粒原生 $360 \times 360$ 重建达 `3.35 Å`（E+M 纯算子合计仅 `21.62 s`）
在 16 GiB **RX 9070 XT** 上流式处理 **EMPIAR-10028** 全部 1,079 个颗粒栈共 **93,650 张原生 $360 \times 360$（`1.34 Å/px`）颗粒**（`M=64, HAS_SHIFTS=True`）：
* **纯 GPU 算子耗时**：融合 E-Step **`0.85 s`** + 无锁 CSR Gather M-Step **`20.77 s`** = **E+M 合计 `21.62 s`**（含二维 `rfft2` 在内的总 GPU 计算时间仅 **`26.45 s`**）。
* **金标准分辨率与原子细节验证**：按 Chen et al. (2013) 标准对 `< 7.0 Å` 高频做相位随机化扣除紧致掩膜伪相关后达 **`FSC_true = 3.35 Å`**；自动 Rosenthal–Henderson $C_{\text{ref}}$ 加权 Guinier 高频锐化提取 **`B_auto = -139.7 Å²`**（$R^2 = 0.975$）；与官方 RELION 金标准 **EMD-2660** 的外部相关性达 **`FSC_0.143 = 3.17 Å`**（`FSC_0.5 = 3.62 Å`）；**PDB 3J79** rRNA 双螺旋 Watson–Crick 碱基对氢键阶梯以及经 **Coot 1.3.3** 局部实空间精修（RMS 位移 `0.526 Å`，平均密度提升 `+2.62%`）的 `Phe50`/`Trp51` 芳香环严丝合缝嵌入电子密度网格。

### 2. 新亮点：用省下的 98% 显存与算力解锁 $D \to 1024^3$ 超大防离域框与频域超采样
在真实高分辨电镜中，高散焦下的 **CTF 信号离域（Delocalization）** 会把 2–3 Å 的高频干涉条纹向外推移 $\delta(f) \approx |\lambda \Delta f\, f - C_s \lambda^3 f^3|$（单侧超 `120–240 Å`），同时三维频域插值可通过 $1.5{\times}\text{–}2.0{\times}$ 零填充超采样抑制外圈格点混叠。传统未融合管线在 $D=540\dots 1024$ 下需要 `71.5–256.5 GiB` 四维切片显存，直接封死了中小实验室框大图的可能性。

得益于零中间落盘架构，**单张 16 GiB 消费级 RX 9070 XT 零代码修改即可直跑 $D = 1024^3$**（详见 [`benchmarks/results/largebox_and_oversampling_gfx1201.json`](benchmarks/results/largebox_and_oversampling_gfx1201.json)）：

| Box 尺寸 $D$ | 电镜物理场景（`M=64, HAS_SHIFTS=True`） | 三维复数半体体积 | 传统未融合 4D 切片张量 ($N=1024$) | Triton V2 E-Step 峰值显存 / 吞吐 | Triton V2 M-Step 峰值显存 / 吞吐 | 折算 9.37 万颗粒单趟 E+M |
|---:|---|---:|---:|---:|---:|---:|
| **`360³`** | 80S 核糖体 $1.0\times$ 原盒（`1.34 Å/px`） | `179.0 MiB` | `31.8 GiB` *(爆 16G)* | **`0.48 GiB`** / `5.94 MPose-P/s` | **`0.63 GiB`** / `23.97 kSlices/s` | `~4.9 s` |
| **`512³`** | 常规高散焦防 CTF 离域大框 | `514.0 MiB` | `64.2 GiB` *(爆 48G)* | **`1.11 GiB`** / `2.64 MPose-P/s` | **`1.49 GiB`** / `13.15 kSlices/s` | `~9.4 s` |
| **`540³`** | **$1.5\times$ 频域超采样**（$\varepsilon_{\text{pair}} = 5.77\times 10^{-7}$） | `602.9 MiB` | `71.5 GiB` *(爆 64G)* | **`1.26 GiB`** / `2.48 MPose-P/s` | **`1.71 GiB`** / `12.80 kSlices/s` | `~9.7 s` |
| **`720³`** | **$2.0\times$ 超采样**（RELION `pad=2`，$\varepsilon_{\text{pair}} = 3.61\times 10^{-8}$） | `1.39 GiB` | `126.9 GiB` *(爆 80G)* | **`2.58 GiB`** / `1.40 MPose-P/s` | **`3.55 GiB`** / `7.15 kSlices/s` | `~17.4 s` |
| **`1024³`** | **超大病毒衣壳 / 极高散焦全捕获框**（$N=128$） | **`4.01 GiB`** | **`256.5 GiB`** *(>3× H100)* | **`5.31 GiB`** / `0.42 MPose-P/s` | **`7.54 GiB`** / `2.85 kSlices/s` | `~47.1 s` |

在 **2,947 张原生 $360 \times 360$ `EMPIAR-10028` 颗粒子集**上的固定姿态消融实验进一步证实：把省下的一小部分显存/时间拿来做高阶插值或频域超采样 + $\operatorname{sinc}^2$ 解析窗补偿，可直接将对齐官方 RELION **EMD-2660** 的外部 $\text{FSC}_{0.143}$ 推进 **`+0.12 Å`**（`4.60 Å → 4.48 Å`），且 **$1.5\times$（$540^3$）以比 $2.0\times$（$720^3$）省 $2.37\times$ 三维体积的代价，100% 吃满了外圈抗混叠相关性收益**（外圈实空间 CC 均从 `0.4105` 升至 **`0.4131`**）：

| 重建模式（`2,947` 张原生 `360×360` 颗粒） | 频域网格 | M-Step 纯 GPU 耗时 | 无掩膜半图 $\text{FSC}_{0.143}$ | 对齐官方 `EMD-2660` $\text{FSC}_{0.143}$ | 高频平均 $\overline{\text{FSC}}_{8\to 3.6\text{ Å}}$ | 外层球壳 ($95\text{–}145\text{ Å}$) 实空间 CC |
|---|---:|---:|---:|---:|---:|---:|
| **`1.0×` Trilinear** | $360^3$ | **`0.60 s`** | `21.28 Å` | `4.596 Å` | `0.1829` | `0.4105` |
| **`1.0×` Catmull–Rom Tricubic** | $360^3$ | `8.49 s` | **`14.81 Å`** | **`4.479 Å` (`+0.12 Å`)** | **`0.1876`** | `0.4102` |
| **`1.5×` Oversampled + $\operatorname{sinc}^2$** | $540^3$ | **`3.57 s`** | `20.33 Å` | **`4.481 Å` (`+0.12 Å`)** | `0.1839` | **`0.4131`** |
| **`2.0×` Oversampled + $\operatorname{sinc}^2$** (`pad=2`) | $720^3$ | **`2.71 s`** | `20.34 Å` | **`4.482 Å` (`+0.12 Å`)** | `0.1832` | **`0.4131`** |

> **🚀 定量测算与去伪存真后的 `v0.2.0` 高分辨路线图（[`ROADMAP.md`](ROADMAP.md)）**：我们与 Astra 对所有候选数学路径完成了第一性原理理论上限测算，主动砍掉了理论剩余空间微弱的分支（如 $1.5\times$ 填充之上继续换重型 Kaiser–Bessel 核仅剩 `~1–2×10⁻⁴ Å`、无实空间掩膜先验的纯频域 PCG 理想增益为 `0`、以及 $0.35^\circ$ 以下继续做连续 Gauss–Newton 仅剩 `0.018–0.024 Å`），聚焦四项高收益演进：**(1)** 重框防离域二维大窗口 $L_p$ 与紧凑三维体 $L_v$ 尺度解耦（$\mathbf{q} = (L_v/L_p)R\mathbf{k}$，**省下 `6.58×–18.90×` 三维半体显存**的同时挽回高散焦 / $<2\text{ Å}$ 下 `15%–84%` 被裁切条纹）；**(2)** 单颗粒局部 $SO(3)$ 粗到细搜索至 $0.35^\circ$（较 $0.9^\circ$ 具 **`~0.10–0.14 Å`** 条件增益）+ $2D^2\sigma_{\text{pix}}^2$ 校准后验积分（保留 `99.9%` 概率质量，CSR 二维频谱零复制）；**(3)** 单复数半体无锁 CSR **埃瓦尔德球曲率校正**（$X_s(-\mathbf{k}) = \overline{X_{-s}(\mathbf{k})}$，直击 200 kV `2.5 Å` 下 `51%–72%` 损失及 `800 Å` 病毒衣壳 `3.5–3.0 Å` 下 `80%–98%` 相干损失）；**(4)** Blackwell `sm_120`（170 SM）消除 `Split-K` 操作数膨胀与 4 次 CSR 前置启动融合（启动开销上限 `≤ 1.44×`）。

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

仓库内置了**零污染、免配置的朋友一键测速分发包** [`friend_benchmark_kit/TritonCryoEM_Friend_Bench_v0.1.2.zip`](friend_benchmark_kit/TritonCryoEM_Friend_Bench_v0.1.2.zip)（源码目录 [`friend_benchmark_kit/`](friend_benchmark_kit/)）：
* **Windows 朋友**：解压后直接双击 **`一键测试显卡性能_Windows.bat`**（`v0.1.1` 已改用磁盘 `.py` 自检脚本 `_triton_selfcheck.py` 完美适配 Triton `inspect.getsourcelines` 机制，且自动按盒尺寸隔离独立子进程，彻底避免 Windows 页面文件在 $D=320$ 提交耗尽；若无现成环境则自动在文件夹内建立 `.bench_venv`，绝不污染原有环境，无需安装 Visual Studio 或 CUDA Toolkit！）。
* **Linux / WSL2 / 云主机朋友**：解压后执行 `bash run_friend_benchmark.sh`。
* **自动回传与开源社区共建**：约 3–5 分钟跑完五档（$D=64\dots 320$）后，自动弹出 `results_out/` 文件夹，内含一份直观的**中文对比战报 `性能测试报告_<显卡名>.md`** 以及一个仅约 40 KB 的 **`回传结果包_<显卡名>_<时间>.zip`**。
  * **朋友私发**：直接把该 `.zip` 微信/QQ 发回，放入 [`benchmarks/friend_returns/`](benchmarks/friend_returns/) 执行 `python benchmarks/summarize_4gpu_matrix.py` 即可自动合入多卡总表；
  * **GitHub 社区提交**：任何感兴趣的开发者均可直接通过仓库内置的 [**提交显卡跑分结果 Issue 表单**](../../issues/new?template=gpu_benchmark_submission.yml) 拖入该 ~40 KB `.zip` 参与多卡缓存相变天梯共建！
