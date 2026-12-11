# TritonCryoEM `v0.2.0` Speedup & High-Resolution Mathematical Roadmap

*(English & 中文双语技术演进路线图 — Quantified from 9-system bare-metal telemetry across Vega 20, RDNA 3, RDNA 4, Turing, Ada, and Blackwell GPUs plus first-principles theoretical headroom derivations)*

---

## 1. Master Quantitative Headroom & Triage Matrix (`v0.1.2` Landed vs. `v0.2.0` High-Leverage Extensions)

Every candidate algorithmic and microarchitectural optimization was subjected to first-principles analytical headroom modeling (`Carbon × Astra`) so low-yield paths are explicitly pruned while high-leverage extensions carry transparent quantitative bounds:

| Extension / Optimization | Analytical Scaling Law | Headroom on 300 kV 80S Ribosome (`D=360, 3.35 Å`) | High-Impact Target Regime | Status / Triage |
|---|---|---|---|---|
| **Ada (`sm_89`) Non-Atomic E-Step + Device-Scoped M-Step Auto-Dispatch** | Unsplit `[16×32]` when $T \ge \text{SM}$; device-scoped V1/V2 M-step | — | **RTX 4060 Ti / 4080 / 4090**: eliminates multi-block `Split-K` score atomics at $N=1024, M=64$ | **✅ Landed in `v0.1.2` (PR #1)** |
| **Blackwell (`sm_120`) Unsplit E-Step + 4-Launch CSR Setup Fusion** | Score tile traffic $4(3/B_M + 2/B_N)$ B/res; CSR launch ceiling $\le 13/9$ | Zero intrinsic resolution change | **RTX 5090 (`170 SMs`)**: **`2.86×–4.00×`** lower score-tile operand requests + removes `20.38M` atomics at $D=320$; small-$D$ CSR launch ceiling **`≤ 1.44×`** | **🚀 `v0.2.0` Core GPU** |
| **1. Re-Extracted Anti-Delocalization Window Decoupling ($L_p > L_v$)** | $\delta(f) = \lvert\lambda\Delta f\,f - C_s\lambda^3 f^3\rvert$; $\mathbf{q} = (L_v/L_p)R\mathbf{k}$; 3D storage $\propto D_v^3$ | `0.11%–0.53%` packet clipping at `1.8 µm` median defocus, **`15.3%–21.4%` at `3.0 µm`** (`30.9%–36.5%` at `2.68 Å` Nyquist) | **`67%–84%` packet clipping** for `360 Å`-boxed `2.0 Å` targets (`300/200 kV`); **`6.58×` (`720→384`) to `18.90×` (`1024→384`)** 3D half-volume VRAM reduction (+ `int64` addressing for $D > 1288$) | **🚀 `v0.2.0` Core Bio** |
| **2. Coarse-to-Fine Local $SO(3)$ Cone Search ($\to 0.35^\circ$) + Parseval-Calibrated Posterior Integration** | $B_{\theta,2} = \frac{4\pi^2}{9} r_{\text{rms}}^2 \Delta\theta^2$; $\ell = -\text{score}/(2 D^2\sigma_{\text{pix}}^2)$; quad error $\le 2\epsilon$ | Refining imposed $1.8^\circ \to 0.9^\circ \to 0.35^\circ$ removes `29–39` & `8.3–11.1 Å²` (**`~0.10–0.14 Å`** sensitivity for $0.9^\circ \to 0.35^\circ$; outer-shell loss `40.4% → 7.4%`) | Iterative E-M refinement from coarse poses; retaining $1-\epsilon = 99.9\%$ posterior mass bounds phasor error to `≤ 0.002` with **0×** 2D spectrum duplication in CSR gather | **🚀 `v0.2.0` Core Bio** |
| **3. Single-Volume CSR Ewald Sphere Curvature Correction** | $x = \pi\lambda R / d^2$; $E_{\text{sh}} = \frac{\sin x}{x}$; $s(\rho) = \frac{\rho^2}{\kappa + \sqrt{\kappa^2-\rho^2}}$ | Modest `12.1%–19.6%` coherent-SNR loss (`~0.04–0.06 Å` sensitivity) | **200 kV ribosome at `2.5 Å` (`50.5%–72.0%` loss)** and **`500–800 Å` viral capsids (`80.1%–98.1%` loss at `3.5–3.0 Å`**, first coherence zero $d_{\text{zero}} = \sqrt{\lambda R} = 2.81\text{ Å}$); **`1×` 3D volume memory** via $X_s(-\mathbf{k}) = \overline{X_{-s}(\mathbf{k})}$ | **🚀 `v0.2.0` Regime-Specific** |
| *Heavy Kaiser–Bessel NUFFT beyond $1.5\times$ Padding* | $S_{\text{lin}}(u) \simeq \frac{\pi^4}{45}(x/L_{\text{pad}})^4$ | **`~1.0–2.4 × 10⁻⁴ Å`** independent alias-noise sensitivity ($1.5\times$ already cuts ball alias power to $1.1\times 10^{-3}$ & saturates external FSC at `4.48 Å`) | Only relevant for ultra-tight $1.1\times\text{–}1.25\times$ support under extreme VRAM pressure | **✂️ Deprioritized / Pruned** |
| *Unmasked Continuum Fourier PCG & $<0.35^\circ$ Continuous Gauss–Newton* | Continuum $A^*\Sigma^{-1}A$ is diagonal; $0.35^\circ \to 0^\circ$ leaves $B_{\theta,2} \approx 1.5\text{–}2.0\text{ Å}^2$ | **`0` continuum isotropic/missing-cone gain** (without real-space mask prior); **`0.018–0.024 Å`** below $0.35^\circ$ | Only coupled with explicit spatial-support / learned priors | **✂️ Deprioritized / Pruned** |

---

## 2. 中文版 `v0.2.0` 显卡提速与高分辨数理演进路线图（含定量理论上限与低收益裁剪说明）

基于目前横跨 **2018–2026 八款 GPU（九套系统）** 的实测数据，以及 **Carbon × Astra (`ultra`)** 完成的第一性原理理论空间测算，我们将优化路线严格划分为 **“已落地（`v0.1.2`）”、“高理论收益核心演进（`v0.2.0`）”** 与 **“理论剩余空间微弱、主动裁剪项”**：

1. **已在 `v0.1.2` 落地的 N 卡调度优化（PR #1）与待解锁的 Blackwell `sm_120` 空间**：
   * `v0.1.2` 已针对 NVIDIA Ada（`sm_89`，RTX 4060 Ti / 4080 / 4090）启用单波无原子写阈值（$T \ge \text{SM}$ 时直走 `[16×32]` 寄存器归约）及设备级 M-step 自动分发器（`algorithm="auto"`）。
   * `v0.2.0` 将进一步消除 **170 SM 的 RTX 5090 (`sm_120`)** 在 $N=1024, M=64$（$T=128 < 2\times 170$）下回退窄分块 `(4×8)` / `(8×8)` Split-K 带来的 **`2.86×–4.00×` 打分核操作数请求膨胀**与 **2,038 万次 `atomic_add`**，并通过倒计时游标融合 4 次 CSR 前置启动（小盒启动开销理论加速上限 $13/9 = 1.44\times$）。
2. **三项高理论收益结构生物学扩展（`v0.2.0` 核心）**：
   * **重框防离域二维大窗口与紧凑三维体尺度解耦（$\mathbf{q} = (L_v/L_p)R\mathbf{k}$）**：在 $3.35\text{ Å}$ 下，原盒 $482.4\text{ Å}$ 对中位散焦 $1.8\ \mu\text{m}$ 颗粒仅裁切 `0.11%–0.53%` 离域波包，但对 **$3.0\ \mu\text{m}$ 高散焦颗粒裁切达 `15.3%–21.4%`（Nyquist `2.68 Å` 处达 `30.9%–36.5%`）**，对 `360 Å` 紧框冲击 `2.0 Å` 的数据更是损失 **`67%–84%`**（对已裁切颗粒栈做零填充无法找回已丢失条纹）。将重框的 $D_p \in \{720, 1024\}$ 大颗粒映射到 $D_v = 384$ 三维体，可直接缩减 **`6.58×–18.90×` 三维半体存储**（配合 $D > 1288$ 的 64 位寻址）。
   * **单颗粒局部 $SO(3)$ 粗到细搜索（终止于 $\Delta\theta \approx 0.35^\circ$）+ $2D^2\sigma_{\text{pix}}^2$ 校准后验积分**：角度网格量化等效模糊因子为 $B_{\theta,2} = \frac{4\pi^2}{9} r_{\text{rms}}^2 \Delta\theta^2$；把局部搜索网格从 $1.8^\circ \to 0.9^\circ \to 0.35^\circ$ 加密，可消除 `29–39 Å²` 与 `8.3–11.1 Å²` 角度模糊（$0.9^\circ \to 0.35^\circ$ 对应 **`~0.10–0.14 Å`** 条件分辨率增益，外缘振幅损失从 `40.4%` 压至 `7.4%`）；配合保留 $1-\epsilon = 99.9\%$ 后验概率质量的软边缘化（CSR Gather 内共享单份二维频谱，零显存复制，单位相子积分误差 $\le 2\epsilon = 0.002$）。
   * **面向 200 kV 电镜与大型病毒衣壳的单体无锁 CSR 埃瓦尔德球曲率校正**：在球壳/实球相干模型（$E_{\text{sh}} = \frac{\sin x}{x}, x = \pi\lambda R / d^2$）下，300 kV 核糖体在 $3.35\text{ Å}$ 处忽略曲率仅损失 `12.1%–19.6%` 相干信噪比（`~0.04–0.06 Å`），但在 **200 kV 电镜 `2.5 Å` 处损失高达 `50.5%–72.0%`**，在 **`800 Å` 大型病毒衣壳 `3.5–3.0 Å` 处损失达 `80.1%–98.1%`**（`2.81 Å` 处即跨过首个相干零点发生相位反转）！利用有理化矢高 $s(\rho) = \rho^2/(\kappa+\sqrt{\kappa^2-\rho^2})$ 与跨边带负频共轭折叠 $X_s(-\mathbf{k}) = \overline{X_{-s}(\mathbf{k})}$，仅需 **$1\times$ 单复数半体显存**即可无锁修正。
3. **经理论测算主动裁剪的低收益分支**：
   * **$1.5\times$ 零填充之上的重型 Kaiser–Bessel NUFFT 核**：三线性插值经 $\mathrm{sinc}^2$ 除窗后的残余混叠功率按 $\frac{\pi^4}{45}(x/L_{\text{pad}})^4$ 四次方衰减，$1.5\times$（$540^3$）已将球平均相对混叠功率压至 $1.10\times 10^{-3}$（独立混叠噪声模型下继续换重型 KB 核的理论分辨率增量仅 **`~1–2 × 10⁻⁴ Å`**，与实测 `4.48 Å` 饱和完全吻合）。
   * **无实空间支撑先验的纯频域 PCG 与 $<0.35^\circ$ 连续 Gauss–Newton**：连续频域正规算子即便在优势取向下依然对角（缺失取向锥 Fisher 信息为零，纯频域 PCG 无法无中生有）；而网格细化至 $0.35^\circ$ 后残余量化模糊仅剩 `1.5–2.0 Å²`（对应 **`0.018–0.024 Å`**），继续做连续 5 参数 Gauss–Newton 性价比极低，故一并精简。
