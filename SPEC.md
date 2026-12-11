# SPEC.md — Cryo-EM 半频投影、严格实伴随与 Triton 接口规约

版本：Step 2.1 / 2026-12-11。本文是后续独立 PyTorch 裁判与 Triton 实现共同遵循的数学契约。本阶段仅交付本文；不存在已实现或已验证的 Triton Cryo-EM 内核。

## 0. 决策摘要与适用范围

1. 张量按 \((z,y,x)\) / \((y,x)\) 存储，矩阵按 \((x,y,z)\) 列向量作用；所有坐标使用右手系。
2. 偶数 \(D\ge4\)，\(h=D/2,\ H=h+1\)。不做频域 shift。默认截断半径 \(r=h-1\)，包含圆边界。本版只接受整数值半径 \(r\in\{0,\ldots,h-1\}\)（允许用 Python float 表示整数）。
3. 正向是厄米半体的连续三线性中心切片；它是**实线性**算子。反投影是本文加权实内积下的严格伴随，包含源频率去冗余、目标共轭双写及自共轭点重数修正。
4. E-step 返回**完整非负距离平方**，最优姿态取 argmin。M-step 返回分子与覆盖权重，不在 GPU 接口中做除法。
5. \(G_{\rm num}/(G_{\rm den}+\tau)\) 是规定的近似维纳／覆盖归一化重构，不是三线性中心切片的精确逆。
6. 与 torch_projectors 比较必须固定相同半径、输入、旋转、线性插值和缩放；其 v0.13.1 重构反投影还需第 10 节的自共轭点适配，不能直接充当本文伴随真值。

本版不包含平移、不同投影/体盒尺寸、过采样、三次插值、噪声谱白化、复 CTF、自动微分或可学习旋转。相应行为没有隐含默认值。

## 1. 硬件事实与性能边界

已读取同目录 HARDWARE_FACTS.md 与 hardware_probe.json：

| 项目 | 本机实测/报告值 |
|---|---|
| GPU / ISA | AMD Radeon RX 9070 XT / gfx1201 |
| 执行组织 | 64 CUs / 32 WGPs；接口报告 multi_processor_count=32；原生 Wave32 |
| 后端 | ROCm/HIP 7.13.61040，PyTorch 2.13.0a0+rocm7.13.0a20260416，Triton 3.7.0 |
| 当前进程可见显存 | 8,321,421,312 bytes，约 7.75 GiB |
| 8 MiB 张量 copy 峰值 | 1144.29 GB/s，按读取+写入字节计，单次总流量 16 MiB |
| 512 MiB 张量 copy 峰值 | 546.35 GB/s，按读取+写入字节计 |
| GEMM 实测 | FP32 14.27 TFLOPS；FP16 116.21 TFLOPS；BF16 118.73 TFLOPS |

“8 MiB”是该带宽试验的张量大小，不是 Infinity Cache 容量测量。原文件中的 64 MiB 缓存容量说明与“体完全驻留”推断不是该 copy 试验直接证实的事实。体、切片、输出和并发访问共同决定缓存命中，不能承诺 100% 驻留。complex64 半体占 \(8D^2H\) bytes，D=128/192 时约 8.13/27.28 MiB。分子、分母还需 \(12D^2H\) bytes。

FP16 GEMM 吞吐不能作为本任务 FP32 插值、三角函数或原子散射的计算上限；不得为追逐该峰值降低数学精度。ROCm 与后续 CUDA/T4 使用同一数学定义，各自调优。

## 2. 网格、FFT 与旋转

### 2.1 存储索引和频率

定义完整轴的带符号频率映射：

\[
s(i)=\begin{cases}i,&0\le i<h,\\i-D,&h\le i<D.\end{cases}
\]

因此完整轴 Nyquist 索引 \(i=h\) 定义为 \(-h\)，它与 \(+h\) 是同一个周期格点。最后一维 RFFT 存储 \(k_x=i_x\in[0,h]\)，其 Nyquist 定义为 \(+h\)。

- 3D：\(V[i_z,i_y,i_x]\)，形状 \([D,D,H]\)，频率向量 \((k_x,k_y,k_z)=(i_x,s(i_y),s(i_z))\)。
- 2D：\(P[i_y,i_x]\)，形状 \([D,H]\)，频率向量 \((k_x,k_y)=(i_x,s(i_y))\)。
- 有符号整数到完整轴地址统一用 \(\operatorname{wrap}(a)=a\bmod D\in[0,D-1]\)，不是编程语言可能为负的余数。
- 复数内存地址：3D 复元素偏移 \(((i_zD+i_y)H+i_x)\)；2D 偏移 \(i_yH+i_x\)。

定义 \(\Omega=\Omega_{2D}(D,r)\)：

\[
\Omega=\{(i_y,i_x):i_x^2+s(i_y)^2\le r^2\},\qquad 0\le r\le h-1.
\]

半径只接受整数值；可将平方及频率平方和按整数比较，消除截断判断舍入歧义。所有圆外输出必须为复零；E-step 完全忽略圆外颗粒数据，M-step 完全忽略圆外源。圆外 lane 不得先执行无掩码的越界读写。

该限制排除 2D 的两个 Nyquist 边界 \(k_x=h\)、\(k_y=-h\)。精确 SO(3) 下，正权重的 3D 插值角点各坐标也不会达到 \(\pm h\)。在精确整数位置出现的 floor+1 角点权重为零，必须忽略其散射；不因该零权重角点而丢弃有效样本。3D 插值角点可以落在半径 r 的球外，**不施加额外目标球形掩码**。

### 2.2 FFT 和内积归一化约定

实数组的中心在索引 \((h,h,h)\) 或 \((h,h)\)。固定：

\[
V=\operatorname{rfftn}(\operatorname{fftshift}(v),\text{norm="backward"}),
\quad
P=\operatorname{rfft2}(\operatorname{fftshift}(p),\text{norm="backward"}).
\]

FFT 的指数为 \(\exp(-2\pi i\,k\cdot x/D)\)。shift 只作用于空间轴，不能移位 batch/pose 轴；频域不再 shift。还原为

\[
v=\operatorname{ifftshift}(\operatorname{irfftn}(V,s=(D,D,D),\text{norm="backward"})),
\]
\[
p=\operatorname{ifftshift}(\operatorname{irfft2}(P,s=(D,D),\text{norm="backward"})).
\]

由于 D 为偶数，空间 fftshift 与 ifftshift 数值相同，但仍按以上语义命名。

第 3 节内积使用**不除以盒大小的完整频域和**。它分别等于 \(D^3\langle v,g\rangle_{\rm spatial}\) 和 \(D^2\langle p,y\rangle_{\rm spatial}\)。也就是说，这是实空间经 FFT 诱导的、各维度分别带该尺度的实 Hilbert 度量。本文的 \(\mathcal P^*\) 对应此频域度量；如果另行把 2D/3D 内积分别除以 \(D^2/D^3\)，伴随就必须改成 \(D\mathcal P^*\)。禁止混用两种归一化。

### 2.3 旋转的物理意义

\[
R^TR=I,\quad\det R=+1,\qquad
q=R(k_x,k_y,0)^T.
\]

逐元素：

\[
q_x=R_{00}k_x+R_{01}k_y,\quad
q_y=R_{10}k_x+R_{11}k_y,\quad
q_z=R_{20}k_x+R_{21}k_y.
\]

R 将相机坐标系中的向量映到固定体坐标系；三列是相机 x、y、视线轴在体坐标系中的方向。这是相机标架的主动旋转／坐标从相机到体的变换。对应连续实空间模型：

\[
p_R(s_x,s_y)=\int v\bigl(R(s_x,s_y,t)^T\bigr)\,dt.
\]

若改用“固定相机，主动旋转物体 Q”的说法，物体为 \(v_Q(s)=v(Q^Ts)\)，则本文 \(R=Q^T\)。输入 R 不再隐式求逆、转置或交换 xyz。矩阵第 3 列虽不参与中心平面采样，仍必须构成 SO(3)。

恒等 R 对应沿 z 求和；在整数格点旋转下，本文 backward FFT 约定不需要额外 D 或 \(\sqrt D\) 因子。例：

\[
R_y(+\pi/2)=
\begin{bmatrix}0&0&1\\0&1&0\\-1&0&0\end{bmatrix}
\Rightarrow q=(0,k_y,-k_x).
\]

实空间点 a 在该投影中的横坐标是 \(-a_z\)。数组行增方向就是本文 +y，没有屏幕显示坐标的隐藏翻转。

生产输入 float32 R 应由 float64 的 SO(3) 矩阵转换；校验容差为
\(\|R^TR-I\|_{\max}\le10^{-5}\)、\(|\det R-1|\le10^{-5}\)。
不会在内核中自动正交化；有限精度执行使用传入矩阵的实际值。参考与内核必须使用同一份 R。微小舍入导致的边界角点按周期地址及第 4 节通用边界规则处理，不采用不对称 clamp/drop。

## 3. 厄米半频空间及实内积

### 3.1 合法空间

\(\mathcal H_3\) 是以下 complex 半体组成的**实向量空间**。内部 \(0<i_x<h\) 任意；边界 \(c\in\{0,h\}\) 满足

\[
V[i_z,i_y,c]=\overline{V[(-i_z)\bmod D,(-i_y)\bmod D,c]}.
\]

\(\mathcal H_2\) 类似：

\[
Y[i_y,c]=\overline{Y[(-i_y)\bmod D,c]},\qquad c\in\{0,h\}.
\]

每个 3D 边界平面各有四个自共轭点：
\((i_z,i_y)\in\{0,h\}^2\)。x=0 平面包括 DC 和三个 Nyquist 角点；x=h 平面还有四个，全半体共八个。这些点只能为实数。2D 自共轭点是 \((i_y,i_x)\in\{0,h\}^2\)。

只要求边界平面有上述对称关系；不能强行让内部同一 x 的 yz 点互为共轭。

### 3.2 重数与内积

在两种维数上均定义

\[
m_d(i_x)=
\begin{cases}
1,&i_x=0\ \text{或}\ h,\\
2,&0<i_x<h.
\end{cases}
\]

Nyquist 列是重数 1，不能笼统把所有 \(k_x>0\) 都乘 2。

\[
\langle A,B\rangle_{\mathbb R,2}
=\sum_{i_y=0}^{D-1}\sum_{i_x=0}^{h}
m_2(i_x)\operatorname{Re}(\overline{A_{i_y,i_x}}B_{i_y,i_x}),
\]
\[
\langle V,G\rangle_{\mathbb R,3}
=\sum_{i_z,i_y=0}^{D-1}\sum_{i_x=0}^{h}
m_3(i_x)\operatorname{Re}(\overline{V_{i_z,i_y,i_x}}G_{i_z,i_y,i_x}).
\]

堆栈内积再对样本/姿态求和。这恰是完整厄米频谱的实部内积：内部重数 2 补上未存储的负 x，两个边界平面的伙伴已在张量内，不能再整体乘 2。记其诱导范数为 \(\|\cdot\|_{\mathbb R,d}\)。

### 3.3 测试输入与正交投影

推荐由独立实高斯数组经第 2.2 节 FFT 生成 V、Y；这是合法随机输入。若从任意复数组 Z 开始，则用 \(\Pi_d\) 投影：

- 内部 \(0<x<h\) 不变。
- 对每个边界点 j 及伙伴 \(\bar j\)，以原始值同时计算
  \((\Pi_dZ)_j=(Z_j+\overline{Z_{\bar j}})/2\)。
- 自共轭点因此取实部。

禁止先更新一个伙伴再用更新后的值计算另一个。生成随机输入时必须包含非零 DC、x=0 非自共轭点和内点，不能只测内部频率。测试 Y 可先投影到 \(\mathcal H_2\)，再乘 \(\Omega\)；圆掩码保持厄米对称。

生产 API 以满足这些约束为前提，不隐式清洗输入。FP32 FFT 的微小对称误差可由裁判在计时外通过 \(\Pi_d\) 消除。对非法复边界输入不承诺本文伴随等式。

## 4. Friedel 延拓、正向与伴随

### 4.1 整数角点的 Friedel 延拓

对三线性邻域整数角点 \(u=(c,r,d)\)，定义全频读取：

\[
E(V)(c,r,d)=
\begin{cases}
V[\operatorname{wrap}(d),\operatorname{wrap}(r),c],&0\le c\le h,\\
\overline{V[\operatorname{wrap}(-d),\operatorname{wrap}(-r),-c]},&-h\le c<0.
\end{cases}
\]

当前采样域不会要求 \(|c|>h\)；完整周期延拓可先对 x 模 D 再选代表。负 x 的反演必须同时翻转 y、z 并共轭。恰为 \(-h\) 时两种 Nyquist 代表经边界厄米约束给出相同值。对合法 V：

\[
E(V)(-u)=\overline{E(V)(u)}.
\]

### 4.2 三线性定义及连续点翻转

对连续坐标 \(q=(q_x,q_y,q_z)\)，令 \(b_j=\lfloor q_j\rfloor\)、\(t_j=q_j-b_j\in[0,1)\)，对 \(e\in\{0,1\}^3\)：

\[
a_e(q)=\prod_{j=x,y,z}\begin{cases}1-t_j,&e_j=0,\\t_j,&e_j=1,\end{cases}
\qquad
T(V,q)=\sum_e a_e(q)E(V)(b+e).
\]

权重非负、和为 1；使用 floor 而非朝零截断。不存在邻域裁剪后重归一化。权重为零的角点可跳过。

等价快速路径：

1. 若 \(q_x<0\)，令 \(\tilde q=-q,\ \sigma=1\)；否则 \(\tilde q=q,\ \sigma=0\)。\(-0.0\) 不视为负数。
2. 在 \(\tilde q_x\ge0\) 的八个角点读半体并插值。
3. \(\sigma=1\) 时对插值结果取共轭。

证明可写成张量积 tent 基函数
\(\varphi(q-u)=\prod_j\max(1-|q_j-u_j|,0)\)。
其反射不变性与 \(E(V)(-u)=\overline{E(V)(u)}\) 给出

\[
T(V,-q)=\overline{T(V,q)}.
\]

非整数维度下角点置换为 \(e\leftrightarrow1-e\)，分数变为 \(t\leftrightarrow1-t\)；整数维度的零权重角点不影响等式。跨越 x=0 时，负侧极限是正侧反演点的共轭，恰由 x=0 平面厄米约束等于正侧极限。

因此插值**数值连续**，但角点地址、固定编号权重及导数不必连续。连续点先翻转与逐角点 Friedel 延拓的等价性依赖：相同线性插值、合法边界厄米值、相同周期地址、相同掩码，以及没有单边 clamp/drop。对于任意未约束复边界数组，两条路径可能不同。

### 4.3 正向算子

\[
(\mathcal P_RV)[i_y,i_x]=
\mathbf1_\Omega(i_y,i_x)\,T(V,R(i_x,s(i_y),0)^T).
\]

姿态堆栈 \(\mathcal P V=(\mathcal P_{R_m}V)_{m=0}^{M-1}\)。它从 \(\mathcal H_3\) 映到 \(\mathcal H_2^M\)。

实现可只计算下面的独立源集合，再补 x=0 负 y 的共轭值：

\[
\mathcal C=\Omega\cap\{k_x>0\ \text{或}\ (k_x=0,k_y\ge0)\}.
\]
\[
\beta(k)=
\begin{cases}1,&k=(0,0),\\2,&k\in\mathcal C\setminus\{(0,0)\}.\end{cases}
\]

由于半径限制，此处没有其它自共轭源。对 x=0、\(k_y<0\)，输出为其正 y 伙伴的共轭；DC 输出强制虚部 0；圆外及 Nyquist 边界为零。这种成对填充可避免 FP32 中独立计算两侧造成的微小不对称。

在数学实数精度下，它与直接计算整个半片完全相同，且

\[
\langle\mathcal P_RV,Y\rangle_{\mathbb R,2}
=\sum_{k\in\mathcal C}\beta(k)\operatorname{Re}
  (\overline{T(V,Rk)}Y_k).
\]

注意：E-step 用整个 \(\Omega\) 加 m，或者用 \(\mathcal C\) 加 beta，二者选其一；不能同时使用 m 和 beta。

### 4.4 严格伴随的可执行散射规则

初始化 \(G=0\)。对每个姿态和每个 \(k\in\mathcal C\)：

1. 取 \(q=R(k_x,k_y,0)^T,\ y=Y_k,\ \beta=\beta(k)\)。
2. 若 \(q_x<0\)：同时令 \(q\leftarrow-q,\ y\leftarrow\overline y\)。
3. 按第 4.2 节求八角点及权重 a。对每个 a>0 的角点，记其半体地址为
   \(j=(\operatorname{wrap}(d),\operatorname{wrap}(r),c)\)。
4. 按下表加到 G。所有加法是累加，不能覆盖先前样本。

| 目标类别 | 累加内容 |
|---|---|
| 内部 \(0<c<h\) | \(G_j\mathrel{+}=(\beta/2)a\,y\) |
| 边界 \(c=0\) 或 h，伙伴 \(\bar j\ne j\) | \(G_j\mathrel{+}=(\beta/2)a\,y\)，且 \(G_{\bar j}\mathrel{+}=(\beta/2)a\,\overline y\) |
| 边界且自共轭 \(\bar j=j\) | **只写一次** \(G_j\mathrel{+}=\beta a\,\operatorname{Re}y\)，不写虚部 |

伙伴为 \(\bar j=((-i_z)\bmod D,(-i_y)\bmod D,c)\)。得到 \(G=\mathcal P^*Y=\sum_m\mathcal P_{R_m}^*Y_m\)。

若实现选择原 q 的逐角点路径，则 c<0 时对该角点翻转 c,r,d 并对 y 共轭，再使用相同表格；不得同时做连续点翻转和第二次无条件共轭。

**源防冗余：**反投影只处理 x=0 的 \(k_y\ge0\) 半轴。负半轴不能再散射；正半轴的 beta=2 已包含它。x>0 的所有有效正/负 y 都处理。

**目标防双计：**非自共轭边界必须双写；自共轭点不能执行两次原子加，也不能简单“跳过第二次、保留第一次”。非 DC 独立源具有 beta=2，自共轭目标应写 \(2a\operatorname{Re}y\) 一次。源 DC 的 beta=1，应写 \(a\operatorname{Re}y\) 一次。不同源或不同角点映到同一地址时，各自贡献仍须保留，不做全局地址去重。

在当前精确几何中，x=0 平面的三个 Nyquist 自共轭点及整个 x=h 平面没有非零贡献；仍定义通用规则，避免未来变更或有限精度触边时出现隐含行为。

### 4.5 逐项伴随证明

先考虑没有连续点翻转的一项
\(\beta a\operatorname{Re}(\overline{V_j}y)\)。

- 内点的目标内积重数为 2，写 \((\beta/2)ay\) 后贡献为所需项。
- 非自共轭边界的两格满足 \(V_{\bar j}=\overline V_j\)，两格 m 都为 1。其总贡献为
  \[
  \frac{\beta a}{2}\operatorname{Re}(\overline V_jy)
  +\frac{\beta a}{2}\operatorname{Re}(V_j\overline y)
  =\beta a\operatorname{Re}(\overline V_jy).
  \]
- 自共轭点 \(V_j\in\mathbb R\)，写 \(\beta a\operatorname{Re}y\) 后贡献为
  \(\beta aV_j\operatorname{Re}y\)，仍等于所需项。

发生 Friedel 共轭时，
\(\operatorname{Re}(\overline{\overline V_j}\,y)
=\operatorname{Re}(\overline V_j\,\overline y)\)，所以对散射值 y 共轭恰是正确的**实**伴随。对所有角点、独立源和姿态求和，严格得到

\[
\boxed{\langle\mathcal PV,Y\rangle_{\mathbb R,2}
=\langle V,\mathcal P^*Y\rangle_{\mathbb R,3}}.
\]

这是精确代数恒等式；浮点差异仅来自 FFT、坐标/权重舍入及累加次序。不能用复内积不取实部、去掉边界投影或假定复线性来替代证明。

### 4.6 另一套独立参考公式

令 T 表示在**整个存储半片**上按逐角点 Friedel 读取的实线性映射，M_d 为重数对角矩阵。先对所有半片源进行普通实欧氏转置散射：非共轭读取的转置写原值，共轭读取的转置写共轭值。再计算

\[
\mathcal P^*=\Pi_3 M_3^{-1}T_{\mathbb R}^{\,T}M_2.
\]

掩码包含于 T。边界投影 Pi3 使用第 3.3 节公式；内部除以 2。该表达不使用源半轴去冗余或显式双写，适合由裁判独立实现并与第 4.4 节交叉核对。这里的转置是将复数展开成实虚两个实变量后的转置。

## 5. 像散 CTF 物理模型

### 5.1 参数列和单位

ctf_params 为 contiguous float32 \([N,9]\)，每行严格为：

| 列 | 名称 | 单位 / 约束 |
|---|---|---|
| 0 | defocus_u | Å，正值代表欠焦；允许有符号离焦 |
| 1 | defocus_v | Å，同上 |
| 2 | astigmatism_angle | rad，从 +x 朝 +y 测量，u 轴方向；模 pi 等价 |
| 3 | wavelength | Å，>0，直接提供电子波长 |
| 4 | spherical_aberration | Å，\(C_s\ge0\) |
| 5 | amplitude_contrast | 无量纲，\(0\le w_a\le1\) |
| 6 | pixel_size | Å/pixel，px>0 |
| 7 | b_factor | Å²，B>=0；0 表示无包络 |
| 8 | phase_shift | rad，加到 chi 中；0 表示无额外相位 |

所有参数必须有限。Cs 若来源为 mm，调用者必须先乘 \(10^7\)；nm 离焦乘 10；度数乘 pi/180。接口不自动猜测或转换单位。若由加速电压 U[V] 得波长，可在宿主用相对论 de Broglie 式
\(\lambda=h_{\rm P}/\sqrt{2m_e eU(1+eU/(2m_ec^2))}\) 再将 m 转 Å；内核不接收电压。

不同颗粒允许不同 px，含义是各自图像物理频率的 CTF；几何仍使用同一个 D 的无量纲 FFT 格点。本版没有不同体像素尺寸引起的几何重采样。

### 5.2 固定公式和符号

设 \(f_x=k_x/(D\,px_n), f_y=k_y/(D\,px_n)\)，\(s^2=f_x^2+f_y^2\)，单位 Å^-2。非 DC 点极角为 theta，像散离焦为

\[
\Delta f_n(\theta)=\frac{\Delta f_u+\Delta f_v}{2}
+\frac{\Delta f_u-\Delta f_v}{2}\cos(2(\theta-\alpha_{\rm ast})).
\]
\[
\chi_n=\pi\lambda_n\Delta f_n(\theta)s^2
-\frac{\pi}{2}C_{s,n}\lambda_n^3s^4+\phi_n,
\]
\[
\boxed{C_n(k)=-\exp(-B_ns^2/4)
\left[\sqrt{1-w_{a,n}^2}\sin\chi_n+w_{a,n}\cos\chi_n\right]}.
\]

该负号及离焦/球差相位约定与 [goCTF 原始论文式 (1)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6692911/) 的 convention 一致；额外 phi 和 B 是本接口明确规定的扩展。外部软件若采用相反约定，必须在输入适配层转换。

DC 不调用 atan2，也不需要定义离焦方位：其离焦和球差项都是 0，chi=phi。phi=0 时 C(0)=-wa。CTF 是实数，且 \(C(-k_x,-k_y)=C(k_x,k_y)\)。本文只在 Omega 内应用 CTF，形成的半片在圆外置零，因此该掩码后的乘法保持 H2。无需也不应假设像散 CTF 分别对单独 x 或 y 反射都不变；特别是未掩码的 Nyquist 列通常有 \(C(h,k_y)\ne C(h,-k_y)\)，不能据此宣称它在周期存储边界上自动厄米。当前 Omega 排除该列。

ctf_params=None 的唯一含义是**单位传递 \(C_n(k)=1\)**。全零参数不是单位 CTF，且其中 wavelength/pixel_size 为零是不合法输入。

## 6. E-step、M-step 和重构

### 6.1 算子 A：完整频域距离

输入 volume=V、particles=P_n、候选 rotations=R_m。令 \(S_m=\mathcal P_{R_m}V\)。返回

\[
\boxed{\mathrm{scores}[n,m]
=\sum_{k\in\Omega}m_2(k_x)\,
|C_n(k)S_m(k)-P_n(k)|^2}.
\]

等价地对 \(\mathcal C\) 求和并将 m2 换为 beta。CTF 在相机/图像频率 k 上计算，不在旋转后的 q 上计算；每颗粒一套 CTF，不随候选姿态改变。

scores 的值包括颗粒能量，未除像素数、频点数、噪声方差或姿态数，无 log、负号和先验项。最优姿态为 argmin_m；相同得分时取最小 m。输出 float32 \([N,M]\)。

由于 Parseval，该得分等于 \(D^2\) 倍经同一带限掩码的实空间残差平方和。若实空间白噪声方差为 sigma_n²，则负对数似然的姿态相关部分是 scores/(2D² sigma_n²)。本接口只输出 scores，不内置 sigma 或后验归一化。

### 6.2 算子 B：给定姿态的加权散射

M-step 的 rotations 为每个输入记录已选定的 \([N,3,3]\)，不是 E-step 的候选姿态表。令非负粒子权重 \(\eta_n\) 默认 1：

\[
X_n(k)=\mathbf1_\Omega(k)\eta_n C_n(k)P_n(k),\qquad
W_n(k)=\mathbf1_\Omega(k)\eta_n C_n(k)^2.
\]
\[
\boxed{G_{\rm num}=\sum_n\mathcal P_{R_n}^*X_n},\qquad
\boxed{G_{\rm den}=\sum_n\mathcal P_{R_n}^*W_n}.
\]

W 作为虚部为零的厄米半片输入相同实伴随。其输出为纯实非负的半体，因此 G_den 用 float32 存储。分子为 complex64。两者使用相同插值权重 a、源 beta 及边界处理；分母不使用 a²，不取 abs(CTF) 代替 CTF²，不再乘额外 m2。

若逐样本执行第 4.4 节，分别令 y=X 或 W 即可。可在同一散射内核中完成两者，但数学上它们是两个独立的累加。eta=0 的样本不产生任何贡献。

软分配 \(\gamma_{n,m}\) 不增加本版接口歧义：调用者可将非零 (n,m) 展平为记录 t，重复 P、CTF，并传 R_m、particle_weights[t]=gamma[n,m]。则求和自然成为 \(\sum_{n,m}\gamma_{n,m}\mathcal P_{R_m}^*(\cdot)\)。M-step 不根据 scores 隐式推断姿态或权重。

### 6.3 宿主端维纳／覆盖归一化

宿主选择有限实标量 tau>0，并执行

\[
V_{\rm rec}[j]=\frac{G_{\rm num}[j]}{G_{\rm den}[j]+\tau},
\qquad
v_{\rm rec}=\operatorname{ifftshift}(\operatorname{irfftn}
(V_{\rm rec},s=(D,D,D),\text{norm="backward"})).
\]

tau 与 G_den 同量纲，无隐藏除以 N 的步骤。本版不在函数签名中传 tau。若另做 tau=0 的诊断，必须明确定义仅在 G_den>0 处相除，其余置零；不能依赖 0/0。

G_den 是正插值散射的覆盖归一化：对全半体实常数 1，\(\mathcal P_R1=1_\Omega\)，所以
\(G_{\rm den}=(\sum_n\eta_n\mathcal P_{R_n}^*C_n^2\mathcal P_{R_n})1\)。
这说明它是该实算子作用于常数方向的结果，不是一般正规算子的精确对角。插值使正规算子存在非对角耦合；在普通未约束独立坐标上，其对角涉及 a²，边界约束还需合并同一自由度。不得将本重构称为精确最小二乘解。

无覆盖、CTF 零点、有限方向、带限、插值及 tau 都限制真值恢复。手性检验不能要求任意体经这一步除法后逐体素恢复到 1e-5。

## 7. 寄存器友好的代数降维及数值规则

### 7.1 消除极角与二倍角函数

令 \(d_0=(\Delta f_u+\Delta f_v)/2,\ d_a=(\Delta f_u-\Delta f_v)/2\)，以及 \(c_a=\cos2\alpha,\ s_a=\sin2\alpha\)。有

\[
\Delta f(\theta)s^2
=(d_0+d_ac_a)f_x^2+2d_as_af_xf_y+(d_0-d_ac_a)f_y^2.
\]

对每颗粒预计算 \(L=1/(D\,px)\) 以及

\[
A_{xx}=\pi\lambda L^2(d_0+d_ac_a),\quad
A_{xy}=2\pi\lambda L^2d_as_a,\quad
A_{yy}=\pi\lambda L^2(d_0-d_ac_a),
\]
\[
A_4=(\pi/2)C_s\lambda^3L^4,\qquad B_2=BL^2/4.
\]

于是对 \(u=k_x^2+k_y^2\)：

\[
\chi=A_{xx}k_x^2+A_{xy}k_xk_y+A_{yy}k_y^2-A_4u^2+\phi,
\]
\[
C=-e^{-B_2u}\,[a\sin\chi+w_a\cos\chi],\quad
a=\sqrt{\max(0,1-w_a^2)}.
\]

内层无需 atan2、sqrt(u) 或 cos(2theta)。进一步令
\(\delta=\arcsin(w_a)\) 在颗粒级预计算，则

\[
a\sin\chi+w_a\cos\chi=\sin(\chi+\delta).
\]

因此 B=0 时内层可只做一次 sin；B>0 时另需 exp。三种写法在实数精度下完全一致。裁判以原物理公式的 FP64 计算作高精度 oracle；生产参考和内核可按相同二次型执行 FP32，不要求不同代数排列的 bitwise 一致。

### 7.2 几何及插值复用

固定姿态和行 ky 时，

\[
q(k_x)=k_x R_{:,0}+k_y R_{:,1},\qquad
q(k_x+\Delta)=q(k_x)+\Delta R_{:,0}.
\]

可外提两列、行基址及块起点，块内用相对 kx 的 FMA；不允许跨整行无限累加步进而任由误差漂移。跨 x=0 时重新判断 Friedel 符号。相同姿态/频率的角点地址与权重与颗粒无关，可在粒子 tile 内复用；CTF 系数与姿态无关，可在 pose tile 内复用。

八角点可按 x→y→z 分级线性组合，减少同时驻留的值。反投影仍必须对相同八权重散射；不因寄存器优化改变权重或把插值改成最近邻。

### 7.3 完整距离与稳定性

数学展开式：

\[
\mathrm{score}_{nm}=E_n+
\sum_\Omega m_2 C_n^2|S_m|^2
-2\sum_\Omega m_2C_n\operatorname{Re}(S_m\overline{P_n}),
\quad E_n=\sum_\Omega m_2|P_n|^2.
\]

E_n 与姿态无关，可以预计算，但绝不能从返回 scores 中删去。默认验收路径直接累加
\(m_2[(C S_{\rm re}-P_{\rm re})^2+(C S_{\rm im}-P_{\rm im})^2]\)，避免在精确匹配附近“大数相减”损失有效位。

只有通过相同近零残差测试的稳定实现才可采用展开式；对负值简单 clamp 到 0 不能修复抵消误差。不要用 FP16/BF16、TF32 或 FP16 原子累加替代 FP32。权重、坐标、CTF、实虚残差、分子分母均至少 FP32；高精度参考及最终内积归约使用 FP64。

允许 FMA 和树形归约，禁止依赖逐元素 bitwise 相同。sin/cos 必须具有对测试相位范围充分的精度；直接使用只在很小相位范围准确的近似不合格。参数预处理需避免溢出，测试应包含非零像散、交叉项、相位及 B。对物理极端参数，若 FP32 中间量非有限，应报非法输入而不是返回 NaN 当作得分。

目标自共轭点只累加实数。FP32 原子加的非确定次序会导致末位差异；可在返回前对两边界平面做一次 Pi3 成对投影以消除舍入造成的厄米偏差，对 G_den 做对应实偶对称平均。该操作在精确数学中是恒等操作，若使用必须计入耗时，不替代正确的重数规则。

## 8. 冻结的 Python 接口

文件名固定为 triton_cryoem_kernels.py。以下为接口定义，不要求本阶段创建该文件。参数名称、顺序、keyword-only 分界和返回顺序均冻结。

~~~python
import torch
import triton

IS_HIP = (torch.version.hip is not None)

def make_autotune_configs(kernel: str) -> list[triton.Config]:
    ...

def triton_project(
    volume: torch.Tensor,
    rotations: torch.Tensor,
    *,
    fourier_radius_cutoff: float | None = None,
) -> torch.Tensor:
    ...

def triton_estep_pose_search(
    volume: torch.Tensor,
    particles: torch.Tensor,
    rotations: torch.Tensor,
    ctf_params: torch.Tensor | None = None,
    *,
    fourier_radius_cutoff: float | None = None,
) -> torch.Tensor:
    ...

def triton_mstep_backproject(
    particles: torch.Tensor,
    rotations: torch.Tensor,
    ctf_params: torch.Tensor | None = None,
    *,
    particle_weights: torch.Tensor | None = None,
    fourier_radius_cutoff: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    ...
~~~

### 8.1 张量形状、布局、返回值

| 名称 | 形状 | dtype / 含义 |
|---|---|---|
| volume | [D,D,H] | complex64，H3 |
| particles | [N,D,H] | complex64，每片 H2 |
| rotations（project/E-step） | [M,3,3] | float32，候选姿态 |
| rotations（M-step） | [N,3,3] | float32，每个记录的给定姿态 |
| ctf_params | [N,9] 或 None | float32，第 5 节 |
| particle_weights | [N] 或 None | float32，有限且 >=0；None 等价全 1 |
| project 返回 | [M,D,H] | contiguous complex64，完整存储半片、圆外为零 |
| E-step 返回 scores | [N,M] | contiguous float32，第 6.1 节完整距离 |
| M-step 返回 G_num | [D,D,H] | contiguous complex64 |
| M-step 返回 G_den | [D,D,H] | contiguous float32，非负、边界实偶对称 |

D 从输入空间轴推断，最后一维必须严格为 D//2+1；N,M>=1。fourier_radius_cutoff=None 明确解析为 float(D//2-1)。非 None 时只接受 Python int/float（不接受 bool），值必须有限、为整数值且在 [0,D//2-1] 内；其它类型报 TypeError，非法数值报 ValueError。

所有输入均为 C-contiguous、同一 GPU 设备，在 ROCm 中仍用 PyTorch 的 cuda device 类型。除可选 None 外，不接受 CPU 标量张量代替参数数组，不自动广播 batch、CTF 或旋转。CPU/complex128 是独立裁判参考能力，不是这些 Triton API 的生产契约。

函数不原地改变输入，每次分配并返回新的输出；M-step 从零开始，不累加上一次调用的残留。使用当前 PyTorch stream，不在公共接口内部强制全设备同步。计时者负责事件同步。输出不承诺 autograd graph。

wrapper 校验形状、dtype、设备、contiguous、半径与权重/参数约束；错误类型分别使用 TypeError（类型/dtype）或 ValueError（形状/数值/设备/布局）。允许先行校验及预处理，但公平端到端计时必须一致地包含其代价；不得只为某一实现隐式复制或修正输入。昂贵的 SO(3)/厄米验证可由调用者在计时外完成，生产函数将其视为前提。

### 8.2 复数访存 ABI

所有 complex64 张量统一用 torch.view_as_real 得到末维长度 2 的 float32 视图，不复制。末维 [0,1] 分别为实部、虚部；必须 stride(-1)==1，且连续复张量的 float32 stride(-2)==2。例如 volume 视图形状 [D,D,H,2]，stride 为 [2DH,2H,2,1]。

内核可以分别 load/store 偏移 2j、2j+1，但不能假设两个独立的实/虚平面，也不能把复共轭实现成整个值取负。未解决 conjugate bit 的视图或非连续 view 不属于合法输入；调用者需在计时策略允许处 resolve_conj().contiguous()。输出使用同一实虚交错布局。

### 8.3 autotune 的最小搜索规范

kernel 只接受 "estep"、"project"、"backproject"，其它值 ValueError。返回非空的全新 Config 列表，必须覆盖以下最小集合：

- estep：BLOCK_K in [128,256]、BLOCK_M in [1,2,4]、num_warps in [4,8]。
- project/backproject：BLOCK_K in [128,256]、num_warps in [4,8]，不携带无用 BLOCK_M。
- HIP：在上述笛卡尔积上加入 waves_per_eu in [1,2,4]，基线 num_stages=1。
- CUDA：在上述笛卡尔积上加入 num_stages in [1,2]，**绝不出现 waves_per_eu**，包括 Config 字典和 launch kwargs。

正确构造示例：

~~~python
# HIP
triton.Config(
    {"BLOCK_K": 128, "BLOCK_M": 1, "waves_per_eu": 2},
    num_warps=4, num_stages=1,
)
# CUDA
triton.Config(
    {"BLOCK_K": 128, "BLOCK_M": 1},
    num_warps=4, num_stages=2,
)
~~~

waves_per_eu 是 HIP 后端选项，放在 Config 的 kwargs 字典，不能作为 Config 构造函数未定义的顶层关键字。[Config 文档](https://triton-lang.org/main/python-api/generated/triton.Config.html)；[HIP 编译选项源码](https://github.com/triton-lang/triton/blob/main/third_party/amd/backend/compiler.py)。本机 Triton 3.7.0 已直接检查此构造签名。

BLOCK_K 是逻辑频率 lane tile 大小，BLOCK_M 是姿态 tile 大小；每个 launch 中 BLOCK 的具体频率展平映射必须与第 2 节一致，不改变求和集合。HIP 的 num_warps 在本机对应 Wave32，不能按旧 AMD Wave64 写死 lane 数。更多配置可以扩展，但不修改公共数学契约；硬件不支持的候选可跳过并保留原因，不能将选项泄漏到另一后端。

调优缓存区分后端/架构、D、N、M、CTF/权重有无和 cutoff。backproject 使用原子加时，**每次 autotune 试跑前都重置 G_num 和 G_den**，最终选定配置的正式调用也从零开始。可使用 reset_to_zero 或等价 pre-hook。否则不同候选会污染输出并导致虚假性能/精度。

### 8.4 Triton 本体伴随检测入口

triton_project 是本版必需的测试入口。对任意合法 Y[M,D,H]：

~~~python
S = triton_project(V, R, fourier_radius_cutoff=r)
G, _ = triton_mstep_backproject(
    Y, R, ctf_params=None,
    particle_weights=None,
    fourier_radius_cutoff=r,
)
~~~

此时 S=PV、G=P*Y；返回的第二个体是 sum P*_m(1_Omega)，可忽略。伴随检测不传“全零 CTF 参数”，不运行 Wiener 除法，也不以 G_den 除 G。

## 9. 裁判验收与非对称手性闭环

### 9.1 伴随性数值指标

高精度参考先在 CPU FP64/complex128 上检验独立随机 V,Y。计算内积前将实虚值提升到 FP64，再乘重数和求和，不能先 FP32 点积后才转 double。

记 L=<PV,Y>、Q=<V,P*Y>，报告两个指标：

\[
\epsilon_{\rm pair}=\frac{|L-Q|}{\max(|L|,|Q|,10^{-30})},
\]
\[
\epsilon_{\rm norm}=\frac{|L-Q|}
{\max(\|PV\|_{\mathbb R,2}\|Y\|_{\mathbb R,2},
       \|V\|_{\mathbb R,3}\|P^*Y\|_{\mathbb R,3},10^{-30})}.
\]

精确零输入需输出精确零。独立随机数据的 L,Q 可能几乎相消至零，pair 指标此时会放大输入/FFT/累加舍入。因此：

1. 公式硬检验：FP64 独立随机输入，pair <1e-6，目标 <1e-10；包含专门的自共轭、轴向和负半空间用例。
2. Triton FP32 硬检验：构造随机 V 以及
   \(Y=S+0.2\,Z\,\|S\|/\|Z\|\)，其中 S=独立参考 PV，Z 是独立合法随机 H2 输入。此构造保留随机扰动并避免点积接近零，要求 pair <1e-5，目标 <1e-6；同时直接比较 Triton S、G 与独立参考，不能只测两个共同错误实现的互相伴随。
3. 继续报告完全独立随机 V,Y 的 pair 和 norm，要求 norm <1e-5；不能隐瞒因抵消较大的 pair 值，也不能只挑一个随机种子声称所有数据逐位一致。

此定义固定误差分母，便于裁判审计；没有把精确代数恒等式改成近似定义。

必测例：D=8/16/32、恒等矩阵、整数 90 度旋转、一般 SO(3)、跨 qx=0 的两侧、零及非零 DC、x=0 正/负 y 伙伴、r=0、r=h-1、零权重角点、重复姿态和重复贡献。边界平面另检查厄米误差。典型直接输出比较采用
\(\|A-B\|_2/\max(\|B\|_2,10^{-30})<10^{-5}\)；
近零 scores 应另以 \(10^{-6}\max(1,E_n)\) 作绝对误差门限，避免零分母。更大规模原子散射的容差若需调整，必须由独立裁判基于规模和误差数据决定，不能在内核中修改结果规避。

### 9.2 手性与几何真值

伴随性无法单独发现“正反都错误地交换轴或反射”的成对错误。必须使用带身份的非共面点集、固定姿态和独立几何 oracle。

建议 D>=16，体坐标 (x,y,z) 为

\[
a_0=(0,0,0),\quad a_1=(2,1,0),\quad
a_2=(-1,3,1),\quad a_3=(1,-2,3),
\]

振幅分别为 1、2、3、5，放置于中心体
v[a_z+h,a_y+h,a_x+h]。三个差向量的有向行列式为 +26，镜像为 -26。不得改用球形或中心对称体。

取 24 个 det=+1 的 signed-permutation 旋转。独立在实空间将每个点投到
\(((R^Ta)_x,(R^Ta)_y)\)，按振幅累加到中心图像，再执行 fftshift+rfft2 和相同 Omega 掩码。它与本文三线性切片在这些整数坐标姿态上精确相同，提供不依赖任何 Friedel/三线性代码的真值。必须包含第 2.3 节 Ry(+pi/2)。

连续随机姿态再用完整 complex FFT 的周期三线性读取作为第二 oracle；该路径不使用半频 Friedel。不能拿连续解析点投影/NUDFT 与离散 FFT 三线性近似强行要求零误差。

E-step 闭环：用固定标签真姿态及非零、含像散 CTF 生成颗粒，候选表包含真姿态及不等价干扰项；检验真姿态得分为零（至浮点精度）、argmin 正确。姿态在该物体/掩码下有实际重合时必须按最小索引 tie 规则处理。

M-step 闭环：同一真颗粒、姿态、CTF、eta、tau 分别送独立参考与 Triton，逐体比较 G_num、G_den、V_rec 及实空间 v_rec。重构与原始体的相关度、手性和分辨率可另报告；不能把近似重构要求成精确逆。若要精确几何重建回路，可在整数旋转、充分覆盖的已观测格点上单独使用 tau=0 诊断，未观测点不纳入恢复等式。

所有手性比较固定姿态标签及坐标系，禁止 det=-1 的对齐或对姿态反射后重新配对。无标签投影集合本身存在手性歧义：对反射 F 和 J=diag(1,1,-1)，镜像体配合 R'=FRJ∈SO(3) 可产生同样的中心切片；裁判不能把这种统计不可辨识性误判为实现错误。

## 10. torch_projectors v0.13.1 公平对齐

已复核该 tag 的源码，固定提交
bd51441ae253bff0199682fb03643fc952d26d56。
其正向对半片全行计算，反投影才在 x=0 省去负半轴及 Nyquist 行。完整轴 Nyquist 取 +h 的 convention 与本文 -h 在当前掩码下不产生有效源差异。统一参数为 r=h-1（或同一允许的更小整数）、linear、oversampling=1.0、shifts=None。正反禁止使用默认 r=h。

源码依据：[正向 CUDA](https://github.com/warpem/torch-projectors/blob/bd51441ae253bff0199682fb03643fc952d26d56/csrc/cuda/3d/projection_3d_to_2d_kernels.cu)、[反投影 CUDA](https://github.com/warpem/torch-projectors/blob/bd51441ae253bff0199682fb03643fc952d26d56/csrc/cuda/3d/backprojection_2d_to_3d_kernels.cu)、[Python 包装](https://github.com/warpem/torch-projectors/blob/bd51441ae253bff0199682fb03643fc952d26d56/torch_projectors/ops.py)。

### 10.1 调用和形状适配

~~~python
S = torch_projectors.project_3d_to_2d_forw(
    V[None], R[None],
    shifts=None, output_shape=(D, D),
    interpolation="linear", oversampling=1.0,
    fourier_radius_cutoff=float(r),
)[0]

# X = eta * C * P；W = eta * C**2，先按相同 Omega 定义。
U, Dw = torch_projectors.backproject_2d_to_3d_forw(
    X[None], R_assigned[None],
    weights=W[None], shifts=None,
    interpolation="linear", oversampling=1.0,
    fourier_radius_cutoff=float(r),
)
U, Dw = U[0], Dw[0]
~~~

weights 用于单独累加权重体，不会自动替输入 X 再乘 CTF。E-step 的 CTF 与完整距离计算由公平基线的配套 PyTorch 代码完成；不能拿纯 projector 的耗时与含 CTF/距离的融合 E-step 总耗时直接相比。

### 10.2 自共轭修正不可省略

v0.13.1 的重构散射对 x=0 平面双写伙伴，但相同目标地址时只保留第一次复杂值，既未补非 DC 源的 beta=2，也未投影为实数。安全半径只解决边界 clamp/drop 差异，不能解决该项。

具体反例：k=(1,0)，R 的第一列为 (1,1,1)/sqrt(3)。原点角点权重
\(a=(1-1/\sqrt3)^3>0\)。对该独立源 y，原始散射在 DC 写 ay，而严格伴随必须写 \(2a\operatorname{Re}y\)。

在相同输入、严格 SO(3)、安全半径下，对 x=0 的四个自共轭角点 \(j=(i_z,i_y,0),i_z,i_y\in\{0,h\}\) 作适配：

\[
G_{\rm num}(j)=
\operatorname{complex}\left(2\operatorname{Re}U(j)
-\mathbf1_{j=0}\sum_n\operatorname{Re}X_n(0,0),\ 0\right),
\]
\[
G_{\rm den}(j)=2D_w(j)
-\mathbf1_{j=0}\sum_nW_n(0,0).
\]

其余点保持 U、Dw。DC 源本身 beta=1，故扣回一次；其余独立源 beta=2。精确当前支持域下，三个 Nyquist 角点为零，实际只修正 DC。浮点累计残差可再用双方一致的边界投影消除，但不能借此掩盖遗漏倍数。

该适配推导来自第 4 节定义，并不宣称 upstream 的其它自动微分/adjoint API 自动等于此契约。CUDA/T4 上必须先与独立裁判验证该路径。FP32 舍入矩阵可产生极小的触边差异，对齐按第 9 节数值容差验收，不要求逐位相同；这不允许放宽半径。若将半径放宽到 h、使用非正交变换、过采样或其它插值，本节适配不再足以保证对齐。

### 10.3 计时范围

分别报告：

- 纯投影：相同 V、R、输出半片与掩码。
- 完整 E-step：包括必要投影、CTF、完整距离及输出 scores。
- 完整 M-step：包括必要 CTF/权重形成、输出清零、分子分母散射、自共轭适配及实际采用的边界投影。

编译和 autotune 与稳态时间分开报告。缓存颗粒能量、CTF 或预计算切片时，必须对双方使用同一复用次数并单列准备成本。测试输入同源、连续布局、同精度；本机 ROCm 验证与 T4 CUDA 基线验证分开标注，不能宣称已在未接入的 T4 上跑通。

## 11. 本阶段实际自检记录

以下是本机 WSL2 Ubuntu-24.04 的 /usr/local/bin/rocm-python 内存脚本结果；没有创建测试脚本文件，也没有实现 Triton Cryo-EM 内核。

1. 独立完整 complex FFT 读取对照半频读取与连续点翻转：D=8/16/32，种子 3/7/19；每例 6 个随机 SO(3)、恒等矩阵、Ry(+pi/2)。
   - CPU FP64：9 例最大 pair 伴随误差 3.3386033265360262e-15。
   - 完整频域与两条半频路径最大相对 L2 差 3.3265430559993553e-16。
   - 故意将自共轭规则改成只写半份贡献，最大 pair 错误 0.2123981339565064，说明测试能检出关键倍数错误。
2. RX 9070 XT / FP32，9 例随机 V 和带 0.2 随机扰动的 Y（第 9.1 节）：
   - 最大 pair 误差 3.256361213000263e-08，最大 norm 误差 1.1909004521263823e-08。
   - 连续点翻转与逐角点路径最大相对差 5.19444149915671e-08。
3. 另一次完全独立随机 FP32 V,Y、独立 full FFT 与 RFFT 路径联合测试：
   - 最大 norm 误差 6.332944519782818e-09。
   - 最大 pair 误差 4.5136486023142125e-05；这是实际观察到的近抵消敏感性，不记录为 pair<1e-5 的通过案例。它促使第 9.1 节同时固定稳定的硬检验构造和两个公开误差指标。
   - 后续固定正向也直接读取同一份半体 V，排除 full FFT/RFFT 路径差异后，独立随机 FP32 测试仍有最大 pair 3.628513807589538e-05、norm 3.512909354404949e-09；对应 D=16、seed=7 的 L=-155.89568117006365、Q=-155.89002447374696。因此不能将该敏感性全部归因于 FFT 路径差异，更不能承诺任意独立随机 FP32 点积的 pair 都低于门槛。
4. D=16、上述非共面带权四点、24 个精确 signed-permutation SO(3)：
   - 有向行列式 +26。
   - 半频投影与独立实空间点投影后 FFT 的相对 L2 误差 1.061224871941364e-16。
5. 另一独立推导使用 NumPy FP64、D=10、7 个随机 SO(3)：
   - pair 误差 4.286061931886005e-16。
   - 两条 Friedel 路径最大绝对差 7.994376728335114e-15。
   - 目标边界厄米误差 0。
6. CTF 代数独立检查：NumPy FP64，D=32、seed=812、20 组随机像散/相位/B 参数。
   - 极坐标与二次型相位最大绝对差 8.526512829121202e-14。
   - 对应 CTF 最大绝对差 5.995204332975845e-14。
   - 双三角函数与预移相单 sin 表达最大绝对差 4.760081218080359e-15。

以上支持数学规约及可执行散射规则；后续仍须由 Carbon 的独立 PyTorch 参考和锁定裁判检验实际 Triton 实现、CTF、E-step、M-step及 CUDA/T4 对齐。

