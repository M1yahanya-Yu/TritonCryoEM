# 用 EMPIAR-10335 从头重构 52 kDa 链霉亲和素四聚体

[English](EMPIAR_10335.md) · [项目主页](../README_ZH.md) · [80S 教程](EMPIAR_10028_ZH.md) · [GPCR 教程](EMPIAR_10786_ZH.md) · [算子原理](V023_ACTIVE_OPERATORS_ZH.md)

这份教程带你在一张 AMD 显卡上，从公开的石墨烯载网 52 kDa 链霉亲和素未居中颗粒栈（`EMPIAR-10335`）出发，在不使用任何沉积欧拉角、STAR 原点位移、外部三维参考图或对称群先验的条件下重构 `phase3/final.mrc`，完成金标准相位随机化半图 FSC 核验与事后刚体 `PDB 6J6K` 比对（既可先跑约 24 分钟的单组种子，也可一键扩展至完整 20 种子复现面板）。想先检查环境，可以只跑第 1 步，无需下载实验数据。

| 开始前 | 本例使用的条件 |
|---|---|
| 起点 | 公开沉积的 11,402 张 Polished 颗粒（128 × 128 px，1.08 Å/px STAR 光学参数按保持 CTF 相位换算至 1.072 Å/px；单层石墨烯载网上的 52 kDa 同源四聚体，原始提取框中 `47.9%` 的颗粒偏离中心超过 `±10 px`）。仅保留电镜 CTF 与束倾采集参数，按种子 `1033502` 确定性划分为两个金标准半集（`5,701 + 5,701`） |
| 盲重构范围 | 不传入任何欧拉角、STAR `_rlnOrigin*` 平移、外部三维参考或点群先验。全程以 `C1` 起步，在双起点（`K=2`）间仅按 Pass-2 `6.0 Å` 跨半集 `C1` `FSC_6A` 无阈值选优，并在 `≤ 6.0 Å`（第 `23` 壳以内）下分两步盲筛 10 个非平凡候选点群（`C2`、`C3`、`C4`、`D2`、`D3`、`D4`、`D7`、`T`、`O`、`I1`，未过门限回退 `C1`：先在 `6.0 Å` 平均图上经 64 个候选标架提议对称轴，再在未平均两半图之间于第 `16..22` 壳验证跨半图相关 `≥ 0.10`）；Stage 0 仅输入标量 `52 kDa` 分子量支撑半径（`23.0 px`） |
| 范围说明 | 本流程为基于已提取未居中颗粒栈的单类（单构象态）从头建模到高分辨精修，**不含**原始电影帧漂移对齐、石墨烯晶格背景扣除、挑颗粒或多类 `Class3D` 筛颗粒 |
| 存储预算 | 原始 EMPIAR 下载约 753 MB（405 个 `.mrcs` 栈 + `run_data.star`），去位姿盲输入张量约 76 MiB（`spectra.npy`、`ctf.npy`、`half_ids.npy`），单种子运行期间临时空间约 2.5 GiB，跑完自动清理中间文件后仅留 **8.56 MiB/种子**（20 种子合计 `< 200 MiB`；建议预留 5 GiB 本地 SSD 空间） |
| 一次实测 | 单卡 RX 9070 XT 16 GB，Windows 原生 ROCm（Python 3.12，PyTorch `2.9.1+rocm7.13.0`），峰值分配显存 **2.43 GiB**；在 20 组配对随机种子（`10335101–10335120`）上，双起点 `K=2` 有 **19/20（95.0%）** 无先验盲锁 `D2`（`+1` 手性 13 个、`−1` 手性 6 个），原生掩膜校正 `FSC_0.143` 中位数为 **2.574 Å**（IQR `0.047 Å`，范围 `2.564–2.649 Å`；全 20 种子刚体 `6J6K` `CC_mask` 中位数 **0.7842**，单种子均耗 **24 分 04 秒**；单起点 `K=1` 为 `12/20 D2`，均耗 **16 分 20 秒**） |

## 1. 先用合成颗粒检查环境与盲测隔离

以下命令按 Linux + Bash 编写（Windows 原生 ROCm PowerShell 下请设置 `$env:TQDM_DISABLE = "1"`，完整 Windows `.venv` 安装命令见第 6 节折叠框）。请将 `WORK` 放在空间充足的本地 SSD 上，且工作目录与输出目录名中避开 `run_data.star`、`6j6k`、`emd_20907`、`emd-20907` 等受盲测审计钩子（`sys.addaudithook`）拦截的名称。

```bash
git clone https://github.com/M1yahanya-Yu/TritonCryoEM.git
cd TritonCryoEM
export TQDM_DISABLE=1
export WORK="$HOME/strep-10335"
export SOURCE="$WORK/source" BLIND="$WORK/blind_inputs"
export PANEL_K1="$WORK/panel_k1" PANEL_K2="$WORK/panel_k2"
export TRITON_CACHE_DIR="$WORK/triton-cache"
mkdir -p "$WORK" "$TRITON_CACHE_DIR"

python -m pip install "numpy>=1.24" "scipy>=1.10" "mrcfile>=1.5" pillow pytest
python -m pip install --no-deps -e .
python - <<'PY'
import torch, triton
assert torch.cuda.is_available(), "GPU device unavailable"
print(torch.cuda.get_device_name(0), torch.__version__, getattr(torch.version, "hip", None), triton.__version__)
PY
```

下载实验数据前先运行纯 CPU 单测，验证极坐标谐波 Stage 0 高斯边缘似然选模、Lommel 圆盘重叠解析积分、留出验证集扰动不变性、盲输入打包器光学列白名单、`SHELL_6A = 23` 高频零泄漏与 `K=1` / `K=2` 缓存隔离：

```bash
python -m pytest -q tests/test_stage0_marginal_center.py tests/test_uncentered10335_k2.py tests/test_pf10335_inputs.py
```

## 2. 下载公开颗粒栈并打包去位姿未居中盲输入

[盲输入打包脚本](../benchmarks/cryoem/uncentered10335/pack_blind.py)从 EBI / PDBj 拉取（或校验本地已有的 `--source` 目录）[EMPIAR-10335 第 2 组 Polished particle stacks](https://www.ebi.ac.uk/empiar/EMPIAR-10335/)（[Han 等人，*PNAS* 2020](https://doi.org/10.1073/pnas.1919114117)），逐文件核对 406 项 [SHA-256 清单](../benchmarks/cryoem/pf10335_sha256.txt)。与合成平移实验不同，`pack_blind` 对 STAR 列执行严格光学白名单校验，**从不读取 `_rlnOriginX`、`_rlnOriginY` 或 `_rlnAngle*`**；仅对每张未居中 128 × 128 原图按外环（`r > 52 px`）做均值方差归一化与负对比度翻转，计算含束倾相位补偿及 `1.08 → 1.072 Å/px` 等相位 CTF 换算的 `rfft2(ifftshift(image)) / 128`，写出 `spectra.npy`、`ctf.npy`、`half_ids.npy`（`5,701 + 5,701`）与 `preprocessing.json`：

```bash
# 若 $SOURCE 下已存有 run_data.star 与 Polish/job043/Micrographs/*.mrcs，可去掉 --download
python -m benchmarks.cryoem.uncentered10335.pack_blind \
  --blind-dir "$BLIND" --source "$SOURCE" --download > "$WORK/pack.log" 2>&1
tail -n 5 "$WORK/pack.log"
```

完成后核对 `$BLIND/preprocessing.json` 中的颗粒数、半集划分与无位姿标记：

```bash
python - "$BLIND" <<'PY'
import json, sys
from pathlib import Path
p = json.loads((Path(sys.argv[1]) / "preprocessing.json").read_text(encoding="utf-8"))
print(p["N"], p["half_counts"], "poses_or_shifts=", p["poses_or_shifts_in_tensor_inputs"])
assert p["N"] == 11402 and p["half_counts"] == [5701, 5701] and not p["poses_or_shifts_in_tensor_inputs"]
PY
```

将事后外部核验所用的晶体结构（`PDB 6J6K`，A–D 四条链）下载到独立于重构运行目录的位置；该文件仅在 `phase3/final.mrc` 与半图 FSC 全部锁定落盘后才会由刚体评估函数读取：

```bash
curl -fL https://files.rcsb.org/download/6J6K.pdb -o "$WORK/external_ref.pdb"
```

## 3. 单种子端到端零先验盲重构（`K=1` 与 `K=2` 双起点）

如果想先快速跑通一组代表性种子（例如中位邻近代表 Seed `10335103`，实测原生掩膜校正 `FSC_0.143` 为 **2.570 Å**，19 种子中位数为 **2.574 Å**），可传入 `--seeds 10335103`。先运行单起点 Pilot A（`K=1`，单卡 RX 9070 XT 约 16.3 分钟），再运行双起点 `K=2` 选优入口（增量约 7.7 分钟，等效完整双起点总耗时约 24.1 分钟）：Pilot B（`seed + 1000 = 10336103`）直接复用 Pilot A 已算好的 Stage 0 二维居中位移（省去 `159.9 s` 重复计算），且仅运行至 Phase 2 第 2 轮（`6.0 Å`）做跨半集 `C1` `FSC_6A` 比较，落选分支在此处即早停截断：

```bash
# 1. 运行单起点 Pilot A（K=1，中位数种子 10335103）
python -m benchmarks.cryoem.uncentered10335.run_20seed_k1_k2 \
  --blind-dir "$BLIND" --pdb "$WORK/external_ref.pdb" \
  --panel-dir "$PANEL_K1" --seeds 10335103 > "$WORK/seed103_k1.log" 2>&1

# 2. 运行双起点选优（K=2）：复用 Stage 0 位移，按 Pass-2 6.0 A C1 半图 FSC 无阈值择优
python -m benchmarks.cryoem.uncentered10335.run_20seed_k1_k2 \
  --blind-dir "$BLIND" --pdb "$WORK/external_ref.pdb" \
  --two-start-from-pilot-a "$PANEL_K1" \
  --panel-dir "$PANEL_K2" --seeds 10335103 > "$WORK/seed103_k2.log" 2>&1
```

| 阶段 | 这一步做什么 | `$PANEL_K2/seed_10335103/` 下保留的关键文件 |
|---|---|---|
| Stage 0 | 两半集各自独立执行极坐标谐波 2D 高斯边缘似然选模（`(K, M, k_max)`）与经验贝叶斯位移居中（`--mass-kda 52.0`，支撑半径 `23.0 px`；Pilot A 与 Pilot B 共享一次 Stage 0） | `stage0_v4/stage0_v4_summary.json`、`stage0_v4/*.png` |
| Phase 1 | 固定随机种子的 48 Å 粗定位 + `Q49`（`K15`，600 步）随机初模重构（`Pilot A = s`，`Pilot B = s + 1000`） | `phase1/phase1.json` |
| Phase 2 · `C1` `6.0 Å` 初筛与盲测点群识别 | 纯 `C1` 跑两轮 Polar-Ring 全局搜索（`V = 4096`，严格截断于 `≤ 6.0 Å` 第 `23` 壳）；按跨半集 `FSC_6A` 无阈值选出胜出起点后，仅用 `≤ 6.0 Å` 信息在 10 个非平凡候选点群（`C2`、`C3`、`C4`、`D2`、`D3`、`D4`、`D7`、`T`、`O`、`I1`，回退 `C1`：在 `6.0 Å` 平均图上抽样 `512` 频点做 64 标架对称轴提议［壳层 `2..14` 拟合、`16..22` 初筛］+ 未平均两半图在 `16 ≤ ‖k‖_2 ≤ 22, x ≥ 1` 全部 `13,339` 个半空间频率格点上做跨半图确认，经验效应量门限 `0.10`）中盲筛对称性，全程不触碰 `< 6.0 Å` 高频壳层 | `pilot_selection.json`、`phase2_c1_screen/c1_trajectory.json`、`phase2_c1_screen/symmetry_screen_pass2.json` |
| Phase 2 · 主全局搜索 | 将两张 `6.0 Å` 半图各自独立对齐至检出的对称轴系（不平均半图），在 `D2` 基本域（第 1 轮采用无偏零中心 `σ = 10 px` 宽高斯平移先验，前 4 轮保留四峰平移模板）或纯 `C1` 下完成 6 轮全局角度—平移精化 | `phase2/trajectory.json` |
| Phase 3 与后处理 | 4 轮局部锥 EM（`1.0° → 0.32°`），末轮执行 `±400 Å`（步长 `50 Å`）单颗粒一维欠焦精修，输出原生 `128³` 与 `1.5×`（`192³ → 128³`）FP64 反投影半图、128 次 Chen 2013 相位随机化校正 FSC，并在未滤波 `phase3/final.mrc` 上统一完成刚体 `6J6K` 核验 | `phase3/final.mrc`、`phase3/metrics.json`、`phase3/postprocess/summary.json`、`phase3/postprocess/model_final_mrc_fit.json` |

## 4. 运行完整 20 种子双起点复现面板

去掉 `--seeds` 即可运行（或断点续跑）全部 20 组配对随机种子（`10335101–10335120`）。第 3 步已在 `$PANEL_K1/rows/` 与 `$PANEL_K2/rows/` 中落盘的种子会自动校验代码指纹 `protocol_fingerprint` 并直接复用，不会重复计算；每跑完一个种子即增量更新汇总表并清理中间张量（每种子仅占 **8.56 MiB** 磁盘）：

```bash
python -m benchmarks.cryoem.uncentered10335.run_20seed_k1_k2 \
  --blind-dir "$BLIND" --pdb "$WORK/external_ref.pdb" \
  --panel-dir "$PANEL_K1" > "$WORK/panel_k1.log" 2>&1

python -m benchmarks.cryoem.uncentered10335.run_20seed_k1_k2 \
  --blind-dir "$BLIND" --pdb "$WORK/external_ref.pdb" \
  --two-start-from-pilot-a "$PANEL_K1" \
  --panel-dir "$PANEL_K2" > "$WORK/panel_k2.log" 2>&1
```

## 5. 检查结果、分阶段耗时与 `PDB 6J6K` 事后刚体核验

用下面的脚本检查单种子或 20 种子面板的对称性盲筛结果、分辨率、图模匹配与总耗时：

```bash
python - "$PANEL_K2" <<'PY'
import json, sys
from pathlib import Path
panel = Path(sys.argv[1])
summary = json.loads((panel / "summary_20seed_52kda_full_p123.json").read_text(encoding="utf-8"))
print("Completed seeds:", summary["completed_count"], "| Symmetry counts:", summary["symmetry_counts"])
agg = summary["aggregate_stats"]
for k in ("corrected_fsc0143_native_A", "unmasked_fsc0143_native_A", "cc_mask", "map_model_fsc05_A", "total_end_to_end_s"):
    if agg.get(k):
        s = agg[k]
        print(f"  {k}: n={s['n']} median={s['median']} (IQR={s['iqr']}, span={s['min']}..{s['max']})")
PY
```

| 20 种子汇总指标（单卡 RX 9070 XT） | 单起点 `K=1`（[汇总 JSON](../benchmarks/results/empiar10335_uncentered_20seed/summary_20seed_52kda_k1.json)） | 双起点 `K=2`（[汇总 JSON](../benchmarks/results/empiar10335_uncentered_20seed/summary_20seed_52kda_k2.json)） | 说明 |
|---|---:|---:|---|
| 10 点群无先验锁定 `D2`（`≤ 6.0 Å`） | `12/20`（`60.0%`；另有 `2 C2`、`6 C1`） | **`19/20`（`95.0%`；仅 `1 C1`）** | 配对精确 McNemar `p = 0.0156`（救活 7 组、丢失 0 组）；跨半集门限 `0.10` |
| 掩膜校正 `FSC_0.143`（原生 `128³`） | 中位 `2.576 Å`（`n=12 D2`，IQR `0.013 Å`） | **中位 `2.574 Å`**（`n=19 D2`，IQR `0.047 Å`） | 19 个 `D2` 种子全宽 `2.564–2.649 Å`（`192³` 超采样分支中位 `2.573 Å`） |
| 原始未掩膜 `FSC_0.143`（原生 `128³`，全 20） | 中位 `2.861 Å`（IQR `1.367 Å`） | **中位 `2.841 Å`**（IQR `0.007 Å`） | 全部 20 组未过滤种子原始未掩膜半图 `FSC_0.143`（`D2` 子集中位 `2.840 Å`） |
| 正反手对映体等价性（`+1` vs. `−1`） | `D2` 中 `9` 个 `+1` / `3` 个 `−1` | `13` 个 `+1`（`2.577 Å`）vs. `6` 个 `−1`（`2.570 Å`） | 盲二维投影重构对正反手完全等价（中位数仅差 `0.007 Å`） |
| 刚体 `PDB 6J6K` `CC_mask`（全 20 种子） | 中位 `0.7816`（IQR `0.5602`）* | **中位 `0.7842`**（IQR `0.0015`） | 在未滤波 `phase3/final.mrc` 上 0 原子移动拟合；芳香侧链局部 CC 中位 `0.8129` |
| 刚体 `PDB 6J6K` 地图–模型 `FSC_0.5` | 中位 `2.933 Å`*（`FSC_0.143` `2.419 Å`） | **中位 `2.921 Å`**（`FSC_0.143` `2.417 Å`） | 唯一落入 `C1` 的离群种子 `10335106`：原始未掩膜 `FSC_0.143 = 4.276 Å`（自动软掩膜 `FSC_true,0.143 = 4.186 Å`），`CC_mask = 0.1744` |
| 单种子平均纯计算墙钟与峰值显存 | `980.1 s`（**16 分 20 秒**） · `2.43 GiB` | `1,444.1 s`（**24 分 04 秒**） · `2.43 GiB` | 自动清理中间文件后每种子仅占磁盘 **8.56 MiB** |

<sub>*对 Seed `10335120`（双起点同样由起点 A 胜出）统一使用原生全网格 `128³` 刚体对接；原始 `2×` 降采样 `64³` 粗搜汇总 JSON 中 `K=1` 中位数为 `0.7810` / `2.939 Å`。</sub>

单卡 RX 9070 XT 16 GB 上双起点 `K=2` 的单种子平均分阶段耗时（[`stage0_marginal_center.py`](../triton_cryoem/stage0_marginal_center.py) + [`run_20seed_k1_k2.py`](../benchmarks/cryoem/uncentered10335/run_20seed_k1_k2.py)）：

- Stage 0（极坐标谐波边缘似然 2D 居中，半集 1 + 半集 2，双起点仅跑一次）：`159.9 s`（含去先验颗粒栈落盘共 `168.7 s`）
- Pilot A Phase 1（`Q49`，600 步）+ Pass-2 `C1` `6.0 Å` 初筛（含对称检验）：`136.2 s + 283.6 s = 419.8 s`
- Pilot B Phase 1（`Q49`，600 步）+ Pass-2 `C1` `6.0 Å` 初筛（复用 Stage 0 位移，在对称检验前停机比对）：`137.7 s + 256.1 s = 393.8 s`（`+6.56 分钟`）
- 胜出起点后续 Phase 2（`D2` / `C1` 6 轮全局搜索）：`225.6 s`
- Phase 3（4 轮局部 EM + `±400 Å` 1D `CtfRefine`）+ 128 次 Chen 2013 相位随机化 FSC + 胜出分支对称检验与读写：`~228.5 s`（其中 Phase 3 GPU 核心耗时 `67.5 s`，128 次 FSC `135.9 s`）
- 事后 `phase3/final.mrc` 刚体 `PDB 6J6K` 双手性核验：`7.7 s`
- **`K=2` 单种子端到端平均合计**：`1,444.1 s`（**24 分 04 秒**；中位数 `1,457.5 s`），峰值分配显存 **2.43 GiB**。

**关于标量分子量支撑半径的边界说明：** 上述流程在 Stage 0 输入了已知样品标量分子量 `52 kDa`（换算支撑半径 `23.0 px`）。在完全不输入分子量的对照诊断中（采用盒宽四分之一 `D/4 = 32.0 px` 支撑；见 `summary_stage0_v4_10335.json`），石墨烯基底背景涨落会使下游 Phase 1 `6.0 Å` 半图相关系数从 `0.8566` 降至 `0.7417`；完全无分子量输入的 `< 50 kDa` 原图 Stage 0 居中仍是待继续攻关的开放问题。

---

## 6. 附：受控 `4 px` 合成平移扰动实验（P1–P3）与跨平台便携 Phase 1

<details>
<summary><strong>展开归档 4 px 合成平移恢复教程（<code>benchmarks.cryoem.repro10335</code>，7 分 29 秒达 2.639 Å）及 XPU / CUDA / Metal 单卡 Phase 1 命令</strong></summary>

该受控扰动实验在准备阶段使用沉积 STAR 原点将 11,402 张颗粒移回中心，再注入 `3.5–4.5 px` 随机方向平移（`default_rng(103350404)`，RMS `4.009 px`），跳过 Stage 0 直接测量 Phase 1–3 的位移与结构恢复能力（原生掩膜校正 `FSC_0.143 = 2.639 Å`，P1 `108.5 s` + P2 `242.9 s` + P3 `97.2 s` 合计 **7 分 29 秒**，`j3_native_masked.mrc` 刚体 `6J6K` `CC_mask = 0.807`）。

### Windows 原生 ROCm 环境配置（PowerShell）

```powershell
$env:TQDM_DISABLE = "1"
$WORK = "D:\em10335_jitter4"
uv venv --python 3.12 .venv-10335
$PY = ".\.venv-10335\Scripts\python.exe"
uv pip install --python $PY --index https://repo.amd.com/rocm/whl-multi-arch/ "torch[device-gfx1201]==2.9.1+rocm7.13.0"
uv pip install --python $PY --default-index https://pypi.org/simple/ "triton-windows==3.9.0.post30"
uv pip install --python $PY -r benchmarks/cryoem/repro10335/requirements.txt
uv pip install --python $PY --no-deps -e .
```

### CPU 单测与完整 `prepare → p1 → p2 → p3 → post → model` 流程

```bash
python -m pytest -q tests/test_pf10335_inputs.py tests/test_repro10335.py tests/test_repro10335_p1.py tests/test_repro10335_p2.py

WORK_J4="$HOME/em10335-jitter4"
python -m benchmarks.cryoem.repro10335 --data "$WORK_J4" --download --plan
python -m benchmarks.cryoem.repro10335 --data "$WORK_J4" --download
python -m json.tool "$WORK_J4/phase3/postprocess/summary.json"

# 可选：在 j3_native_masked.mrc 上运行刚体 6J6K 核验
python -m benchmarks.cryoem.repro10335.model --data "$WORK_J4" --pdb "$WORK/external_ref.pdb"
```

如需复用第 2 步已下载的本地颗粒栈（`$SOURCE`），将 `--download` 替换为 `--source "$SOURCE"` 即可；如需测试已知 `D2` 假设下的 Phase 1 双起点预筛，可运行 `python -m benchmarks.cryoem.repro10335.p1 --data "$WORK_J4" --pilot-seed 10335061`。

### 跨平台单卡便携 Phase 1 入口（[Intel XPU](INTEL_XPU.md)、CUDA、[Apple Metal](APPLE_SILICON.md)）

```bash
python -m benchmarks.cryoem.repro10335.p1.run_portable \
    "$WORK_J4/inputs/jittered" "$WORK_J4/p1_xpu" --device xpu --seed 10335061 --deterministic
```

在 NVIDIA 或 Apple Silicon 设备上将 `--device` 改为 `cuda` 或 `mps`（并去掉 `--deterministic`）。

</details>

## 常见问题与排错

- **下载或打包 SHA-256 校验不一致** —— 对照 [`pf10335_sha256.txt`](../benchmarks/cryoem/pf10335_sha256.txt) 检查归档字节完整性。`pack_blind` 会自动复用 `--source` 下已通过校验的文件且拒绝覆盖异常文件；若中途中断打包，换一个新的 `--blind-dir` 重新运行即可。
- **`PermissionError: Blind guard denied ...`** —— 检查工作目录、`--panel-dir` 与 `--blind-dir` 路径中是否包含受保护子串（`run_data.star`、`6j6k`、`emd_20907`、`emd-20907`），并确保外部参考 PDB 存放在 `--panel-dir` 之外（如 `$WORK/external_ref.pdb`）。
- **20 种子批处理中途中断** —— 保持原 `--panel-dir` 重跑同一条 `run_20seed_k1_k2` 命令即可。`rows/seed_*.json` 中已完成的种子会核对 `protocol_fingerprint` 后自动保留跳过，未完成的临时 `seed_*` 或 `_pilotB_*` 目录会自动清理重算。
