# Zero-Prior Reconstruction of 52 kDa Streptavidin from EMPIAR-10335

[中文文档](EMPIAR_10335_ZH.md) · [Project Home](../README.md) · [80S Tutorial](EMPIAR_10028.md) · [GPCR Tutorial](EMPIAR_10786.md) · [Active Operators](V023_ACTIVE_OPERATORS.md)

This tutorial walks through reconstructing a 52 kDa streptavidin homotetramer supported on monolayer graphene from the public EMPIAR-10335 uncentered particle stack on a single AMD GPU without any deposited poses, STAR origins, external 3D reference map, or symmetry prior. The pipeline produces `phase3/final.mrc`, gold-standard phase-randomized half-map FSCs, and post-hoc rigid-body `PDB 6J6K` validation across either a single seed (~24 min) or the full 20-seed reproducibility panel. To verify your setup first without downloading experimental data, run only Step 1.

| Before you start | Conditions in this benchmark |
|---|---|
| Starting point | 11,402 deposited polished particles (128 × 128 px, 1.08 Å/px STAR optics phase-preserved at 1.072 Å/px; 52 kDa tetramer on graphene, with 47.9% of raw boxes shifted beyond ±10 px from center). Only microscope CTF + beam-tilt optics and deterministic gold-standard half-sets (5,701 + 5,701, seed `1033502`) are kept |
| Blind scope | No deposited Euler angles, no STAR `_rlnOrigin*` translations, no external 3D reference, and no symmetry prior. Reconstruction initializes in `C1`, selects between two independent `C1` starts (`K=2`) purely by Pass-2 `6.0 Å` cross-half `FSC_6A` (zero threshold), and screens 10 non-trivial point groups (`C2`, `C3`, `C4`, `D2`, `D3`, `D4`, `D7`, `T`, `O`, `I1`, with `C1` fallback) in two `≤ 6.0 Å` steps (`64`-frame axis proposal on the `6.0 Å` mean map followed by independent unaveraged cross-half confirmation on shells `16..22`, `gate = 0.10`); Stage 0 receives only the scalar `52 kDa` molecular-mass support radius (`23.0 px`) |
| Pipeline boundary | Single-class (`K=1` compositional state) ab-initio to high-resolution refinement from extracted uncentered particle stacks; **excludes** raw-movie drift alignment, graphene lattice subtraction, particle picking, and multi-class `Class3D` curation |
| Disk budget | ~753 MB raw EMPIAR download (405 `.mrcs` stacks + `run_data.star`), ~76 MiB sanitized blind spectra (`spectra.npy`, `ctf.npy`, `half_ids.npy`), and ~2.5 GiB transient working space per active seed, automatically pruned to **8.56 MiB/seed** after completion (< 200 MiB across all 20 seeds; reserve ~5 GiB on a local SSD) |
| Reference run | Single RX 9070 XT 16 GB, native Windows ROCm (Python 3.12, PyTorch `2.9.1+rocm7.13.0`), **2.43 GiB** peak allocated VRAM; across 20 paired seeds (`10335101–10335120`), two-start `K=2` discovers `D2` blind in **19/20 (95.0%)** seeds (`13` `+1` and `6` `−1` enantiomorphs) at median mask-corrected `FSC_0.143` = **2.574 Å** (IQR `0.047 Å`, span `2.564–2.649 Å`; all-20 rigid `6J6K` `CC_mask` median **0.7842**, mean **24 min 04 s / seed**; single-start `K=1` reaches `12/20 D2` in **16 min 20 s / seed**) |

## 1. Verify the Environment and Blind Isolation with Synthetic Data

Commands below use Bash on Linux (for native Windows ROCm PowerShell, set `$env:TQDM_DISABLE = "1"` and replace `export` variables accordingly; see the Windows `.venv` setup in Section 6 if installing ROCm wheels from scratch). Put `WORK` on a local SSD and avoid protected substrings (`run_data.star`, `6j6k`, `emd_20907`, `emd-20907`) in run directory names, as the reconstruction `sys.addaudithook` blocks them.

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

Run the CPU unit suites before downloading any data. They verify the polar-harmonic Stage 0 marginal-likelihood model selector, analytical Lommel disk overlap, held-out validation invariance, optics-only blind STAR packer whitelist, `SHELL_6A = 23` high-frequency isolation, and `K=1` / `K=2` checkpoint arm isolation:

```bash
python -m pytest -q tests/test_stage0_marginal_center.py tests/test_uncentered10335_k2.py tests/test_pf10335_inputs.py
```

## 2. Download EMPIAR-10335 Stacks and Pack Sanitized Uncentered Blind Tensors

The [blind packer](../benchmarks/cryoem/uncentered10335/pack_blind.py) downloads (or verifies an existing `--source` directory of) [EMPIAR-10335 set 2, Polished particle stacks](https://www.ebi.ac.uk/empiar/EMPIAR-10335/) ([Han et al., *PNAS* 2020](https://doi.org/10.1073/pnas.1919114117)) against the 406-file [SHA-256 manifest](../benchmarks/cryoem/pf10335_sha256.txt). Unlike the synthetic-jitter packer, `pack_blind` enforces an optics-only STAR column whitelist and **never reads `_rlnOriginX`, `_rlnOriginY`, or `_rlnAngle*`**. It normalizes each uncentered 128 × 128 image by its outer annulus (`r > 52 px`), reverses contrast, computes `rfft2(ifftshift(image)) / 128` with beam-tilt phase compensation and exact phase-preserving `1.08 → 1.072 Å/px` CTF reparameterization, and writes `spectra.npy`, `ctf.npy`, `half_ids.npy` (`5,701 + 5,701`), and `preprocessing.json`:

```bash
# Omit --download if $SOURCE already holds run_data.star and Polish/job043/Micrographs/*.mrcs
python -m benchmarks.cryoem.uncentered10335.pack_blind \
  --blind-dir "$BLIND" --source "$SOURCE" --download > "$WORK/pack.log" 2>&1
tail -n 5 "$WORK/pack.log"
```

Confirm that `$BLIND/preprocessing.json` records `N = 11402`, `half_counts = [5701, 5701]`, and `poses_or_shifts_in_tensor_inputs = false`:

```bash
python - "$BLIND" <<'PY'
import json, sys
from pathlib import Path
p = json.loads((Path(sys.argv[1]) / "preprocessing.json").read_text(encoding="utf-8"))
print(p["N"], p["half_counts"], "poses_or_shifts=", p["poses_or_shifts_in_tensor_inputs"])
assert p["N"] == 11402 and p["half_counts"] == [5701, 5701] and not p["poses_or_shifts_in_tensor_inputs"]
PY
```

Fetch the external atomic coordinate file (`PDB 6J6K`, chains `A–D`) into a separate path outside `$PANEL_K1` and `$PANEL_K2`; it is opened **only** after `phase3/final.mrc` and all half-map FSC curves are frozen on disk:

```bash
curl -fL https://files.rcsb.org/download/6J6K.pdb -o "$WORK/external_ref.pdb"
```

## 3. Run a Single Seed End-to-End (`K=1` and Two-Start `K=2`)

To reproduce one representative map first (such as median-adjacent Seed `10335103`, **2.570 Å** native mask-corrected `FSC_0.143` vs. the **2.574 Å** 19-seed median), pass `--seeds 10335103`. First run Pilot A (`K=1`, ~16.3 min on one RX 9070 XT), then run the paired two-start `K=2` selector (~7.7 min incremental; ~24.1 min combined equivalent wall time), which reuses Pilot A's Stage 0 centering shifts (`159.9 s` saved) and runs Pilot B (`seed + 1000 = 10336103`) only through Pass 2 (`6.0 Å`) unless Pilot B achieves a higher cross-half `C1` `FSC_6A`:

```bash
# 1. Single-start Pilot A (K=1) on median seed 10335103
python -m benchmarks.cryoem.uncentered10335.run_20seed_k1_k2 \
  --blind-dir "$BLIND" --pdb "$WORK/external_ref.pdb" \
  --panel-dir "$PANEL_K1" --seeds 10335103 > "$WORK/seed103_k1.log" 2>&1

# 2. Two-start selector (K=2): reuses Stage 0 shifts and selects A vs. B at Pass-2 6.0 A C1 FSC
python -m benchmarks.cryoem.uncentered10335.run_20seed_k1_k2 \
  --blind-dir "$BLIND" --pdb "$WORK/external_ref.pdb" \
  --two-start-from-pilot-a "$PANEL_K1" \
  --panel-dir "$PANEL_K2" --seeds 10335103 > "$WORK/seed103_k2.log" 2>&1
```

| Stage | Operation | Key retained outputs under `$PANEL_K2/seed_10335103/` |
|---|---|---|
| Stage 0 | Independent per-half polar-harmonic 2D marginal-likelihood model selection (`(K, M, k_max)`) + empirical-Bayes translation centering (`--mass-kda 52.0`, `23.0 px` support radius; shared across Pilot A and Pilot B) | `stage0_v4/stage0_v4_summary.json`, `stage0_v4/*.png` |
| Phase 1 | Seeded 48 Å coarse centering + `Q49` (`K15`, 600 steps) stochastic ab-initio 3D seed (`Pilot A = s`, `Pilot B = s + 1000`) | `phase1/phase1.json` |
| Phase 2 · `C1` `6.0 Å` Screen | Two pure-`C1` Polar-Ring passes (`V = 4096`, `≤ 6.0 Å`, shell `23`); zero-threshold `FSC_6A` selection (`choose_pilot_by_fsc_6a`) followed by unrestricted 10-group symmetry screening (`C2`, `C3`, `C4`, `D2`, `D3`, `D4`, `D7`, `T`, `O`, `I1`, with `C1` fallback: `64`-frame axis proposal on `512` sampled modes of the `6.0 Å` mean map [shells `2..14` fit, `16..22` screen] + unaveraged cross-half confirmation across all `13,339` half-space lattice points in `16 ≤ ‖k‖_2 ≤ 22, x ≥ 1`, empirical effect-size gate `0.10`, zero `< 6.0 Å` shells read) | `pilot_selection.json`, `phase2_c1_screen/c1_trajectory.json`, `phase2_c1_screen/symmetry_screen_pass2.json` |
| Phase 2 · Main Search | Orient each `6.0 Å` half-map independently into the detected symmetry frame (`D2` fundamental domain under an unbiased zero-centered `σ = 10 px` Pass-1 shift prior and 4-peak shift stencils through Pass 4, or pure `C1` continuation if `C1`) for 6 global passes | `phase2/trajectory.json` |
| Phase 3 & PostProcess | Four local EM iterations (`1.0° → 0.32°`) with final `±400 Å` (step `50 Å`) per-particle 1D `CtfRefine`, native `128³` and `1.5×` (`192³ → 128³`) FP64 backprojection, 128-replicate Chen 2013 phase-randomized FSC, and locked rigid-body `6J6K` evaluation on unfiltered `phase3/final.mrc` | `phase3/final.mrc`, `phase3/metrics.json`, `phase3/postprocess/summary.json`, `phase3/postprocess/model_final_mrc_fit.json` |

## 4. Run the Full 20-Seed `K=1` and `K=2` Reproducibility Panel

Omit `--seeds` to run (or resume) all 20 seeds (`10335101–10335120`). Already-completed seeds in `$PANEL_K1/rows/` and `$PANEL_K2/rows/` (such as `seed_10335103.json` from Step 3) are automatically verified against the code SHA-256 `protocol_fingerprint` and retained without recomputation, while intermediate `.pt`/`.npy`/`.mrc` scratch tensors are pruned after each seed (`~8.56 MiB/seed`):

```bash
python -m benchmarks.cryoem.uncentered10335.run_20seed_k1_k2 \
  --blind-dir "$BLIND" --pdb "$WORK/external_ref.pdb" \
  --panel-dir "$PANEL_K1" > "$WORK/panel_k1.log" 2>&1

python -m benchmarks.cryoem.uncentered10335.run_20seed_k1_k2 \
  --blind-dir "$BLIND" --pdb "$WORK/external_ref.pdb" \
  --two-start-from-pilot-a "$PANEL_K1" \
  --panel-dir "$PANEL_K2" > "$WORK/panel_k2.log" 2>&1
```

## 5. Inspect Results, Stage Timings, and Rigid-Body `PDB 6J6K` Validation

Inspect either your single-seed run or the completed 20-seed summary JSON:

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

| Metric across 20 seeds (1× RX 9070 XT) | Single-start `K=1` ([JSON](../benchmarks/results/empiar10335_uncentered_20seed/summary_20seed_52kda_k1.json)) | Two-start `K=2` ([JSON](../benchmarks/results/empiar10335_uncentered_20seed/summary_20seed_52kda_k2.json)) | Notes |
|---|---:|---:|---|
| Blind 10-group `D2` discovery (`≤ 6.0 Å`) | `12/20` (`60.0%`; `2 C2`, `6 C1`) | **`19/20` (`95.0%`; `1 C1`)** | Paired exact McNemar `p = 0.0156` (`+7` rescued, `0` lost); `0.10` cross-half gate |
| Mask-corrected `FSC_0.143` (native `128³`) | `2.576 Å` med. (`n=12 D2`, IQR `0.013 Å`) | **`2.574 Å` med.** (`n=19 D2`, IQR `0.047 Å`) | Span `2.564–2.649 Å` across all 19 `D2` seeds (`192³` padded med. `2.573 Å`) |
| Unmasked `FSC_0.143` (native `128³`, all 20) | `2.861 Å` med. (IQR `1.367 Å`) | **`2.841 Å` med.** (IQR `0.007 Å`) | Raw unmasked half-map `FSC_0.143` across all 20 unfiltered seeds (`D2` med. `2.840 Å`) |
| Enantiomorph parity (`+1` vs. `−1` hand) | `9` `+1` / `3` `−1` among `D2` | `13` `+1` (`2.577 Å`) vs. `6` `−1` (`2.570 Å`) | Both hands valid in blind 2D projection tomography (`0.007 Å` median gap) |
| Rigid `PDB 6J6K` `CC_mask` (all 20 seeds) | `0.7816` med. (IQR `0.5602`)* | **`0.7842` med.** (IQR `0.0015`) | 0 atoms moved on unfiltered `phase3/final.mrc`; aromatic CC med. `0.8129` |
| Rigid `PDB 6J6K` `map–model FSC_0.5` | `2.933 Å` med.* (`FSC_0.143` `2.419 Å`) | **`2.921 Å` med.** (`FSC_0.143` `2.417 Å`) | Single `C1` failure seed (`10335106`): raw unmasked `FSC_0.143 = 4.276 Å` (auto-masked `FSC_true,0.143 = 4.186 Å`), `CC_mask = 0.1744` |
| Mean pure-compute wall time & peak VRAM | `980.1 s` (**16 min 20 s**) · `2.43 GiB` | `1,444.1 s` (**24 min 04 s**) · `2.43 GiB` | Retained disk after automatic cleanup: **8.56 MiB/seed** |

<sub>*With consistent full-grid `128³` rigid docking on Seed `10335120` (where `K=2` selected identical Start A; raw `2×`-downsampled `64³` coarse-docking JSON gives `0.7810` / `2.939 Å` across `K=1`).</sub>

Mean stage breakdown per seed for two-start `K=2` on one RX 9070 XT 16 GB ([`stage0_marginal_center.py`](../triton_cryoem/stage0_marginal_center.py) + [`run_20seed_k1_k2.py`](../benchmarks/cryoem/uncentered10335/run_20seed_k1_k2.py)):

- Stage 0 (polar-harmonic marginal-likelihood 2D centering, Half 1 + Half 2, shared once): `159.9 s` (`168.7 s` with blind stack materialization)
- Pilot A Phase 1 (`Q49`, 600 steps) + Pass-2 `C1` `6.0 Å` screen (incl. symmetry screen): `136.2 s + 283.6 s = 419.8 s`
- Pilot B Phase 1 (`Q49`, 600 steps) + Pass-2 `C1` `6.0 Å` screen (reusing Stage 0 shifts, stopped prior to symmetry screen): `137.7 s + 256.1 s = 393.8 s` (`+6.56 min`)
- Winning start remaining Phase 2 (`D2` / `C1` 6-pass global search): `225.6 s`
- Phase 3 (4 local EM rounds + `±400 Å` 1D `CtfRefine`) + 128-rep Chen 2013 FSC + winner symmetry/I/O: `~228.5 s` (`67.5 s` Phase 3 GPU kernel wall, `135.9 s` 128-rep FSC)
- Post-hoc rigid-body `PDB 6J6K` evaluation on `phase3/final.mrc` (both hands): `7.7 s`
- **Mean end-to-end total (`K=2`)**: `1,444.1 s` (**24 min 04 s**; median `1,457.5 s`), peak allocated VRAM **2.43 GiB**.

**Scope note on scalar mass support:** Stage 0 uses the known `52 kDa` molecular-mass support radius (`23.0 px`). In the companion zero-mass-prior diagnostic (`D/4 = 32.0 px` box-quarter support; `summary_stage0_v4_10335.json`), graphene background fluctuations lower Phase 1 `6.0 Å` cross-half map correlation from `0.8566` to `0.7417`; mass-free sub-50 kDa Stage 0 centering remains an open research problem.

---

## 6. Controlled `4 px` Synthetic-Jitter Benchmark (P1–P3) & Portable Phase 1

<details>
<summary><strong>Expand archived 4 px synthetic-jitter tutorial (<code>benchmarks.cryoem.repro10335</code>, 2.639 Å in 7 min 29 s) &amp; XPU / CUDA / Metal Phase 1 commands</strong></summary>

This controlled perturbation experiment centers the 11,402 particles using the deposited STAR origins, injects random `3.5–4.5 px` translations (`default_rng(103350404)`, RMS `4.009 px`), skips Stage 0, and measures Phase 1–3 recovery (`2.639 Å` native mask-corrected `FSC_0.143`, `7 min 29 s` across P1 `108.5 s` + P2 `242.9 s` + P3 `97.2 s`, rigid `6J6K` `CC_mask = 0.807` on `j3_native_masked.mrc`).

### Native Windows ROCm environment setup (PowerShell)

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

### CPU tests & full `prepare → p1 → p2 → p3 → post → model` run

```bash
python -m pytest -q tests/test_pf10335_inputs.py tests/test_repro10335.py tests/test_repro10335_p1.py tests/test_repro10335_p2.py

WORK_J4="$HOME/em10335-jitter4"
python -m benchmarks.cryoem.repro10335 --data "$WORK_J4" --download --plan
python -m benchmarks.cryoem.repro10335 --data "$WORK_J4" --download
python -m json.tool "$WORK_J4/phase3/postprocess/summary.json"

# Optional post-hoc rigid-body 6J6K check on j3_native_masked.mrc
python -m benchmarks.cryoem.repro10335.model --data "$WORK_J4" --pdb "$WORK/external_ref.pdb"
```

To reuse already-downloaded stacks (`$SOURCE`), replace `--download` with `--source "$SOURCE"`. To test the optional Phase 1 two-start `D2` diagnostic on centered+jittered inputs, run `python -m benchmarks.cryoem.repro10335.p1 --data "$WORK_J4" --pilot-seed 10335061`.

### Portable single-GPU Phase 1 runner ([Intel XPU](INTEL_XPU.md), CUDA, [Apple Metal](APPLE_SILICON.md))

```bash
python -m benchmarks.cryoem.repro10335.p1.run_portable \
    "$WORK_J4/inputs/jittered" "$WORK_J4/p1_xpu" --device xpu --seed 10335061 --deterministic
```

Select `--device cuda` or `--device mps` (omitting `--deterministic`) on NVIDIA or Apple Silicon GPUs.

</details>

## Troubleshooting

- **SHA-256 mismatch during download or packing** — verify the archive files against [`pf10335_sha256.txt`](../benchmarks/cryoem/pf10335_sha256.txt). `pack_blind` reuses verified files in `--source` and never overwrites mismatched bytes; pass a fresh `--blind-dir` if an earlier packing attempt was interrupted.
- **`PermissionError: Blind guard denied ...`** — ensure your workspace, `--panel-dir`, and `--blind-dir` paths do not contain protected substrings (`run_data.star`, `6j6k`, `emd_20907`, `emd-20907`), and keep the external `PDB` file outside `--panel-dir` (for example `$WORK/external_ref.pdb`).
- **Interrupted 20-seed panel** — re-run the exact `run_20seed_k1_k2` command with the same `--panel-dir`. Completed seed rows under `rows/seed_*.json` are validated against `protocol_fingerprint` and retained automatically while any incomplete temporary `seed_*` or `_pilotB_*` directory is cleaned and restarted.
