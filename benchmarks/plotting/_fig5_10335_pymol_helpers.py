"""PyMOL 3D volume/submap rendering and raw EMPIAR-10335 micrograph/particle patch helpers
for Figure 5 physical validation."""
from __future__ import annotations

import json
import math
import os
import pathlib
import subprocess
import sys

import matplotlib.image as mpimg
import matplotlib.patches as mpatches
import mrcfile
import numpy as np
from PIL import Image

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA_ROOT = pathlib.Path(os.environ.get("TRITON_CRYOEM_DATA_ROOT", r"F:\triton_cryoem_data"))


C_NAVY = "#004B87"
C_STEEL = "#2E6A9B"
C_SLATE = "#5D88B0"
C_TEAL = "#2A7B76"
C_AMBER = "#C78A49"
C_CORAL = "#C44536"
C_PLUM = "#98629C"
C_TEXT = "#1E242B"
C_MUTED = "#52606D"
C_AXIS = "#8A98A8"
C_BORDER = "#D4E0EC"
C_GRID = "#E6EDF4"
C_BG = "#FFFFFF"
C_PILL_OK = "#EAF5F3"
C_PILL_NAVY = "#EEF4FA"
C_PILL_WARN = "#FDF1EF"

PANEL_K2 = DATA_ROOT / "overnight_20261229" / "panel_20seed_52kda_2start_k2_s101"
REP_SEED_DIR = PANEL_K2 / "seed_10335103"   # Median-adjacent D2 seed: 2.570 A, native Hand = +1!
FAIL_SEED_DIR = PANEL_K2 / "seed_10335106"  # Single C1 collapsed outlier: CC_mask = 0.1744
STAGE_REPRO_DIR = DATA_ROOT / "empiar10335_stage0b_repro_20261229_1547"
PDB_REF = DATA_ROOT / "empiar_10335_blind" / "reference" / "6J6K.pdb"
RAW_STACK_0002 = DATA_ROOT / "empiar_10335_blind" / "data" / "Polish" / "job043" / "Micrographs" / "stack_0002_shiny.mrcs"
RAW_STACK_0005 = DATA_ROOT / "empiar_10335_blind" / "data" / "Polish" / "job043" / "Micrographs" / "stack_0005_shiny.mrcs"
STAR_ORACLE = DATA_ROOT / "empiar_10335_blind" / "oracle_ground_truth" / "run_data.star"
OUT_TMP = DATA_ROOT / "fig_10335_20seed_build"


def _win_to_wsl(p: pathlib.Path) -> str:
    s = str(p.resolve())
    return f"/mnt/{s[0].lower()}{s[2:].replace(chr(92), '/')}"


def _prepare_seed103_and_106_assets(out_dir: pathlib.Path) -> dict:
    """Prepare z-scored native right-hand Seed 10335103 map, aligned 6J6K PDB, and z-scored Seed 10335106 C1 map."""
    import torch
    import torch.nn.functional as F
    from benchmarks.cryoem.repro10335 import model as model_6j6k

    out_dir.mkdir(parents=True, exist_ok=True)
    fit = json.loads((REP_SEED_DIR / "phase3" / "postprocess" / "model_final_mrc_fit.json").read_text(encoding="utf-8"))
    vol, apix, _, _ = model_6j6k.load_mrc(REP_SEED_DIR / "phase3" / "final.mrc")
    coords, meta, lines = model_6j6k.parse_pdb_atoms(PDB_REF)
    hand = int(fit["hand"])
    assert hand == 1, f"Expected Seed 10335103 native hand +1, got {hand}"
    rot = np.asarray(fit["R"], dtype=np.float64)
    shift = np.asarray(fit["t"], dtype=np.float64)
    z = ((vol - vol.mean()) / (vol.std() + 1e-12)).astype(np.float32)

    mrc_103 = out_dir / "seed103_native_righthand_z.mrc"
    pdb_103 = out_dir / "seed103_6J6K_aligned.pdb"
    mrc_103.unlink(missing_ok=True)
    model_6j6k.save_mrc(mrc_103, z, apix)
    model_6j6k.write_transformed_pdb(lines, rot, shift, pdb_103)

    # Also z-score failed C1 seed 10335106 for 3D + 2D negative control
    vol106, _, _, _ = model_6j6k.load_mrc(FAIL_SEED_DIR / "phase3" / "final.mrc")
    z106 = ((vol106 - vol106.mean()) / (vol106.std() + 1e-12)).astype(np.float32)
    mrc_106 = out_dir / "seed106_c1_collapsed_z.mrc"
    mrc_106.unlink(missing_ok=True)
    model_6j6k.save_mrc(mrc_106, z106, apix)

    # Deterministic Step-0 128^3 Gaussian white-noise initial sphere (matching Phase 1 init envelope)
    rng = np.random.default_rng(10336103)
    zz, yy, xx = np.mgrid[0:128, 0:128, 0:128].astype(np.float32) - 63.5
    rr = np.sqrt(xx**2 + yy**2 + zz**2)
    env = 0.5 * (1.0 + np.cos(np.pi * np.clip((rr - 16.0) / 10.0, 0.0, 1.0)))
    env[rr > 26.0] = 0.0
    wn_raw = rng.standard_normal((128, 128, 128), dtype=np.float32) * env
    wn_z = ((wn_raw - wn_raw.mean()) / (wn_raw.std() + 1e-12)).astype(np.float32)

    # Per-residue local CCs on Seed 10335103
    coords_al = coords @ rot.T + shift
    D = vol.shape[0]
    sim = model_6j6k.atoms_to_density(coords_al, (D, D, D), apix, sigma_A=1.0)
    vol_t = torch.from_numpy(z)[None, None]
    pts_t = torch.from_numpy(coords_al.astype(np.float32))
    grid = ((pts_t / apix) * (2.0 / (D - 1)) - 1.0).reshape(1, 1, 1, -1, 3)
    atom_z = F.grid_sample(vol_t, grid, mode="bilinear", padding_mode="zeros", align_corners=True).reshape(-1).numpy()

    by_res: dict[tuple[str, str, str], list] = {}
    for i, (ch, resn, resi, atom) in enumerate(meta):
        if resn in ("PHE", "TYR", "TRP"):
            by_res.setdefault((ch, resn, str(resi)), []).append((atom, float(atom_z[i]), coords_al[i]))
    ring_atoms = {"CG", "CD1", "CD2", "CE1", "CE2", "CZ", "NE1", "CE3", "CZ2", "CZ3", "CH2", "OH"}
    per_res = {}
    rad_px = int(math.ceil(4.5 / apix))
    for key, items in by_res.items():
        r_z = [zv for a, zv, _ in items if a in ring_atoms]
        if len(r_z) < 5:
            continue
        c = np.mean([p for _, _, p in items], axis=0) / apix
        ix, iy, iz = int(round(c[0])), int(round(c[1])), int(round(c[2]))
        sub_e = z[iz - rad_px : iz + rad_px + 1, iy - rad_px : iy + rad_px + 1, ix - rad_px : ix + rad_px + 1]
        sub_s = sim[iz - rad_px : iz + rad_px + 1, iy - rad_px : iy + rad_px + 1, ix - rad_px : ix + rad_px + 1]
        per_res[key] = {
            "local_cc": float(np.corrcoef(sub_e.ravel(), sub_s.ravel())[0, 1]),
            "ring_mean_z": float(np.mean(r_z)),
        }
    return {"fit": fit, "per_res": per_res, "z_103": z, "z_106": z106, "wn_z": wn_z, "apix": apix}


def _parse_pdb_atoms(pdb_path: pathlib.Path) -> list[dict]:
    atoms = []
    for ln in pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ln.startswith(("ATOM  ", "HETATM")):
            elem = ln[76:78].strip()
            name = ln[12:16].strip()
            if elem == "H" or (not elem and name.startswith("H")):
                continue
            atoms.append(
                dict(
                    chain=ln[21].strip(),
                    resn=ln[17:20].strip(),
                    resi=int(ln[22:26].strip()),
                    name=name,
                    xyz=np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=np.float64),
                )
            )
    return atoms


def _fourier_upsample_4x_submap(vol_3d: np.ndarray, apix: float, bmin_xyz: np.ndarray, bmax_xyz: np.ndarray, out_p: pathlib.Path, margin_A: float = 5.2) -> None:
    D = vol_3d.shape[0]
    pad_outer = 4
    mn = np.maximum(np.floor((bmin_xyz - (margin_A + pad_outer * apix)) / apix).astype(int), 0)
    mx = np.minimum(np.ceil((bmax_xyz + (margin_A + pad_outer * apix)) / apix).astype(int), D - 1)
    for ax_i in range(3):
        if (mx[ax_i] - mn[ax_i] + 1) % 2 == 1:
            if mx[ax_i] < D - 1:
                mx[ax_i] += 1
            else:
                mn[ax_i] -= 1
    raw = np.asarray(vol_3d[mn[2] : mx[2] + 1, mn[1] : mx[1] + 1, mn[0] : mx[0] + 1], dtype=np.float64)
    nz, ny, nx = raw.shape
    wins = []
    for n_len in (nz, ny, nx):
        w = np.ones(n_len, dtype=np.float64)
        for k in range(min(pad_outer, n_len // 3)):
            v = 0.5 * (1.0 - math.cos(math.pi * (k + 0.5) / pad_outer))
            w[k] = v
            w[n_len - 1 - k] = v
        wins.append(w)
    tapered = raw * wins[0][:, None, None] * wins[1][None, :, None] * wins[2][None, None, :]
    F_sub = np.fft.fftshift(np.fft.fftn(tapered))
    uz, uy, ux = 4 * nz, 4 * ny, 4 * nx
    F_pad = np.zeros((uz, uy, ux), dtype=np.complex128)
    z0, y0, x0 = (uz - nz) // 2, (uy - ny) // 2, (ux - nx) // 2
    F_pad[z0 : z0 + nz, y0 : y0 + ny, x0 : x0 + nx] = F_sub
    up = (np.fft.ifftn(np.fft.ifftshift(F_pad)).real * 64.0).astype(np.float32)
    c_trim = 4 * pad_outer
    up_crop = np.ascontiguousarray(up[c_trim : uz - c_trim, c_trim : uy - c_trim, c_trim : ux - c_trim], dtype=np.float32)
    sub_apix = apix / 4.0
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with mrcfile.new(str(out_p), overwrite=True) as mrc:
        mrc.set_data(up_crop)
        mrc.voxel_size = (sub_apix, sub_apix, sub_apix)
        mrc.header.nxstart, mrc.header.nystart, mrc.header.nzstart = 0, 0, 0
        mrc.header.origin.x = float((mn[0] + pad_outer) * apix)
        mrc.header.origin.y = float((mn[1] + pad_outer) * apix)
        mrc.header.origin.z = float((mn[2] + pad_outer) * apix)
        mrc.update_header_stats()


def _orthonormal_view(ux: np.ndarray, uy: np.ndarray, center: np.ndarray, dist: float, clip: float = 40.0) -> list[float]:
    ux = ux / np.linalg.norm(ux)
    uy = uy - np.dot(uy, ux) * ux
    uy = uy / np.linalg.norm(uy)
    uz = np.cross(ux, uy)
    uz = uz / np.linalg.norm(uz)
    return [
        float(ux[0]), float(uy[0]), float(uz[0]),
        float(ux[1]), float(uy[1]), float(uz[1]),
        float(ux[2]), float(uy[2]), float(uz[2]),
        0.0, 0.0, -float(dist),
        float(center[0]), float(center[1]), float(center[2]),
        float(dist - clip), float(dist + clip), -20.0,
    ]


def _rot_basis(ux: np.ndarray, uy: np.ndarray, deg_y: float = 0.0, deg_x: float = 0.0):
    ux = ux / np.linalg.norm(ux)
    uy = uy - np.dot(uy, ux) * ux
    uy = uy / np.linalg.norm(uy)
    uz = np.cross(ux, uy)
    cy, sy = math.cos(math.radians(deg_y)), math.sin(math.radians(deg_y))
    ux2 = cy * ux + sy * uz
    uz2 = -sy * ux + cy * uz
    cx, sx = math.cos(math.radians(deg_x)), math.sin(math.radians(deg_x))
    uy3 = cx * uy - sx * uz2
    return ux2, uy3


def _autocrop_with_white_pad(img: np.ndarray, pad_lr: int = 85, pad_top: int = 40, pad_bot: int = 115):
    rgb = img[..., :3]
    mask = np.any(rgb < 0.975, axis=-1)
    if not np.any(mask):
        return img, 0, 0
    ys, xs = np.nonzero(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = img[y0:y1, x0:x1]
    h, w = crop.shape[:2]
    ch = crop.shape[2] if crop.ndim == 3 else 1
    canvas = np.ones((h + pad_top + pad_bot, w + 2 * pad_lr, ch), dtype=crop.dtype)
    if ch == 4:
        canvas[..., 3] = 1.0
    canvas[pad_top : pad_top + h, pad_lr : pad_lr + w] = crop
    return canvas, x0 - pad_lr, y0 - pad_top


def render_pymol_physical_panels(out_dir: pathlib.Path) -> dict:
    """Render Seed 10335103 full D2 tetramer, beta-strand + aromatics, Trp92, and Seed 10335106 C1 failure via WSL2 PyMOL."""
    mrc_103 = out_dir / "seed103_native_righthand_z.mrc"
    pdb_103 = out_dir / "seed103_6J6K_aligned.pdb"
    mrc_106 = out_dir / "seed106_c1_collapsed_z.mrc"

    with mrcfile.open(str(mrc_103), permissive=False) as m:
        vol_z = np.asarray(m.data, dtype=np.float32).copy()
        apix = float(m.voxel_size.x)

    atoms = _parse_pdb_atoms(pdb_103)
    by_chain = {c: np.array([a["xyz"] for a in atoms if a["chain"] == c]) for c in "ABCD"}
    all_xyz = np.array([a["xyz"] for a in atoms])
    ctr_all = all_xyz.mean(axis=0)

    cA, cB, cC, cD = (by_chain[c].mean(axis=0) for c in "ABCD")
    ux_a = (cA + cC) - (cB + cD)
    uy_a = (cC + cD) - (cA + cB)
    ux_a = ux_a / np.linalg.norm(ux_a)
    uy_a = uy_a - np.dot(uy_a, ux_a) * ux_a
    uy_a = uy_a / np.linalg.norm(uy_a)
    uz_a = np.cross(ux_a, uy_a)
    if np.dot(cA - ctr_all, uz_a) < 0:
        ux_a = -ux_a
    ux_a, uy_a = _rot_basis(ux_a, uy_a, deg_y=-14.0, deg_x=10.0)
    view_tet = _orthonormal_view(ux_a, uy_a, ctr_all, dist=198.0, clip=78.0)

    # Panel C: Chain A Aromatic Triad (Trp21, Tyr22, Phe29) tightly carved mesh
    b_atoms = [a for a in atoms if a["chain"] == "A" and a["resi"] in (21, 22, 29)]
    b_xyz = np.array([a["xyz"] for a in b_atoms])
    sub_c_mrc = out_dir / "seed103_sub_aromatics_4x.mrc"
    _fourier_upsample_4x_submap(vol_z, apix, b_xyz.min(axis=0), b_xyz.max(axis=0), sub_c_mrc, margin_A=4.8)
    p21 = np.array([a["xyz"] for a in b_atoms if a["resi"] == 21]).mean(axis=0)
    p22 = np.array([a["xyz"] for a in b_atoms if a["resi"] == 22]).mean(axis=0)
    p29 = np.array([a["xyz"] for a in b_atoms if a["resi"] == 29]).mean(axis=0)
    ctr_b = b_xyz.mean(axis=0)
    ux_b = p29 - 0.5 * (p21 + p22)
    uy_b = p21 - p22
    trp21_ring = np.array([a["xyz"] for a in b_atoms if a["resi"] == 21 and a["name"] in ("CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2")])
    _, _, vt21 = np.linalg.svd(trp21_ring - trp21_ring.mean(0))
    uz_b_cand = np.cross(ux_b, uy_b)
    if abs(np.dot(uz_b_cand / np.linalg.norm(uz_b_cand), vt21[2])) < 0.4:
        ux_b, uy_b = _rot_basis(ux_b, uy_b, deg_y=28.0, deg_x=12.0)
    else:
        ux_b, uy_b = _rot_basis(ux_b, uy_b, deg_y=12.0, deg_x=-8.0)
    view_arom = _orthonormal_view(ux_b, uy_b, ctr_b, dist=37.5, clip=17.5)

    # Panel E: High-contour Trp92 bicyclic indole + C=O
    c_atoms = [a for a in atoms if a["chain"] == "A" and a["resi"] == 92]
    c_xyz = np.array([a["xyz"] for a in c_atoms])
    sub_e_mrc = out_dir / "seed103_sub_trp92_4x.mrc"
    _fourier_upsample_4x_submap(vol_z, apix, c_xyz.min(axis=0), c_xyz.max(axis=0), sub_e_mrc, margin_A=5.0)
    ring92 = np.array([a["xyz"] for a in c_atoms if a["name"] in ("CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2")])
    ca92 = next(a["xyz"] for a in c_atoms if a["name"] == "CA")
    o92 = next(a["xyz"] for a in c_atoms if a["name"] == "O")
    _, _, vt92 = np.linalg.svd(ring92 - ring92.mean(0))
    uz_c = vt92[2]
    ux_c = ring92.mean(0) - o92
    ux_c = ux_c - np.dot(ux_c, uz_c) * uz_c
    ux_c = ux_c / np.linalg.norm(ux_c)
    uy_c = np.cross(uz_c, ux_c)
    if np.dot(ca92 - ring92.mean(0), uy_c) < 0:
        uy_c = -uy_c
    ux_c, uy_c = _rot_basis(ux_c, uy_c, deg_y=-16.0, deg_x=14.0)
    ctr_c = 0.65 * ring92.mean(0) + 0.35 * o92
    view_trp92 = _orthonormal_view(ux_c, uy_c, ctr_c, dist=26.5, clip=14.0)

    # Seed 106 collapsed C1 view centered at box center
    box_ctr = np.array([64.0 * apix, 64.0 * apix, 64.0 * apix], dtype=np.float64)
    view_106 = _orthonormal_view(np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), box_ctr, dist=165.0, clip=68.0)

    png_tet = out_dir / "fig5_phys_tetramer_103.png"
    png_arom = out_dir / "fig5_phys_aromatics_103.png"
    png_trp92 = out_dir / "fig5_phys_trp92_103.png"
    png_106 = out_dir / "fig5_phys_collapsed_106.png"
    meta_json = out_dir / "fig5_phys_anchors.json"
    py_script = out_dir / "_pymol_fig5_phys_wsl.py"

    py_script.write_text(
        f"""
import json, math
from pymol import cmd

def proj_anchor(sel_str, W, H):
    m = cmd.get_model(sel_str)
    xs = [a.coord[0] for a in m.atom]
    ys = [a.coord[1] for a in m.atom]
    zs = [a.coord[2] for a in m.atom]
    px0, py0, pz0 = sum(xs)/len(xs), sum(ys)/len(ys), sum(zs)/len(zs)
    v = cmd.get_view()
    fov = float(cmd.get("field_of_view"))
    dx, dy, dz = px0 - v[12], py0 - v[13], pz0 - v[14]
    xc = v[0]*dx + v[3]*dy + v[6]*dz + v[9]
    yc = v[1]*dx + v[4]*dy + v[7]*dz + v[10]
    hh = abs(v[11]) * math.tan(math.radians(fov * 0.5))
    wh = hh * (float(W) / float(H))
    u = 0.5 * (W - 1.0) + 0.5 * W * (xc / wh)
    w = 0.5 * (H - 1.0) - 0.5 * H * (yc / hh)
    px_per_A = (0.5 * H) / max(hh, 1e-6)
    return [round(u, 2), round(w, 2), round(px_per_A, 4)]

def studio_setup():
    cmd.bg_color("white")
    cmd.set("normalize_ccp4_maps", 0)
    cmd.set("ray_opaque_background", 1)
    cmd.set("orthoscopic", 1)
    cmd.set("antialias", 2)
    cmd.set("ray_trace_mode", 0)
    cmd.set("ray_shadows", 1)
    cmd.set("ambient", 0.36)
    cmd.set("direct", 0.62)
    cmd.set("specular", 0.20)
    cmd.set("shininess", 34)
    cmd.set("light_count", 2)
    cmd.set("two_sided_lighting", 1)
    cmd.set("surface_quality", 1)
    cmd.set_color("c_navy", [0.000, 0.294, 0.529])
    cmd.set_color("c_steel", [0.180, 0.416, 0.608])
    cmd.set_color("c_slate", [0.365, 0.533, 0.690])
    cmd.set_color("c_teal", [0.165, 0.482, 0.463])
    cmd.set_color("c_amber", [0.780, 0.541, 0.286])
    cmd.set_color("c_coral", [0.769, 0.271, 0.212])
    cmd.set_color("c_plum", [0.596, 0.384, 0.612])
    cmd.set_color("c_cloud", [0.635, 0.776, 0.894])

anchors = {{}}

# 1) Representative Median Seed 10335103 Pure Opaque D2 Tetramer (0 ribbons)
cmd.reinitialize()
studio_setup()
cmd.load("{_win_to_wsl(pdb_103)}", "prot")
cmd.load("{_win_to_wsl(mrc_103)}", "map_full")
cmd.hide("everything", "prot")
for ch_id, col_nm in (("A", "c_navy"), ("B", "c_teal"), ("C", "c_amber"), ("D", "c_slate")):
    cmd.isosurface(f"surf_{{ch_id}}", "map_full", 2.2, f"prot and chain {{ch_id}}", carve=3.5)
    cmd.color(col_nm, f"surf_{{ch_id}}")
    cmd.set("ray_interior_color", col_nm, f"surf_{{ch_id}}")
    cmd.set("transparency", 0.0, f"surf_{{ch_id}}")
cmd.set_view({tuple(view_tet)})
W, H = 1550, 1400
anchors["B"] = {{
    "W": W, "H": H,
    "chainA": proj_anchor("prot and chain A", W, H),
    "chainB": proj_anchor("prot and chain B", W, H),
    "chainC": proj_anchor("prot and chain C", W, H),
    "chainD": proj_anchor("prot and chain D", W, H),
    "siteC": proj_anchor("prot and chain A and resi 21+22+29", W, H),
    "siteE": proj_anchor("prot and chain A and resi 92", W, H),
}}
cmd.ray(W, H)
cmd.png("{_win_to_wsl(png_tet)}", dpi=300)

# 2) Beta-Strand Separation & Aromatic Triad (Chain A Trp21, Tyr22, Phe29)
cmd.reinitialize()
studio_setup()
cmd.load("{_win_to_wsl(pdb_103)}", "prot")
cmd.load("{_win_to_wsl(sub_c_mrc)}", "map_b")
cmd.hide("everything", "prot")
cmd.show("cartoon", "prot and chain A and resi 16-35")
cmd.color("c_slate", "prot and chain A and resi 16-35")
cmd.set("cartoon_transparency", 0.68, "prot")
sel_b = "prot and chain A and resi 21+22+29"
cmd.show("sticks", sel_b)
cmd.set("stick_radius", 0.19)
cmd.color("c_amber", sel_b + " and elem C")
cmd.color("c_navy", sel_b + " and elem N")
cmd.color("c_coral", sel_b + " and elem O")
# Carve mesh strictly around shown aromatic triad sticks (resi 21+22+29) — zero empty neighboring mesh lobes
cmd.isosurface("cloud_b", "map_b", 2.8, sel_b, carve=1.80)
cmd.color("c_cloud", "cloud_b")
cmd.set("transparency", 0.80, "cloud_b")
cmd.isomesh("mesh_b", "map_b", 2.8, sel_b, carve=1.80)
cmd.color("c_navy", "mesh_b")
cmd.set("mesh_width", 0.55)
cmd.set_view({tuple(view_arom)})
W, H = 1450, 1300
anchors["C"] = {{
    "W": W, "H": H,
    "trp21": proj_anchor("prot and chain A and resi 21 and name CE2+CZ2+CH2", W, H),
    "tyr22": proj_anchor("prot and chain A and resi 22 and name CE1+CZ+OH", W, H),
    "phe29": proj_anchor("prot and chain A and resi 29 and name CE1+CZ+CE2", W, H),
}}
cmd.ray(W, H)
cmd.png("{_win_to_wsl(png_arom)}", dpi=300)

# 3) High-Contour Indole Ring & Backbone C=O (Chain A Trp92, 5.8 sigma)
cmd.reinitialize()
studio_setup()
cmd.load("{_win_to_wsl(pdb_103)}", "prot")
cmd.load("{_win_to_wsl(sub_e_mrc)}", "map_c")
cmd.hide("everything", "prot")
cmd.show("cartoon", "prot and chain A and resi 85-99")
cmd.color("c_slate", "prot and chain A and resi 85-99")
cmd.set("cartoon_transparency", 0.76, "prot")
sel_c = "prot and chain A and resi 92"
cmd.show("sticks", sel_c)
cmd.set("stick_radius", 0.19)
cmd.color("c_amber", sel_c + " and elem C")
cmd.color("c_navy", sel_c + " and elem N")
cmd.color("c_coral", sel_c + " and elem O")
cmd.isosurface("cloud_c", "map_c", 5.8, sel_c, carve=1.85)
cmd.color("c_cloud", "cloud_c")
cmd.set("transparency", 0.82, "cloud_c")
cmd.isomesh("mesh_c", "map_c", 5.8, sel_c, carve=1.85)
cmd.color("c_navy", "mesh_c")
cmd.set("mesh_width", 0.58)
cmd.set_view({tuple(view_trp92)})
W, H = 1450, 1180
anchors["E"] = {{
    "W": W, "H": H,
    "ring": proj_anchor("prot and chain A and resi 92 and name CE3+CZ3+CH2", W, H),
    "co": proj_anchor("prot and chain A and resi 92 and name O", W, H),
    "ne1": proj_anchor("prot and chain A and resi 92 and name NE1", W, H),
}}
cmd.ray(W, H)
cmd.png("{_win_to_wsl(png_trp92)}", dpi=300)

# 4) Collapsed C1 Outlier Seed 10335106 3D Density Surface (Negative Control)
cmd.reinitialize()
studio_setup()
cmd.load("{_win_to_wsl(mrc_106)}", "map_fail")
cmd.isosurface("surf_fail", "map_fail", 2.5)
cmd.color("c_coral", "surf_fail")
cmd.set("transparency", 0.0, "surf_fail")
cmd.set_view({tuple(view_106)})
cmd.ray(800, 800)
cmd.png("{_win_to_wsl(png_106)}", dpi=300)

with open("{_win_to_wsl(meta_json)}", "w", encoding="utf-8") as f:
    json.dump(anchors, f, indent=2)
cmd.quit()
""",
        encoding="utf-8",
    )

    subprocess.run(["wsl", "--", "/usr/bin/pymol", "-cq", _win_to_wsl(py_script)], check=True)
    return json.loads(meta_json.read_text(encoding="utf-8"))


def _lowpass_2d_gaussian(img: np.ndarray, apix: float, res_A: float) -> np.ndarray:
    """Display-only 2D Fourier Gaussian low-pass filter."""
    ny, nx = img.shape
    F = np.fft.rfft2(img - img.mean())
    ky = np.fft.fftfreq(ny, d=apix)[:, None]
    kx = np.fft.rfftfreq(nx, d=apix)[None, :]
    k2 = kx**2 + ky**2
    sigma_k = 1.0 / max(res_A, 1e-6)
    filt = np.exp(-0.5 * k2 / (sigma_k**2))
    return np.fft.irfft2(F * filt, s=(ny, nx)).astype(np.float32)


def _ctf_wiener_bandpass_2d(
    img: np.ndarray, apix: float, dfu: float, dfv: float, ang_deg: float, res_lp_A: float = 28.0
) -> np.ndarray:
    """Display-only 2D CTF phase-restored low-pass filter using public acquisition CTF parameters."""
    ny, nx = img.shape
    v = 300.0e3
    lam = 12.2643 / math.sqrt(v + 0.97845e-6 * v * v)
    ky = np.fft.fftfreq(ny, d=apix)[:, None]
    kx = np.fft.rfftfreq(nx, d=apix)[None, :]
    s2 = kx**2 + ky**2
    k = np.sqrt(s2)
    ang = np.arctan2(ky, kx) - math.radians(ang_deg)
    df = 0.5 * (dfu + dfv + (dfu - dfv) * np.cos(2.0 * ang))
    cs_A = 0.01 * 1e7
    ac = 0.10
    chi = math.pi * lam * df * s2 - 0.5 * math.pi * cs_A * (lam**3) * (s2**2)
    ctf = -(math.sqrt(1.0 - ac**2) * np.sin(chi) + ac * np.cos(chi))
    bp = np.exp(-0.5 * (k / (1.0 / res_lp_A)) ** 2) * (1.0 - np.exp(-0.5 * (k / (1.0 / 105.0)) ** 4))
    F = np.fft.rfft2(img - img.mean())
    return np.fft.irfft2(F * (-ctf / (ctf**2 + 0.18)) * bp, s=(ny, nx)).astype(np.float32)


def _load_micrograph_and_particles(apix: float = 1.072) -> dict:
    """Load dense authentic stack_0266 raw micrograph crop (560x400 px = 60.0x42.9 nm, 13 picked particles)
    and 6 diverse off-center raw 128x128 particles with their blind Stage-0 shifts and acquisition CTFs."""
    mic_label = "stack_0266"
    mic_npy = OUT_TMP / "raw_micrograph_0266_1p072A.npy"
    coords_json = OUT_TMP / "stack_0266_coords.json"
    if not (mic_npy.is_file() and coords_json.is_file()):
        mic_label = "stack_0002"
        mic_npy = OUT_TMP / "raw_micrograph_0002_1p072A.npy"
        coords_json = OUT_TMP / "stack_0002_coords.json"

    mic_crop = None
    picked_in_crop = []
    if mic_npy.is_file() and coords_json.is_file():
        mic = np.load(mic_npy)
        coords = json.loads(coords_json.read_text(encoding="utf-8"))
        row_stds = np.std(mic, axis=1)
        valid_ys = np.nonzero(row_stds > 1e-6)[0]
        H, W = mic.shape
        win_w, win_h = 560, 400
        if len(valid_ys) >= win_h:
            vy0, vy1 = int(valid_ys.min()), int(valid_ys.max()) + 1
            bar_w = int(math.ceil(200.0 / apix)) + 36  # ~223 px scale-bar box width + clearance
            bar_h = 68                                 # scale-bar box height + clearance
            r_circ = 26.0 / apix + 8.0                 # ~32.3 px circle radius + buffer
            best_score = -1e9
            best_xy = (W // 3, vy0 + (vy1 - vy0 - win_h) // 2)
            for x0 in range(40, W - win_w - 40, 12):
                for y0 in range(vy0 + 4, max(vy0 + 5, vy1 - win_h - 4), 10):
                    pts_in = [
                        (cx - x0, cy - y0)
                        for cx, cy, *_ in coords
                        if (x0 + 28) <= cx <= (x0 + win_w - 28) and (y0 + 28) <= cy <= (y0 + win_h - 28)
                    ]
                    cnt = len(pts_in)
                    if cnt < 7:
                        continue
                    # Count how many particles trespass into bottom-left 20 nm scale-bar reserve zone
                    n_occl_bl = sum(
                        1 for px_l, py_l in pts_in
                        if px_l < (bar_w + r_circ) and py_l > (win_h - bar_h - r_circ)
                    )
                    # Prefer 8-13 well-spread particles with ZERO occlusion in the bottom-left scale-bar corner!
                    score = min(cnt, 12) * 10.0 - n_occl_bl * 500.0
                    if score > best_score:
                        best_score = score
                        best_xy = (x0, y0)
            x0, y0 = best_xy
            mic_crop = mic[y0 : y0 + win_h, x0 : x0 + win_w].copy()
            for cx, cy, ox, oy, _ in coords:
                if (x0 + 28) <= cx <= (x0 + win_w - 28) and (y0 + 28) <= cy <= (y0 + win_h - 28):
                    picked_in_crop.append((cx - x0, cy - y0, ox, oy))

    sel6_json = OUT_TMP / "selected_6_particles.json"
    top6 = []
    if sel6_json.is_file():
        sel6 = json.loads(sel6_json.read_text(encoding="utf-8"))
        data_base = DATA_ROOT / "empiar_10335_blind" / "data"
        for item in sel6[:6]:
            sl_s, rel_p = item["img_name"].split("@", 1)
            with mrcfile.open(str(data_base / rel_p), permissive=True) as m:
                arr = np.asarray(m.data, dtype=np.float32)
                patch = (arr[int(sl_s) - 1] if arr.ndim == 3 else arr).copy()
            lp_patch = _ctf_wiener_bandpass_2d(
                patch, apix, float(item["dfu"]), float(item["dfv"]), float(item["ang"]), res_lp_A=28.0
            )
            top6.append((float(item["r_s0"]), float(item["s0_sx"]), float(item["s0_sy"]), patch, lp_patch))
    return {"mic_label": mic_label, "mic_crop": mic_crop, "picked_in_crop": picked_in_crop, "particles_6": top6}


def _extract_stage0_tile(mosaic_png: pathlib.Path) -> np.ndarray:
    img = mpimg.imread(str(mosaic_png))
    gray = img[..., :3].mean(axis=-1) if img.ndim == 3 else img
    ys, xs = np.nonzero(gray < 0.96)
    if len(ys) == 0:
        return gray
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0 = int(xs.min())
    side = y1 - y0
    tile = gray[y0 : y0 + side, x0 : min(gray.shape[1], x0 + side)]
    return tile[3:-3, 3:-3] if tile.shape[0] > 16 else tile


def _draw_callout(ax, xy_data, xy_text, text, color, *, ha="center", va="center", fs: float = 7.5):
    ax.annotate(
        text,
        xy=xy_data,
        xytext=xy_text,
        textcoords="axes fraction",
        xycoords="data",
        ha=ha,
        va=va,
        fontsize=fs,
        fontweight="bold",
        color=color,
        bbox=dict(boxstyle="round,pad=0.23", fc="#FFFFFF", ec=color, lw=1.05, alpha=0.96),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.05, shrinkA=2, shrinkB=4, mutation_scale=8.5),
        zorder=12,
    )


def _draw_scalebar(ax, img_shape, px_per_unit: float, target_val: float, unit_str: str, x_frac: float = 0.06, y_frac: float = 0.952, color: str = C_TEXT):
    H, W = img_shape[:2]
    bar_px = target_val * px_per_unit
    x0 = x_frac * W
    y0 = y_frac * H
    ax.plot([x0, x0 + bar_px], [y0, y0], color=color, lw=2.6, solid_capstyle="butt", zorder=15)
    ax.text(
        x0 + 0.5 * bar_px, y0 - 0.022 * H, f"{int(target_val)} {unit_str}",
        ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=color, zorder=15,
    )
