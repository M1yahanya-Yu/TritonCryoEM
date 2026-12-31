"""Download/verify EMPIAR-10335 stacks and pack sanitized uncentered blind inputs.

Reads ONLY `_rlnImageName` slice indices and microscope optics/CTF columns from
`run_data.star` (never `_rlnOrigin*` or `_rlnAngle*`), verifies all 406 files
against `pf10335_sha256.txt`, and writes `spectra.npy`, `ctf.npy`, `half_ids.npy`,
and `preprocessing.json` into `--blind-dir`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from benchmarks.cryoem import pf10335_inputs as pf
from triton_cryoem.relion_bridge import read_star, wavelength_A


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def blind_particle_table(source: Path, files: dict[str, str]) -> tuple[dict, np.ndarray, np.ndarray]:
    """Parse whitelisted optics and stack slice indices without reading origins or Euler angles."""
    loops = [
        loop
        for block in read_star(source / "run_data.star")
        for loop in block.loops
        if "_rlnImageName" in loop.columns
    ]
    if len(loops) != 1 or len(loops[0].rows) != pf.N:
        raise ValueError(f"Expected a single {pf.N}-particle loop in run_data.star")
    rows = loops[0].rows

    groups: dict[str, list[tuple[int, int]]] = {}
    for i, row in enumerate(rows):
        number, rel_path = row["_rlnImageName"].split("@", 1)
        if rel_path not in files or not rel_path.endswith(".mrcs") or int(number) < 1:
            raise ValueError(f"Invalid stack reference at row {i}")
        groups.setdefault(rel_path, []).append((i, int(number) - 1))
    if set(groups) != files.keys() - {"run_data.star"}:
        raise ValueError("Stack list does not match EMPIAR-10335 manifest")

    allowed = {
        "DetectorPixelSize",
        "Magnification",
        "Voltage",
        "SphericalAberration",
        "DefocusU",
        "DefocusV",
        "DefocusAngle",
        "AmplitudeContrast",
        "PhaseShift",
        "BeamTiltX",
        "BeamTiltY",
    }

    def field(name: str) -> np.ndarray:
        if name not in allowed:
            raise PermissionError(f"Column _rln{name} is outside the blind optics whitelist")
        return np.array([float(r["_rln" + name]) for r in rows], dtype=np.float64)

    if not np.allclose(field("DetectorPixelSize") * 1e4 / field("Magnification"), pf.STAR_PIXEL):
        raise ValueError("Unexpected STAR pixel size")

    scale = pf.PIXEL / pf.STAR_PIXEL
    wavelength = wavelength_A(field("Voltage"))
    cs = field("SphericalAberration")
    ctf = np.column_stack((
        field("DefocusU") * scale**2,
        field("DefocusV") * scale**2,
        np.deg2rad(field("DefocusAngle")),
        wavelength,
        cs * 1e7 * scale**4,
        field("AmplitudeContrast"),
        np.full(pf.N, pf.PIXEL),
        np.zeros(pf.N),
        np.deg2rad(field("PhaseShift")),
    )).astype(np.float32)
    beam = np.column_stack((field("BeamTiltX"), field("BeamTiltY"), cs, wavelength)).astype(np.float32)
    if not (np.isfinite(ctf).all() and np.isfinite(beam).all()):
        raise ValueError("Nonfinite acquisition parameters")
    return groups, ctf, beam


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blind-dir", required=True, type=Path, help="Output directory for blind tensors")
    ap.add_argument("--source", required=True, type=Path, help="EMPIAR-10335 data/ directory (or download destination)")
    ap.add_argument("--download", action="store_true", help="Fetch missing stacks from EBI/PDBj into --source")
    ap.add_argument("--check-only", action="store_true", help="Verify SHA-256 manifest and STAR optics only")
    ap.add_argument("--device", choices=("cpu", "cuda"), default=None, help="Device for FFT packing")
    args = ap.parse_args(argv)

    blind_dir = args.blind_dir.expanduser().resolve()
    source = args.source.expanduser().resolve()
    if not args.check_only and blind_dir.exists():
        ap.error(f"Choose a fresh --blind-dir (already exists: {blind_dir})")

    files = pf.hashes()
    pf.acquire(source, files, args.download)
    groups, ctf, beam = blind_particle_table(source, files)
    print(f"Verified {pf.N:,} particles across {len(groups)} stacks (zero origins/angles read)", flush=True)
    if args.check_only:
        return 0

    torch.set_num_threads(4)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    obs = pf.spectra(source, groups, beam, device)
    h_ids = pf.half_ids(len(obs))

    blind_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=blind_dir.parent) as tmp_s:
        tmp = Path(tmp_s) / "blind_pack"
        tmp.mkdir()
        np.save(tmp / "spectra.npy", obs)
        np.save(tmp / "ctf.npy", ctf)
        np.save(tmp / "half_ids.npy", h_ids)
        meta = {
            "N": int(len(obs)),
            "D": int(pf.D),
            "pixel_A": float(pf.PIXEL),
            "CTF_original_pixel_A": float(pf.STAR_PIXEL),
            "ctf_coordinate_reparameterization": {
                "defocus_factor": float((pf.PIXEL / pf.STAR_PIXEL) ** 2),
                "Cs_factor": float((pf.PIXEL / pf.STAR_PIXEL) ** 4),
                "note": "Exact phase-preserving coordinate change from 1.08 to 1.072 A/px.",
            },
            "normalization": "negative contrast; subtract outer radius >52 px mean; divide outer std; rfft2(ifftshift)/128; beam-tilt phase; zero DC",
            "halfsplit_seed": int(pf.HALF_SEED),
            "half_counts": [int((h_ids == 0).sum()), int((h_ids == 1).sum())],
            "metadata_whitelist": [
                "_rlnImageName", "_rlnDetectorPixelSize", "_rlnMagnification",
                "_rlnVoltage", "_rlnSphericalAberration", "_rlnDefocusU", "_rlnDefocusV",
                "_rlnDefocusAngle", "_rlnAmplitudeContrast", "_rlnPhaseShift",
                "_rlnBeamTiltX", "_rlnBeamTiltY",
            ],
            "poses_or_shifts_in_tensor_inputs": False,
            "spectra_sha256": _sha256_file(tmp / "spectra.npy"),
            "ctf_sha256": _sha256_file(tmp / "ctf.npy"),
        }
        (tmp / "preprocessing.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        tmp.rename(blind_dir)

    print(
        f"Packed {len(obs):,} uncentered particles into {blind_dir} "
        f"(half-sets {meta['half_counts'][0]} + {meta['half_counts'][1]}, poses_or_shifts=False)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
