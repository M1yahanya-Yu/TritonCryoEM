"""Deterministic CPU unit tests for Two-Start (K=2) zero-threshold Pass-2 selection,
optics-only blind STAR packer, and uncentered EMPIAR-10335 20-seed batch runner invariants."""
from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

import torch

from benchmarks.cryoem import pf10335_inputs as pf
from benchmarks.cryoem.uncentered10335 import pack_blind
from benchmarks.cryoem.uncentered10335 import phase2_c1_autosym as p2c1
from benchmarks.cryoem.uncentered10335 import run_20seed_k1_k2 as runner


class TestTwoStartReuseProtocol(unittest.TestCase):
    def test_01_protocol_fingerprint_and_disjoint_seed_pairing(self) -> None:
        fp = runner._verify_frozen_code(require_pdb=False)
        self.assertEqual(len(fp), 16)
        seeds_a = list(runner.SEEDS_20)
        self.assertEqual(len(seeds_a), 20)
        pairs = [runner.pair_pilot_seeds(s) for s in seeds_a]
        set_a = {a for a, _ in pairs}
        set_b = {b for _, b in pairs}
        self.assertTrue(set_a.isdisjoint(set_b))
        self.assertEqual(min(set_b), 10336101)
        self.assertEqual(max(set_b), 10336120)

    def test_02_shell_6a_physical_derivation_and_zero_high_freq_leakage(self) -> None:
        self.assertEqual(runner.SHELL_6A, 23)
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "c1_trajectory.json"
            fsc0 = [0.9] * 65
            fsc1 = [0.85] * 65
            fsc1[23] = 0.6125
            for hi in range(24, 65):
                fsc1[hi] = float("nan")
            payload = [
                {"pass_index": 0, "symmetry": "C1", "unmasked_fsc": fsc0},
                {"pass_index": 1, "symmetry": "C1", "unmasked_fsc": fsc1},
            ]
            p.write_text(json.dumps(payload), encoding="utf-8")
            self.assertAlmostEqual(runner.extract_c1_pass2_fsc_6a(p), 0.6125, places=12)

    def test_03_arm_cache_isolation(self) -> None:
        fp = runner._verify_frozen_code(require_pdb=False)
        dummy_a = pathlib.Path("pilot_a_panel")
        k1_row = {
            "seed": 10335101,
            "protocol_fingerprint": fp,
            "mass_kda": 52.0,
            "arm": runner.K1_ARM,
            "status": "completed",
        }
        k2_fail_row = {
            "seed": 10335101,
            "protocol_fingerprint": fp,
            "mass_kda": 52.0,
            "arm": runner.K2_ARM,
            "status": "failed",
            "pilot_a_dir": str(dummy_a),
        }
        with self.assertRaises(RuntimeError):
            runner.validate_cached_row(k1_row, 10335101, fp, dummy_a)
        with self.assertRaises(RuntimeError):
            runner.validate_cached_row(k2_fail_row, 10335101, fp, None)
        runner.validate_cached_row(k2_fail_row, 10335101, fp, dummy_a)

    def test_04_tie_breaking_and_pass2_pause_state_roundtrip(self) -> None:
        self.assertEqual(runner.choose_pilot_by_fsc_6a(0.5800, 0.5800), "A")
        self.assertEqual(runner.choose_pilot_by_fsc_6a(0.4120, 0.5930), "B")
        gen = torch.Generator().manual_seed(20261231)
        m0 = torch.complex(torch.randn((8, 8, 5), generator=gen), torch.randn((8, 8, 5), generator=gen))
        with tempfile.TemporaryDirectory() as td:
            st_path = pathlib.Path(td) / "c1_pass2_state.pt"
            torch.save({"maps_c1": [m0], "c1_pass12_sec": 247.5}, st_path)
            loaded = torch.load(st_path, map_location="cpu", weights_only=False)
            self.assertTrue(torch.equal(loaded["maps_c1"][0], m0))
        self.assertTrue(callable(p2c1.run_fallback))

    def test_05_blind_star_packer_ignores_poisoned_origins_and_angles(self) -> None:
        files = {"run_data.star": "0" * 64, "Polish/job043/Micrographs/stack_0001_shiny.mrcs": "1" * 64}
        star_lines = [
            "data_\n",
            "loop_\n",
            "_rlnImageName #1\n",
            "_rlnDetectorPixelSize #2\n",
            "_rlnMagnification #3\n",
            "_rlnVoltage #4\n",
            "_rlnSphericalAberration #5\n",
            "_rlnDefocusU #6\n",
            "_rlnDefocusV #7\n",
            "_rlnDefocusAngle #8\n",
            "_rlnAmplitudeContrast #9\n",
            "_rlnPhaseShift #10\n",
            "_rlnBeamTiltX #11\n",
            "_rlnBeamTiltY #12\n",
            "_rlnOriginX #13\n",
            "_rlnOriginY #14\n",
            "_rlnAngleRot #15\n",
            "1@Polish/job043/Micrographs/stack_0001_shiny.mrcs 5.4 50000.0 300.0 2.7 12000.0 12500.0 15.0 0.07 0.0 0.1 -0.2 FORBIDDEN FORBIDDEN FORBIDDEN\n",
            "2@Polish/job043/Micrographs/stack_0001_shiny.mrcs 5.4 50000.0 300.0 2.7 14000.0 14200.0 20.0 0.07 0.0 0.1 -0.2 FORBIDDEN FORBIDDEN FORBIDDEN\n",
        ]
        with tempfile.TemporaryDirectory() as td:
            src = pathlib.Path(td)
            (src / "run_data.star").write_text("".join(star_lines), encoding="utf-8")
            with patch.object(pf, "N", 2):
                groups, ctf, beam = pack_blind.blind_particle_table(src, files)
            self.assertEqual(ctf.shape, (2, 9))
            self.assertEqual(beam.shape, (2, 4))
            self.assertEqual(len(groups["Polish/job043/Micrographs/stack_0001_shiny.mrcs"]), 2)
            env = runner._child_env(src / "panel")
            self.assertTrue((src / "panel" / "_triton_cache").is_dir() or "TRITON_CACHE_DIR" in env)


if __name__ == "__main__":
    unittest.main(verbosity=2)
