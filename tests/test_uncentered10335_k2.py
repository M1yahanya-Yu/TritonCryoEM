"""Deterministic CPU unit tests for Two-Start (K=2) zero-threshold Pass-2 selection
and uncentered EMPIAR-10335 20-seed batch runner invariants."""
from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

import torch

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
