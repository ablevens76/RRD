"""Unit tests for deterministic simulator and CLI subcommands."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from pattern_projector.simulator import load_scores_csv, run_simulation, write_scores_csv

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestSimulator(unittest.TestCase):
    def test_deterministic_reproducibility_and_high_auc(self) -> None:
        a = run_simulation(method="hadamard", num_receivers=8, num_masks=8, steps=180, noise_std=0.05, seed=7)
        b = run_simulation(method="hadamard", num_receivers=8, num_masks=8, steps=180, noise_std=0.05, seed=7)
        self.assertEqual(len(a.rows), 180 * 8)
        self.assertEqual(a.hits, b.hits)
        self.assertIsNotNone(a.mean_auc)
        assert a.mean_auc is not None
        self.assertGreater(a.mean_auc, 0.99)

    def test_csv_roundtrip_and_bad_csv_rejected(self) -> None:
        sim = run_simulation(method="mgs2", num_receivers=4, num_masks=4, steps=30, seed=3)
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "sim.csv"
            write_scores_csv(sim.rows, csv_path)
            loaded = load_scores_csv(csv_path)
            self.assertEqual(len(loaded), len(sim.rows))

            bad_csv = Path(td) / "bad.csv"
            bad_csv.write_text("a,b\n1,2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_scores_csv(bad_csv)

    def test_steps_bounded(self) -> None:
        with self.assertRaises(ValueError):
            run_simulation(steps=0)
        with self.assertRaises(ValueError):
            run_simulation(steps=1_000_000)


class TestCLI(unittest.TestCase):
    def _run(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", "pattern_projector", *args],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )

    def test_all_cli_subcommands_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)

            r_masks = self._run(
                "masks", "--method", "hadamard", "--k", "8",
                "--out-json", str(out / "masks.json"),
                "--out-svg", str(out / "gram.svg"),
            )
            self.assertEqual(r_masks.returncode, 0, r_masks.stderr)
            self.assertTrue(json.loads(r_masks.stdout)["is_orthonormal"])
            self.assertTrue((out / "gram.svg").is_file())

            r_safe = self._run(
                "safety", "--n", "16", "--vpp", "20", "--distance", "0.5",
                "--duty", "0.25", "--coherent",
                "--out-svg", str(out / "spl.svg"),
            )
            self.assertEqual(r_safe.returncode, 0, r_safe.stderr)
            safe_obj = json.loads(r_safe.stdout)
            self.assertIn(safe_obj["interlock_level"], ("OK", "CAUTION", "WARNING", "CRITICAL", "LOCKOUT"))

            r_sim = self._run(
                "simulate", "--k", "4", "--m", "4", "--steps", "80",
                "--out-csv", str(out / "sim.csv"),
            )
            self.assertEqual(r_sim.returncode, 0, r_sim.stderr)
            self.assertTrue((out / "sim.csv").is_file())

            r_eval = self._run("evaluate", "--csv", str(out / "sim.csv"))
            self.assertEqual(r_eval.returncode, 0, r_eval.stderr)
            self.assertGreater(json.loads(r_eval.stdout)["mean_auc"], 0.9)

            r_par = self._run("parity", "--k", "8", "--m", "8")
            self.assertEqual(r_par.returncode, 0, r_par.stderr)
            self.assertTrue(json.loads(r_par.stdout)["all_passed"])

            r_bl = self._run(
                "blender",
                "--profile", str(REPO_ROOT / "examples" / "daw_9pad_profile.json"),
                "--masks-json", str(out / "masks.json"),
                "--out-script", str(out / "roundtrip.py"),
            )
            self.assertEqual(r_bl.returncode, 0, r_bl.stderr)
            self.assertTrue((out / "roundtrip.py").is_file())

            r_rep = self._run(
                "report",
                "--csv", str(out / "sim.csv"),
                "--profile", str(REPO_ROOT / "examples" / "daw_9pad_profile.json"),
                "--out", str(out / "report.html"),
            )
            self.assertEqual(r_rep.returncode, 0, r_rep.stderr)
            rep_html = (out / "report.html").read_text(encoding="utf-8")
            self.assertIn("default-src 'none'", rep_html)


if __name__ == "__main__":
    unittest.main()
