"""Unit tests for strict Blender profile & mask JSON schema validation."""

from __future__ import annotations

import ast
import tempfile
import unittest
from pathlib import Path

from pattern_projector.blender_io import (
    SchemaValidationError,
    build_mask_bundle,
    generate_blender_script,
    load_json_strict,
    profile_geometry_summary,
    validate_mask_bundle,
    validate_profile,
)
from pattern_projector.masks import generate_masks

EXAMPLE_PROFILE = Path(__file__).resolve().parent.parent / "examples" / "daw_9pad_profile.json"


class TestProfileValidation(unittest.TestCase):
    def test_example_profile_valid_and_summary(self) -> None:
        raw = load_json_strict(EXAMPLE_PROFILE)
        validated = validate_profile(raw)
        self.assertEqual(validated["name"], "DAW-9Pad-Synthetic")
        self.assertEqual(len(validated["nodes"]), 9)
        summary = profile_geometry_summary(validated)
        self.assertAlmostEqual(summary["span_m"][0], 0.20, places=6)
        self.assertAlmostEqual(summary["span_m"][1], 0.20, places=6)
        self.assertAlmostEqual(summary["min_pairwise_distance_m"], 0.10, places=6)

    def test_bad_profiles_rejected(self) -> None:
        bad_cases = [
            "not-an-object",
            {},
            {"name": "", "nodes": [{"id": "A", "x": 0, "y": 0, "z": 0}]},
            {"name": "ok", "units": "miles", "nodes": [{"id": "A", "x": 0, "y": 0, "z": 0}]},
            {"name": "ok", "nodes": []},
            {"name": "ok", "nodes": [{"id": "A", "x": 0, "y": 0, "z": 0}, {"id": "A", "x": 1, "y": 0, "z": 0}]},
            {"name": "ok", "nodes": [{"id": "bad id!", "x": 0, "y": 0, "z": 0}]},
            {"name": "ok", "nodes": [{"id": "A", "x": True, "y": 0, "z": 0}]},
            {"name": "ok", "nodes": [{"id": "A", "x": float("nan"), "y": 0, "z": 0}]},
            {"name": "ok", "nodes": [{"id": "A", "x": 0, "y": 0}]},
            {"name": "ok", "nodes": [{"id": "A", "x": 1e9, "y": 0, "z": 0}]},
            {"name": "ok", "nodes": [{"id": "A", "x": 0, "y": 0, "z": 0, "role": "laser"}]},
        ]
        for case in bad_cases:
            with self.assertRaises(SchemaValidationError, msg=f"Should reject {case!r}"):
                validate_profile(case)


class TestMaskBundleValidation(unittest.TestCase):
    def test_valid_roundtrip_bundle(self) -> None:
        masks = generate_masks("hadamard", num_receivers=4, num_masks=4, normalized=True)
        bundle = build_mask_bundle(masks, profile_name="Test", method="hadamard")
        checked = validate_mask_bundle(bundle, max_offdiag_tol=1e-12)
        self.assertEqual((checked["K"], checked["M"]), (4, 4))

    def test_bad_mask_bundles_rejected(self) -> None:
        bad_bundles = [
            [],
            {"K": True, "M": 1, "masks": [[1.0]]},
            {"K": 2, "M": 3, "masks": [[1, 0], [0, 1], [1, 1]]},  # rank violation M > K
            {"K": 2, "M": 2, "masks": [[1, 0]]},  # wrong row count
            {"K": 2, "M": 2, "masks": [[1, 0], [0, 1, 2]]},  # ragged row
            {"K": 2, "M": 2, "masks": [[1, float("inf")], [0, 1]]},
            {"K": 2, "M": 2, "masks": [[True, 0], [0, 1]]},
            {"K": 2, "M": 2, "masks": [[1, 0], [0, 1]], "method": "magic"},
            {"K": 2, "M": 2, "masks": [[1, 0], [0, 1]], "normalized": "yes"},
        ]
        for case in bad_bundles:
            with self.assertRaises(SchemaValidationError, msg=f"Should reject {case!r}"):
                validate_mask_bundle(case)

    def test_crosstalk_tolerance_gate(self) -> None:
        correlated = {"K": 2, "M": 2, "masks": [[1.0, 0.0], [0.8, 0.6]]}
        with self.assertRaises(SchemaValidationError):
            validate_mask_bundle(correlated, max_offdiag_tol=0.1)

    def test_strict_loader_rejects_nan_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "nan.json"
            p.write_text('{"x": NaN}', encoding="utf-8")
            with self.assertRaises(SchemaValidationError):
                load_json_strict(p)

    def test_generated_blender_script_parses_cleanly(self) -> None:
        code = generate_blender_script(
            profile_path="examples/daw_9pad_profile.json",
            masks_out="masks.json",
            num_receivers=8,
            num_masks=6,
            seed=7,
        )
        tree = ast.parse(code)
        self.assertIsInstance(tree, ast.Module)
        self.assertIn("_mgs2", code)
        self.assertIn("parse_constant=_reject_nan", code)
        self.assertNotIn("subprocess", code)


if __name__ == "__main__":
    unittest.main()
