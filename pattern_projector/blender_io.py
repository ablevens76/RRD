"""Strict JSON schema validator and Blender 3.x/4.x roundtrip generator.

Works 100% offline with zero third-party dependencies (no `bpy` or `jsonschema` required).
Rejects NaN/Infinity tokens, boolean masquerading as numbers, duplicate node IDs,
ragged/mismatched mask matrices, rank violations, and oversized files.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from ._linalg import as_finite_float, validate_matrix
from .masks import MAX_MASK_ORDER, analyze_masks

MAX_JSON_BYTES = 10 * 1024 * 1024  # 10 MB safety ceiling
MAX_NODES = 1024
MAX_COORD_ABS = 1e6
VALID_UNITS = {"mm": 0.001, "cm": 0.01, "m": 1.0}
VALID_METHODS = {"hadamard", "mgs2", "gram_schmidt", "custom"}
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._\-]{1,64}$")


class SchemaValidationError(ValueError):
    """Raised when a profile or mask bundle violates the PPBB v1.0 JSON schema."""


def _reject_non_standard_json_constant(token: str) -> None:
    raise SchemaValidationError(f"Non-standard JSON numeric constant rejected: {token!r}")


def load_json_strict(path: Union[str, Path], max_bytes: int = MAX_JSON_BYTES) -> Any:
    """Safely load UTF-8 JSON rejecting NaN/Infinity tokens and oversized files."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"JSON file not found: {p}")
    size = p.stat().st_size
    if size > max_bytes:
        raise SchemaValidationError(f"JSON file exceeds safety limit ({size} > {max_bytes} bytes): {p}")
    raw = p.read_text(encoding="utf-8")
    try:
        return json.loads(raw, parse_constant=_reject_non_standard_json_constant)
    except json.JSONDecodeError as exc:
        raise SchemaValidationError(f"Malformed JSON in {p}: {exc}") from exc


def dump_json_strict(obj: Any, path: Union[str, Path]) -> Path:
    """Write deterministic UTF-8 JSON with allow_nan=False, creating parent dirs safely."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, allow_nan=False) + "\n"
    p.write_text(text, encoding="utf-8")
    return p


def _require_non_bool_int(value: Any, name: str, min_val: int = 1, max_val: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SchemaValidationError(f"{name} must be an integer (not bool), got {type(value).__name__}")
    if value < min_val:
        raise SchemaValidationError(f"{name} must be >= {min_val}, got {value}")
    if max_val is not None and value > max_val:
        raise SchemaValidationError(f"{name} must be <= {max_val}, got {value}")
    return value


def validate_profile(data: Any) -> Dict[str, Any]:
    """Validate a spatial transducer/receiver node profile dictionary."""
    if not isinstance(data, Mapping):
        raise SchemaValidationError(f"Profile must be a JSON object, got {type(data).__name__}")

    name = data.get("name")
    if not isinstance(name, str) or not name.strip():
        raise SchemaValidationError("Profile 'name' must be a non-empty string")
    if len(name) > 128:
        raise SchemaValidationError(f"Profile 'name' exceeds 128 chars ({len(name)})")

    units = data.get("units", "cm")
    if not isinstance(units, str) or units not in VALID_UNITS:
        raise SchemaValidationError(f"Profile 'units' must be one of {sorted(VALID_UNITS)}, got {units!r}")

    schema_version = data.get("schema_version", "1.0")
    if not isinstance(schema_version, str) or not schema_version.strip():
        raise SchemaValidationError("Profile 'schema_version' must be a non-empty string")

    description = data.get("description", "")
    if not isinstance(description, str) or len(description) > 1000:
        raise SchemaValidationError("Profile 'description' must be a string <= 1000 chars")

    nodes = data.get("nodes")
    if not isinstance(nodes, list) or len(nodes) == 0:
        raise SchemaValidationError("Profile 'nodes' must be a non-empty list")
    if len(nodes) > MAX_NODES:
        raise SchemaValidationError(f"Profile 'nodes' exceeds max count ({len(nodes)} > {MAX_NODES})")

    seen_ids = set()
    clean_nodes: List[Dict[str, Any]] = []
    for idx, node in enumerate(nodes):
        if not isinstance(node, Mapping):
            raise SchemaValidationError(f"nodes[{idx}] must be an object, got {type(node).__name__}")
        nid = node.get("id")
        if not isinstance(nid, str) or not _SAFE_ID_RE.match(nid):
            raise SchemaValidationError(
                f"nodes[{idx}].id must match {_SAFE_ID_RE.pattern}, got {nid!r}"
            )
        if nid in seen_ids:
            raise SchemaValidationError(f"Duplicate node id {nid!r} at nodes[{idx}]")
        seen_ids.add(nid)

        coords: Dict[str, float] = {}
        for axis in ("x", "y", "z"):
            if axis not in node:
                raise SchemaValidationError(f"nodes[{idx}] missing required coordinate {axis!r}")
            try:
                val = as_finite_float(node[axis], f"nodes[{idx}].{axis}")
            except ValueError as exc:
                raise SchemaValidationError(str(exc)) from exc
            if abs(val) > MAX_COORD_ABS:
                raise SchemaValidationError(
                    f"nodes[{idx}].{axis}={val} exceeds physical bound +/-{MAX_COORD_ABS}"
                )
            coords[axis] = val

        clean_node: Dict[str, Any] = {"id": nid, **coords}
        if "role" in node:
            role = node["role"]
            if role not in ("receiver", "transmitter", "pad", "anchor"):
                raise SchemaValidationError(
                    f"nodes[{idx}].role must be receiver/transmitter/pad/anchor, got {role!r}"
                )
            clean_node["role"] = role
        clean_nodes.append(clean_node)

    return {
        "schema_version": schema_version,
        "name": name.strip(),
        "units": units,
        "description": description,
        "nodes": clean_nodes,
    }


def validate_mask_bundle(
    data: Any,
    require_full_rank: bool = True,
    max_offdiag_tol: Optional[float] = None,
) -> Dict[str, Any]:
    """Validate a PPBB mask bundle JSON object (backward-compatible with legacy K/M/masks)."""
    if not isinstance(data, Mapping):
        raise SchemaValidationError(f"Mask bundle must be a JSON object, got {type(data).__name__}")

    k = _require_non_bool_int(data.get("K"), "K", min_val=1, max_val=MAX_MASK_ORDER)
    m = _require_non_bool_int(data.get("M"), "M", min_val=1, max_val=MAX_MASK_ORDER)
    if require_full_rank and m > k:
        raise SchemaValidationError(f"Rank violation: M ({m}) cannot exceed K ({k}) for orthonormal masks")

    raw_masks = data.get("masks")
    if not isinstance(raw_masks, list):
        raise SchemaValidationError("Mask bundle 'masks' must be a 2D list of finite numbers")
    if len(raw_masks) != m:
        raise SchemaValidationError(f"Mask row count mismatch: M={m} but len(masks)={len(raw_masks)}")

    for idx, row in enumerate(raw_masks):
        if not isinstance(row, list):
            raise SchemaValidationError(f"masks[{idx}] must be a list")
        if len(row) != k:
            raise SchemaValidationError(f"masks[{idx}] length mismatch: K={k} but got {len(row)}")

    try:
        clean_masks = validate_matrix(raw_masks, "masks")
    except ValueError as exc:
        raise SchemaValidationError(str(exc)) from exc

    profile = data.get("profile")
    if profile is not None and (not isinstance(profile, str) or len(profile) > 128):
        raise SchemaValidationError("Mask bundle 'profile' must be a string (<=128 chars) or null")

    method = data.get("method", "custom")
    if not isinstance(method, str) or method not in VALID_METHODS:
        raise SchemaValidationError(f"Mask bundle 'method' must be one of {sorted(VALID_METHODS)}, got {method!r}")

    normalized = data.get("normalized", True)
    if not isinstance(normalized, bool):
        raise SchemaValidationError("Mask bundle 'normalized' must be a boolean")

    schema_version = data.get("schema_version", "1.0")
    if not isinstance(schema_version, str) or not schema_version.strip():
        raise SchemaValidationError("Mask bundle 'schema_version' must be a non-empty string")

    metadata = data.get("metadata", {})
    if not isinstance(metadata, dict):
        raise SchemaValidationError("Mask bundle 'metadata' must be a JSON object")

    if max_offdiag_tol is not None:
        report = analyze_masks(clean_masks)
        if report.max_abs_offdiag > max_offdiag_tol:
            raise SchemaValidationError(
                f"Crosstalk check failed: max|offdiag|={report.max_abs_offdiag:.3e} > tol={max_offdiag_tol:.3e}"
            )

    return {
        "schema_version": schema_version,
        "profile": profile,
        "method": method,
        "normalized": normalized,
        "K": k,
        "M": m,
        "masks": clean_masks,
        "metadata": metadata,
    }


def build_mask_bundle(
    masks: Sequence[Sequence[float]],
    profile_name: Optional[str] = None,
    method: str = "mgs2",
    normalized: bool = True,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build and validate a canonical v1.0 mask bundle dictionary."""
    clean = validate_matrix(masks, "masks")
    bundle = {
        "schema_version": "1.0",
        "profile": profile_name,
        "method": method,
        "normalized": normalized,
        "K": len(clean[0]),
        "M": len(clean),
        "masks": clean,
        "metadata": metadata or {},
    }
    return validate_mask_bundle(bundle, require_full_rank=(len(clean) <= len(clean[0])))


def profile_geometry_summary(profile: Mapping[str, Any]) -> Dict[str, Any]:
    """Compute bounding box, centroid, and node spacing in meters without Blender."""
    validated = validate_profile(profile)
    scale = VALID_UNITS[validated["units"]]
    pts = [(n["x"] * scale, n["y"] * scale, n["z"] * scale) for n in validated["nodes"]]
    xs, ys, zs = zip(*pts)
    n = float(len(pts))
    centroid = (sum(xs) / n, sum(ys) / n, sum(zs) / n)

    min_dist = math.inf
    max_dist = 0.0
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            dx = pts[i][0] - pts[j][0]
            dy = pts[i][1] - pts[j][1]
            dz = pts[i][2] - pts[j][2]
            d = math.sqrt(dx * dx + dy * dy + dz * dz)
            min_dist = min(min_dist, d)
            max_dist = max(max_dist, d)

    return {
        "name": validated["name"],
        "node_count": len(pts),
        "units_source": validated["units"],
        "bbox_min_m": [min(xs), min(ys), min(zs)],
        "bbox_max_m": [max(xs), max(ys), max(zs)],
        "span_m": [max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)],
        "centroid_m": list(centroid),
        "min_pairwise_distance_m": 0.0 if math.isinf(min_dist) else min_dist,
        "max_pairwise_distance_m": max_dist,
    }


def generate_blender_script(
    profile_path: str = "examples/daw_9pad_profile.json",
    masks_out: str = "masks/masks.json",
    num_receivers: int = 8,
    num_masks: int = 8,
    seed: int = 42,
) -> str:
    """Emit a self-contained, syntax-checked Blender 3.x/4.x Python roundtrip script.

    Fixes legacy PPBB/blender/roundtrip.py issues: validates JSON before clearing scene,
    uses UTF-8 context managers, handles parent-less output paths, converts units cleanly,
    and uses Modified Gram-Schmidt with re-orthogonalization (MGS2) instead of CGS.
    """
    if isinstance(num_masks, bool) or not isinstance(num_masks, int) or num_masks < 1:
        raise ValueError("num_masks must be a positive int")
    if isinstance(num_receivers, bool) or not isinstance(num_receivers, int) or num_receivers < num_masks:
        raise ValueError("num_receivers must be an int >= num_masks")

    return f'''#!/usr/bin/env python3
"""Auto-generated PPBB Blender 3.x/4.x roundtrip script (schema v1.0, MGS2).

Run inside Blender's Scripting workspace or headless:
    blender --background --python roundtrip_ppbb.py
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

PROFILE_PATH = Path({profile_path!r})
MASKS_OUT = Path({masks_out!r})
NUM_RECEIVERS = {num_receivers}
NUM_MASKS = {num_masks}
SEED = {int(seed)}
UNIT_SCALE = {{"mm": 0.001, "cm": 0.01, "m": 1.0}}


def _dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


def _norm(v):
    return math.hypot(*v)


def _mgs2(vectors, tol=1e-12):
    basis = []
    for idx, v in enumerate(vectors):
        w = list(v)
        for _ in range(2):
            for u in basis:
                proj = _dot(w, u)
                w = [wi - proj * ui for wi, ui in zip(w, u)]
        n = _norm(w)
        if n <= tol:
            raise ValueError(f"Rank deficiency at vector {{idx}} (norm={{n:.3e}})")
        basis.append([wi / n for wi in w])
    return basis


def _reject_nan(tok):
    raise ValueError(f"Non-standard JSON numeric constant rejected: {{tok!r}}")


def load_profile(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_nan)
    if not isinstance(data, dict) or not data.get("name") or not isinstance(data.get("nodes"), list):
        raise ValueError("Invalid PPBB profile JSON")
    units = data.get("units", "cm")
    if units not in UNIT_SCALE:
        raise ValueError(f"Unsupported units: {{units!r}}")
    return data, UNIT_SCALE[units]


def build_scene(profile, scale):
    import bpy  # Imported lazily so script syntax can be verified outside Blender.

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.mesh.primitive_plane_add(size=2.4, enter_editmode=False, location=(0.0, 0.0, 0.0))
    plane = bpy.context.active_object
    plane.name = "PPBB_Surface"
    for node in profile["nodes"]:
        loc = (float(node["x"]) * scale, float(node["y"]) * scale, float(node["z"]) * scale)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.04, enter_editmode=False, location=loc)
        bpy.context.active_object.name = str(node["id"])


def main():
    profile, scale = load_profile(PROFILE_PATH)
    build_scene(profile, scale)
    rng = random.Random(SEED)
    raw = [[rng.gauss(0.0, 1.0) for _ in range(NUM_RECEIVERS)] for _ in range(NUM_MASKS)]
    masks = _mgs2(raw)
    bundle = {{
        "schema_version": "1.0",
        "profile": profile["name"],
        "method": "mgs2",
        "normalized": True,
        "K": NUM_RECEIVERS,
        "M": NUM_MASKS,
        "masks": masks,
        "metadata": {{"seed": SEED, "source_profile": str(PROFILE_PATH)}},
    }}
    MASKS_OUT.parent.mkdir(parents=True, exist_ok=True)
    MASKS_OUT.write_text(json.dumps(bundle, indent=2, allow_nan=False) + "\\n", encoding="utf-8")
    print(f"Wrote {{MASKS_OUT}} ({{NUM_MASKS}}x{{NUM_RECEIVERS}})")


if __name__ == "__main__":
    main()
'''
