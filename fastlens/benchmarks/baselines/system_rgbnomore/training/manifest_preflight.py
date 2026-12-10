"""Validate release v1 containers before starting a training run."""
from __future__ import annotations
import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence
from fastlens.format import parse_manifest

DATASET_KIND = "jpeg-dct-sharded"
SUPPORTED_LAYOUTS = {1: "dct-major/spatial-major-image-minor"}

class ManifestPreflightError(ValueError):
    pass

@dataclass(frozen=True)
class ManifestPreflight:
    path: Path
    version: int
    physical_layout: str
    image_count: int
    shard_count: int
    rowgroup_vectors: int
    rowgroups_per_shard: int
    payloads: tuple[dict[str, Any], ...]

    def as_dict(self) -> dict[str, Any]:
        return dict(schema_version="galp-training-manifest-preflight-v1", path=str(self.path),
                    magic="FLXMAN01", dataset_kind=DATASET_KIND, supported=True, version=1,
                    physical_layout=self.physical_layout, image_count=self.image_count,
                    shard_count=self.shard_count, rowgroup_vectors=self.rowgroup_vectors,
                    rowgroups_per_shard=self.rowgroups_per_shard,
                    payload_file_count=len(self.payloads),
                    declared_payload_bytes=sum(p["expected_size"] for p in self.payloads),
                    fingerprinted_payload_bytes=sum(p["expected_size"] for p in self.payloads))

    def fingerprint_inputs(self) -> list[dict[str, Any]]:
        return list(self.payloads)


def preflight_manifest(manifest_path: Path, *, expected_manifest_version: int | None = None,
                       expected_physical_layout: str | None = None,
                       expected_image_count: int | None = None) -> ManifestPreflight:
    try:
        m = parse_manifest(manifest_path)
    except (ValueError, OSError) as error:
        raise ManifestPreflightError(str(error)) from error
    for label, actual, expected in (
        ("version", 1, expected_manifest_version),
        ("physical layout", m["physical_layout"], expected_physical_layout),
        ("image count", m["image_count"], expected_image_count),
    ):
        if expected is not None and actual != expected:
            raise ManifestPreflightError(f"FASTLENS {label} mismatch: expected {expected!r}, got {actual!r}")
    payloads = tuple(dict(kind="container", shard_id=s["shard_id"], path=Path(s["fls_path"]),
                          relative_path=s["fls_file_name"], expected_size=s["fls_file_size"])
                     for s in m["shards"])
    return ManifestPreflight(Path(m["path"]), 1, m["physical_layout"], m["image_count"], m["shard_count"],
                             m["rowgroup_vectors"], m["rowgroups_per_shard"], payloads)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--expected-manifest-version", type=int, choices=tuple(sorted(SUPPORTED_LAYOUTS)))
    parser.add_argument(
        "--expected-physical-layout",
        choices=tuple(SUPPORTED_LAYOUTS[version] for version in sorted(SUPPORTED_LAYOUTS)),
    )
    parser.add_argument("--expected-image-count", type=int)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    result = preflight_manifest(
        args.manifest,
        expected_manifest_version=args.expected_manifest_version,
        expected_physical_layout=args.expected_physical_layout,
        expected_image_count=args.expected_image_count,
    )
    print(json.dumps(result.as_dict(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
