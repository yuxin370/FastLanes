#!/usr/bin/env python3
"""Report actual release v1 geometry bytes from the partition containers."""
import argparse
import json
from pathlib import Path

from fastlens.format import parse_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()
    manifest = parse_manifest(args.manifest)
    geometry = sum(s["geometry_file_size"] for s in manifest["shards"])
    core = args.manifest.stat().st_size + sum(s["fls_file_size"] for s in manifest["shards"])
    result = dict(manifest=str(args.manifest.resolve()), image_count=manifest["image_count"],
                  partition_count=manifest["shard_count"], geometry_bytes=geometry,
                  core_storage_bytes=core, geometry_fraction=geometry/core)
    if args.output_json:
        args.output_json.write_text(json.dumps(result, indent=2) + "\n")
    print("RESULT_JSON " + json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
