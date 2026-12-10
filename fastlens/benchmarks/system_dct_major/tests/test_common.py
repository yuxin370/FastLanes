from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path


BENCHMARK_ROOT = Path(__file__).resolve().parents[1]

from fastlens.benchmarks.system_dct_major.common import (  # noqa: E402
    SAMPLE_MANIFEST_SCHEMA,
    chunked,
    collect_sequential_samples,
    load_sample_manifest,
    manifest_snapshot,
    parse_manifest,
    resolve_coefficient_selection,
    sample_trace,
    write_sample_manifest,
)


class CommonTest(unittest.TestCase):
    def test_coefficient_specs_cover_all_prefix_list_and_deterministic_random(self) -> None:
        all_coefficients = resolve_coefficient_selection("all")
        self.assertEqual(all_coefficients["coefficient_count"], 64)
        self.assertEqual(all_coefficients["resolved_natural_indices"][:8], [0, 1, 8, 16, 9, 2, 3, 10])

        for count in (1, 16, 32, 64):
            prefix = resolve_coefficient_selection(f"first:{count}")
            self.assertEqual(prefix["coefficient_selection_kind"], "prefix")
            self.assertEqual(prefix["resolved_zigzag_column_indices"], list(range(count)))

        listed = resolve_coefficient_selection("list:5,0,2")
        self.assertEqual(listed["resolved_zigzag_column_indices"], [5, 0, 2])
        self.assertEqual(listed["resolved_natural_indices"], [2, 0, 8])

        random_a = resolve_coefficient_selection("random:32:11997733")
        random_b = resolve_coefficient_selection("random:32:11997733")
        self.assertEqual(random_a, random_b)
        self.assertEqual(len(random_a["resolved_zigzag_column_indices"]), 32)
        self.assertTrue(random_a["native_coefficient_spec"].startswith("list:"))

    def test_coefficient_specs_reject_invalid_values(self) -> None:
        for spec in (
            "",
            "first:0",
            "first:65",
            "first:x",
            "list:",
            "list:1,1",
            "list:64",
            "list:1,,2",
            "random:0:7",
            "random:65:7",
            "random:4:-1",
            "unknown",
        ):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                resolve_coefficient_selection(spec)

    def test_release_v1_manifest_and_snapshot(self):
        fixture = Path(__file__).resolve().parents[3] / "tests/fixtures/formats/release-v1"
        parsed = parse_manifest(fixture / "manifest.bin")
        self.assertEqual(parsed["physical_layout"], "dct-major/spatial-major-image-minor")
        self.assertEqual(parsed["image_count"], 4)
        snapshot = manifest_snapshot(fixture / "manifest.bin", hash_payloads=False)
        self.assertEqual([p["kind"] for p in snapshot["payloads"]], ["container", "container"])
        self.assertEqual(snapshot["persistent_bytes"], sum(s["fls_file_size"] for s in parsed["shards"]))

    def test_sample_manifest_rejects_nonsequential_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.json"
            samples = [
                {"ordinal": 0, "galp_image_id": 0, "label": 1},
                {"ordinal": 1, "galp_image_id": 1, "label": 2},
            ]
            digest = write_sample_manifest(path, samples, {"shuffle": False})
            self.assertEqual(load_sample_manifest(path, digest), samples)
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["schema_version"], SAMPLE_MANIFEST_SCHEMA)
            payload["samples"][1]["galp_image_id"] = 7
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not sequential"):
                load_sample_manifest(path)

    def test_collect_samples_preserves_logical_ids_for_symlink_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.JPEG"
            source.write_bytes(b"jpeg-placeholder")
            logical = root / "prefix" / "val" / "n00000001" / "sample.JPEG"
            logical.parent.mkdir(parents=True)
            logical.symlink_to(source)
            labels = root / "labels.json"
            labels.write_text(
                json.dumps(
                    {
                        "format": "galp_rgbnomore_label_map_v1",
                        "image_count": 1,
                        "labels": [7],
                        "sample_ids": ["val/n00000001/sample.JPEG"],
                    }
                ),
                encoding="utf-8",
            )

            samples, _ = collect_sequential_samples(
                data_root=root / "prefix",
                split="val",
                label_map_json=labels,
                expected_images=1,
                sample_count=1,
                hash_samples=False,
            )

            self.assertEqual(samples[0]["sample_id"], "val/n00000001/sample.JPEG")
            self.assertEqual(samples[0]["path"], str(source.resolve()))

    def test_chunk_and_trace_preserve_partial_tail(self) -> None:
        samples = [
            {"ordinal": index, "galp_image_id": index, "label": index + 10}
            for index in range(5)
        ]
        batches = list(chunked(samples, 2))
        self.assertEqual([len(item) for item in batches], [2, 2, 1])
        self.assertEqual([item["ordinal"] for item in sample_trace(batches)], list(range(5)))


if __name__ == "__main__":
    unittest.main()
