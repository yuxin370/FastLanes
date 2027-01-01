"""Native CLI integration; set FASTLENS_REQUIRE_NATIVE_TESTS=1 to require prerequisites."""

import contextlib
import io
import json
import os
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from fastlens import annotations, cli
from fastlens.format import parse_manifest, read_directory


class NativeCliFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from PIL import Image
            cls.Image = Image
            cls.tools = cli.find_tools(None)
        except (ImportError, cli.ConversionError) as error:
            if os.environ.get("FASTLENS_REQUIRE_NATIVE_TESTS") == "1":
                raise RuntimeError(f"required native integration prerequisite unavailable: {error}") from error
            raise unittest.SkipTest(f"native integration prerequisite unavailable: {error}") from error

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="fastlens-native-cli-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "source images"
        self.source.mkdir()
        self.paths = [self.source / name for name in ("z space.jpg", "A.JPEG", "middle.jpe")]
        for seed, path in enumerate(self.paths):
            mode = "L" if seed == 2 else "RGB"
            width, height = (31, 25) if seed == 2 else (32, 32)
            data = random.Random(seed).randbytes(width * height * (1 if mode == "L" else 3))
            self.Image.frombytes(mode, (width, height), data).save(path, format="JPEG", quality=85 + seed, progressive=seed == 1)
        self.output = self.root / "store"
        self.listing = self.root / "ordered.txt"
        self.listing.write_text("\n".join(str(path.relative_to(self.root)) for path in self.paths) + "\n")

    def convert(self, *, directory=False, extra=()):
        inputs = [str(self.source)] if directory else ["--input-list", str(self.listing)]
        args = cli.make_parser().parse_args(["convert", *inputs, "--output", str(self.output), "--partition-images", "2",
                                            "--workers", "2", *extra])
        with contextlib.redirect_stdout(io.StringIO()):
            return cli.convert(args)

    def verify(self, listing=None):
        return subprocess.run([str(self.tools[cli.TOOL_NAMES[0]]), "--verify-manifest", str(self.output / "manifest.bin"),
                               "--verify-workers", "2", "--input-list", str(listing or self.output / "conversion/sources.txt")],
                              capture_output=True, text=True)

    def extend_inputs(self, image_count):
        for index in range(len(self.paths), image_count):
            path = self.source / f"image-{index:04d}.jpg"
            self.Image.new("RGB", (32, 32), (index % 256, (index * 7) % 256, (index * 13) % 256)).save(path)
            self.paths.append(path)
        self.listing.write_text("\n".join(str(path) for path in self.paths) + "\n")


class NativeCliTests(NativeCliFixture):
    def test_bundled_quickstart_and_documented_binary_fields(self):
        from fastlens.tests.test_binary_spec import describe_store
        from PIL.JpegImagePlugin import get_sampling
        self.source = cli.REPO_ROOT / 'fastlens/data/example-jpegs'
        for path in sorted(self.source.glob('*.jpg')):
            with self.Image.open(path) as image:
                self.assertEqual((image.size, image.mode, get_sampling(image)), ((512, 512), 'RGB', 2))
        self.assertEqual(self.convert(directory=True), 0)
        self.assertEqual(cli.main(['inspect', str(self.output)]), 0)
        self.assertEqual(self.verify().returncode, 0)
        parsed = describe_store(self.output)
        self.assertEqual(parsed['manifest_header']['12'], 4)

    def test_benchmark_rowgroup_read_on_both_layouts(self):
        for layout in ("block-major", "image-major"):
            with self.subTest(layout=layout):
                self.output = self.root / layout
                self.assertEqual(self.convert(extra=("--layout", layout)), 0)
                shard = parse_manifest(self.output / "manifest.bin")["shards"][0]
                result = subprocess.run([str(self.tools[cli.TOOL_NAMES[0]]), "--benchmark-rowgroup-read",
                                         str(shard["fls_path"]), "--repeats", "2"],
                                        text=True, capture_output=True, check=True)
                rows = [dict(field.split("=") for field in line.split()) for line in result.stdout.splitlines()]
                self.assertEqual(len(rows), 2)
                for row in rows:
                    self.assertEqual(int(row["preads"]), shard["rowgroup_count"])
                    self.assertGreater(int(row["bytes"]), 0)
                    self.assertLess(int(row["bytes"]), shard["coefficient_bytes"])

    def test_image_major_mixed_geometry_order_and_integrity(self):
        # Cross a vector boundary within one image. Keep the progressive and grayscale inputs.
        self.Image.new("RGB", (357, 275), (41, 89, 25)).save(self.paths[0], subsampling=0)
        labels = self.root / "labels.jsonl"
        labels.write_text("".join(json.dumps({"path": str(path), "sample_id": path.name, "label": i}) + "\n"
                                  for i, path in enumerate(self.paths)))
        self.assertEqual(self.convert(extra=("--layout", "image-major", "--labels-jsonl", str(labels),
                                             "--shuffle-seed", "42")), 0)
        manifest = parse_manifest(self.output / "manifest.bin")
        info = cli.inspect_standard_store(self.output, self.tools[cli.TOOL_NAMES[1]])
        self.assertEqual(info["physical_layout"], manifest["physical_layout"])
        self.assertEqual(info["block_group_bytes"], 0)
        self.assertEqual([s["image_count"] for s in manifest["shards"]], [2, 1])
        self.assertEqual(sorted(p.name for p in (self.output / "partitions").iterdir()),
                         ["000000.container", "000001.container"])
        samples, _ = annotations.load_annotations(self.output)
        ordered = (self.output / "conversion/sources.txt").read_text().splitlines()
        self.assertEqual([s["label"] for s in samples], [self.paths.index(Path(path)) for path in ordered])
        self.assertEqual(self.verify().returncode, 0)
        self.assertNotEqual(self.verify(self.listing).returncode, 0)

        member = Path(manifest["shards"][0]["fls_path"])
        regions = read_directory(member)
        data = member.read_bytes()
        descriptor, = struct.unpack_from("<Q", data, len(data) - 24)
        for offset in (descriptor, regions[2][0], regions[3][0] + 24):
            with self.subTest(offset=offset):
                damaged = bytearray(data)
                damaged[offset] ^= 1
                member.write_bytes(damaged)
                with self.assertRaises(cli.ConversionError):
                    cli.inspect_standard_store(self.output, self.tools[cli.TOOL_NAMES[1]])

    def test_payload_crc_survives_relocation_and_detects_accidental_damage(self):
        self.assertEqual(self.convert(extra=('--record-payload-crc',)), 0)
        checksums = (self.output / cli.PAYLOAD_CRC_FILE).read_bytes()
        report = json.loads((self.output / cli.REPORT_NAME).read_text())
        self.assertEqual(report['total_output_bytes'], cli.stored_bytes(self.output))
        base = cli.inspect_standard_store(self.output, self.tools[cli.TOOL_NAMES[1]])['core_storage_bytes']
        moved = self.root / 'deployment'
        self.output.rename(moved)
        self.output = moved
        shutil.rmtree(moved / 'conversion')
        shutil.rmtree(self.source)
        args = ['inspect', str(moved), '--check-payload', '--json']
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(args), 0)
        self.assertEqual(cli.inspect_standard_store(moved, self.tools[cli.TOOL_NAMES[1]])['core_storage_bytes'], base)
        payload = moved / 'partitions/000000.container'
        original = payload.read_bytes()
        damaged = bytearray(original)
        damaged[24] ^= 1
        payload.write_bytes(damaged)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(['inspect', str(moved)]), 0)
        with contextlib.redirect_stderr(io.StringIO()) as errors:
            self.assertEqual(cli.main(args), 1)
        self.assertIn('CRC64 mismatch', errors.getvalue())
        payload.write_bytes(original[:-1])
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(args), 1)
        payload.write_bytes(original)
        crc_file = moved / cli.PAYLOAD_CRC_FILE
        crc_file.unlink()
        with contextlib.redirect_stderr(io.StringIO()) as errors:
            self.assertEqual(cli.main(args), 1)
        self.assertIn('payload check unavailable', errors.getvalue())
        crc_file.write_bytes(checksums)

    def test_payload_crc_rejects_incomplete_or_duplicate_partition_records(self):
        self.convert(extra=('--record-payload-crc',))
        path = self.output / cli.PAYLOAD_CRC_FILE
        lines = path.read_text().splitlines()
        for contents in ('\n'.join(lines[:-1]) + '\n', '\n'.join([lines[0], lines[1], lines[1]]) + '\n'):
            path.write_text(contents)
            with contextlib.redirect_stderr(io.StringIO()), patch.object(cli, 'payload_crcs') as scan:
                self.assertEqual(cli.main(['inspect', str(self.output), '--check-payload']), 1)
            scan.assert_not_called()

    def test_add_annotations_without_source_jpegs_or_payload_access(self):
        self.convert()
        original = {path.relative_to(self.output): path.read_bytes() for path in self.output.rglob("*") if path.is_file()}
        table = self.root / "labels.csv"
        table.write_text("Filepath,Label\n" + "".join(f"{path.name},{997 + index}\n" for index, path in enumerate(self.paths)))
        for path in self.paths:
            path.unlink()
        command = ["annotations", "build", str(self.output), "--image-root", str(self.source), "--labels-csv", str(table)]
        with contextlib.redirect_stdout(io.StringIO()), patch.object(cli, "run_native", side_effect=AssertionError("compression called")):
            self.assertEqual(cli.main([*command, "--dry-run"]), 0)
            self.assertFalse((self.output / "annotations").exists())
            # The manifest-only native parser must work even without shard files.
            generation = self.output / "partitions"
            parked = self.root / "parked-generation"
            generation.rename(parked)
            try:
                self.assertEqual(cli.main(command), 0)
                self.assertEqual(cli.main(["annotations", "inspect", str(self.output), "--json"]), 0)
            finally:
                parked.rename(generation)
        samples, _ = annotations.load_annotations(self.output)
        self.assertEqual([sample["label"] for sample in samples], [997, 998, 999])
        for relative, data in original.items():
            self.assertEqual((self.output / relative).read_bytes(), data)

    def test_complete_conversion_inspection_relocation_and_order(self):
        external = self.root / "report.json"
        self.assertEqual(self.convert(extra=("--report", str(external))), 0)
        self.assertEqual((self.output / "conversion/sources.txt").read_text().splitlines(), [str(path) for path in self.paths])
        moved = self.root / "relocated store"
        self.output.rename(moved)
        self.output = moved
        result = self.verify()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("exact: true", result.stdout)
        # The single-image mode exercises JpegDctShardDatasetReader itself.
        reader_check = subprocess.run(
            [str(self.tools[cli.TOOL_NAMES[0]]), "--verify-manifest", str(moved / "manifest.bin"),
             "--image-index", "1", str(self.paths[1])], capture_output=True, text=True,
        )
        self.assertEqual(reader_check.returncode, 0, reader_check.stdout + reader_check.stderr)
        info = cli.native_inspect(moved, self.tools[cli.TOOL_NAMES[1]])
        self.assertEqual(info["image_count"], 3)
        self.assertEqual(info["shard_count"], 2)
        self.assertEqual(info["manifest_version"], 1)
        self.assertTrue(info["index"]["compatible"])
        self.assertEqual({path.name for path in moved.iterdir()}, {"manifest.bin", "partitions", "conversion"})
        self.assertEqual({path.name for path in (moved / "partitions").iterdir()},
                         {"000000.container", "000001.container"})
        paths = list(moved.rglob("*.container"))
        self.assertEqual(info["container_file_count"], len(paths))
        self.assertEqual(info["container_bytes"], sum(path.stat().st_size for path in paths))
        report = json.loads((moved / cli.REPORT_NAME).read_text())
        self.assertEqual(external.read_bytes(), (moved / cli.REPORT_NAME).read_bytes())
        self.assertEqual(report["original_jpeg_bytes"], sum(path.stat().st_size for path in self.paths))
        self.assertEqual(report["total_output_bytes"], cli.stored_bytes(moved))
        self.assertEqual(report["verification"], "passed")
        self.assertEqual(report["physical_layout"], cli.PHYSICAL_LAYOUT)
        inspected = subprocess.run([sys.executable, "-m", "fastlens", "inspect", str(moved), "--json"],
                                   cwd=cli.REPO_ROOT, capture_output=True, text=True)
        self.assertEqual(inspected.returncode, 0, inspected.stderr)
        sizes = json.loads(inspected.stdout)
        self.assertEqual(sizes["total_stored_bytes"], report["total_output_bytes"])
        self.assertEqual(sizes["core_storage_bytes"] + sizes["annotation_bytes"] + sizes["conversion_record_bytes"],
                         sizes["total_stored_bytes"])
        before = (moved / "manifest.bin").read_bytes()
        with self.assertRaisesRegex(cli.ConversionError, "refusing to replace"):
            self.convert()
        self.assertEqual((moved / "manifest.bin").read_bytes(), before)

    def test_directory_conversion_order_and_none_verification(self):
        self.convert(directory=True, extra=("--verify", "none"))
        self.assertFalse((self.output / "annotations").exists())
        self.assertEqual((self.output / "conversion/sources.txt").read_text().splitlines(), [str(path) for path in sorted(self.paths)])
        report = json.loads((self.output / cli.REPORT_NAME).read_text())
        self.assertEqual(report["verification"], "not_requested")
        self.assertEqual(report["wall_times"]["verification_seconds"], 0)
        self.assertEqual(self.verify().returncode, 0)

    def test_premixing_keeps_annotations_and_coefficients_aligned_across_shards(self):
        self.extend_inputs(17)
        table = self.root / "annotations.jsonl"
        rows = [{"path": str(path), "sample_id": f"original-{index}",
                 "label": {"category": index, "caption": path.stem}}
                for index, path in enumerate(self.paths)]
        table.write_text("".join(json.dumps(row) + "\n" for row in reversed(rows)))
        self.convert(extra=("--shuffle-seed", "42", "--labels-jsonl", str(table), "--partition-images", "8"))
        samples, metadata = annotations.load_annotations(self.output)
        ordered = (self.output / "conversion/sources.txt").read_text().splitlines()
        self.assertNotEqual(ordered, [str(path) for path in self.paths])
        self.assertEqual(len(ordered), 17)
        for sample, path in zip(samples, ordered, strict=True):
            source = rows[self.paths.index(Path(path))]
            self.assertEqual(sample["sample_id"], source["sample_id"])
            self.assertEqual(sample["label"], source["label"])
        report = json.loads((self.output / cli.REPORT_NAME).read_text())
        self.assertEqual(report["shard_count"], 3)
        self.assertEqual(report["annotations"], "annotations")
        self.assertEqual(metadata["shuffle"], {"algorithm": "fastlens-shuffle-v1", "seed": 42})
        self.assertEqual(report["total_output_bytes"], cli.stored_bytes(self.output))
        self.assertEqual(self.verify().returncode, 0)
        self.assertNotEqual(self.verify(self.listing).returncode, 0)

    def test_annotation_publication_failure_does_not_publish_conversion(self):
        with patch.object(annotations, "publish_annotations", side_effect=ValueError("annotation failure")), \
                self.assertRaisesRegex(ValueError, "annotation failure"):
            self.convert(directory=True, extra=("--shuffle-seed", "42"))
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.root.glob(".*fastlens-staging-*")), [])

    def test_single_jpeg_and_dry_run(self):
        self.listing.write_text(str(self.paths[0]) + "\n")
        self.convert(extra=("--dry-run",))
        self.assertFalse(self.output.exists())
        self.convert(extra=("--workers", "auto", "--verify-workers", "1"))
        info = cli.native_inspect(self.output, self.tools[cli.TOOL_NAMES[1]])
        self.assertEqual(info["image_count"], 1)
        self.assertTrue(info["index"]["compatible"])

    def test_invalid_and_truncated_jpegs_do_not_publish(self):
        original = self.paths[0].read_bytes()
        for data in (b"this is not a JPEG", original[:-20]):
            self.paths[0].write_bytes(data)
            with self.subTest(length=len(data)), self.assertRaisesRegex(cli.ConversionError, "JPEG|jpeg"):
                self.convert(extra=("--verify", "none"))
            self.assertFalse(self.output.exists())
            self.assertEqual(list(self.root.glob(".*fastlens-staging-*")), [])

    def test_full_verifier_detects_wrong_order_and_corrupt_fls(self):
        self.convert()
        wrong = self.root / "wrong.txt"
        wrong.write_text("\n".join(str(path) for path in reversed(self.paths)) + "\n")
        self.assertNotEqual(self.verify(wrong).returncode, 0)
        fls = next(self.output.rglob("*.container"))
        fls.write_bytes(b"corrupt")
        self.assertNotEqual(self.verify().returncode, 0)

    def test_index_and_verification_failure_never_publish(self):
        original = cli.run_native
        for failing in ("Exact DCT verification",):
            def fail(command, log, phase):
                if phase == failing:
                    if phase == "Exact DCT verification":
                        # Corrupt the actual native dataset before calling the verifier.
                        next(log.parent.rglob("*.container")).write_bytes(b"broken")
                    else:
                        if phase == "Store layout":
                            original(command, log, phase)
                            self.assertTrue((log.parent / "partitions/000000.container").exists())
                        raise cli.ConversionError("injected index failure")
                original(command, log, phase)
            with self.subTest(phase=failing), patch.object(cli, "run_native", side_effect=fail), self.assertRaises(cli.ConversionError):
                self.convert()
            self.assertFalse(self.output.exists())
            self.assertEqual(list(self.root.glob(".*fastlens-staging-*")), [])

    def test_inspect_missing_and_corrupt_container(self):
        self.convert()
        path = self.output / "partitions/000000.container"
        original = path.read_bytes()
        geometry = read_directory(path)[3][0]
        damaged = bytearray(original)
        damaged[geometry+215] ^= 1
        for data in (None, bytes(damaged)):
            if data is None:
                path.unlink()
            else:
                path.write_bytes(data)
            with self.assertRaisesRegex(cli.ConversionError, "inspection failed"):
                cli.native_inspect(self.output, self.tools[cli.TOOL_NAMES[1]])
            path.write_bytes(original)

    def test_conversion_records_are_optional_for_inspect_and_labels(self):
        self.convert(directory=True, extra=("--shuffle-seed", "42"))
        expected, _ = annotations.load_annotations(self.output)
        shutil.rmtree(self.output / "conversion")
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            self.assertEqual(cli.main(["inspect", str(self.output), "--json"]), 0)
        self.assertIsNone(json.loads(stream.getvalue())["original_jpeg_bytes"])
        self.assertEqual(json.loads(stream.getvalue())["conversion_record_bytes"], 0)
        self.assertEqual(annotations.load_annotations(self.output)[0], expected)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["annotations", "inspect", str(self.output)]), 0)

    def test_inspect_requires_valid_order_binding_and_matching_sources(self):
        self.convert()
        manifest = self.output / "manifest.bin"
        original = manifest.read_bytes()
        changed = bytearray(original)
        changed[20] ^= 1
        manifest.write_bytes(changed)
        with self.assertRaisesRegex(cli.ConversionError, "source-order"):
            cli.inspect_standard_store(self.output, self.tools[cli.TOOL_NAMES[1]])
        manifest.write_bytes(original)
        sources = self.output / "conversion/sources.txt"
        sources.write_text("".join(f"{path}\n" for path in reversed(self.paths)))
        with self.assertRaisesRegex(cli.ConversionError, "manifest|physical source order"):
            cli.inspect_standard_store(self.output, self.tools[cli.TOOL_NAMES[1]])

    def test_paper_and_cli_count_containers_once(self):
        from fastlens.benchmarks.paper.section_6_3.storage.storage import standard_store_indexes
        self.convert()
        before = cli.inspect_standard_store(self.output, self.tools[cli.TOOL_NAMES[1]])
        (self.output / "partitions/notes.txt").write_text("auxiliary")
        indexes, core_bytes = standard_store_indexes(self.output / "manifest.bin")
        self.assertEqual(indexes, [])
        self.assertEqual(core_bytes, before["manifest_bytes"] + before["container_bytes"])
        self.assertGreater(cli.stored_bytes(self.output), core_bytes)

    def test_manifest_partition_ranges_are_checked(self):
        self.convert()
        manifest = self.output / "manifest.bin"
        original = manifest.read_bytes()
        for fmt, offset, value in (("I", 52, 1), ("Q", 56, 1), ("I", 64, 0), ("I", 64, 4), ("Q", 12, 4)):
            changed = bytearray(original)
            struct.pack_into("<" + fmt, changed, offset, value)
            manifest.write_bytes(changed)
            with self.assertRaises(cli.ConversionError):
                cli.native_inspect(self.output, self.tools[cli.TOOL_NAMES[1]])
        manifest.write_bytes(original)

    def test_annotations_cannot_be_copied_between_different_physical_orders(self):
        # Equal JPEG payloads deliberately make the native manifests identical;
        # the samples still have distinct identities and externally supplied labels.
        for path in self.paths[1:]:
            path.write_bytes(self.paths[0].read_bytes())
        table = self.root / "labels.csv"
        table.write_text("Filepath,Label\n" + "".join(f"{path.name},{index}\n" for index, path in enumerate(self.paths)))
        options = ("--image-root", str(self.source), "--labels-csv", str(table))
        self.convert(extra=options)
        first = self.output
        self.output = self.root / "reversed-store"
        self.listing.write_text("".join(f"{path}\n" for path in reversed(self.paths)))
        self.convert(extra=options)
        self.assertNotEqual((first / "manifest.bin").read_bytes(), (self.output / "manifest.bin").read_bytes())
        self.assertEqual([row["label"] for row in annotations.load_annotations(self.output)[0]], [2, 1, 0])
        shutil.rmtree(self.output / "conversion")
        shutil.rmtree(self.output / "annotations")
        shutil.copytree(first / "annotations", self.output / "annotations")
        with self.assertRaisesRegex(ValueError, "manifest|physical source order"):
            annotations.load_annotations(self.output)
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            self.assertNotEqual(cli.main(["annotations", "inspect", str(self.output)]), 0)
        self.assertIn("physical source order", errors.getvalue())

    def test_reconversion_preserves_saved_physical_order_and_labels(self):
        table = self.root / "labels.csv"
        table.write_text("Filepath,Label\n" + "".join(f"{path.name},{997 + index}\n" for index, path in enumerate(self.paths)))
        options = ("--image-root", str(self.source), "--labels-csv", str(table))
        self.convert(extra=(*options, "--shuffle-seed", "42"))
        expected, previous_metadata = annotations.load_annotations(self.output)
        previous_sources = self.output / "conversion/sources.txt"
        self.assertNotEqual(previous_sources.read_text().splitlines(), [str(path) for path in self.paths])
        self.listing = previous_sources
        self.output = self.root / "rebuilt-store"
        # A final physical-order list must not be shuffled for a second time.
        self.convert(extra=options)
        self.assertEqual((self.output / "conversion/sources.txt").read_bytes(), previous_sources.read_bytes())
        shutil.rmtree(self.output / "conversion")
        actual, metadata = annotations.load_annotations(self.output)
        self.assertEqual(actual, expected)
        self.assertEqual(metadata["sample_order_sha256"], previous_metadata["sample_order_sha256"])
        self.assertIsNone(metadata["shuffle"])

    def test_manifest_binding_and_member_paths(self):
        self.convert()
        manifest = self.output / "manifest.bin"
        original = manifest.read_bytes()
        partition = self.output / "partitions/000000.container"
        outside = self.root / "outside.container"
        partition.rename(outside)
        partition.symlink_to(outside)
        with self.assertRaisesRegex(cli.ConversionError, "escapes"):
            cli.native_inspect(self.output, self.tools[cli.TOOL_NAMES[1]])
        self.assertNotEqual(self.verify().returncode, 0)
        partition.unlink()
        outside.rename(partition)
        # A valid-looking manifest edit still invalidates the geometry binding.
        changed = bytearray(original)
        changed[20] ^= 1  # source-order binding
        manifest.write_bytes(changed)
        with self.assertRaisesRegex(cli.ConversionError, "inspection failed"):
            cli.native_inspect(self.output, self.tools[cli.TOOL_NAMES[1]])
        manifest.write_bytes(original)
        first, second = self.output / "partitions/000000.container", self.output / "partitions/000001.container"
        first_data, second_data = first.read_bytes(), second.read_bytes()
        first.write_bytes(second_data)
        second.write_bytes(first_data)
        with self.assertRaisesRegex(cli.ConversionError, "inspection failed"):
            cli.native_inspect(self.output, self.tools[cli.TOOL_NAMES[1]])

    def test_single_image_ordered_list_verifies_entire_manifest(self):
        self.convert()
        single = self.root / "one.txt"
        single.write_text(str(self.paths[0]) + "\n")
        result = subprocess.run([str(self.tools[cli.TOOL_NAMES[0]]), "--verify-manifest", str(self.output / "manifest.bin"),
                                 "--verify-workers", "1", "--input-list", str(single)], capture_output=True)
        self.assertNotEqual(result.returncode, 0)

    def test_multiple_partitions_with_mixed_geometry_and_tail(self):
        self.extend_inputs(17)
        self.convert(extra=("--partition-images", "8"))
        info = cli.native_inspect(self.output, self.tools[cli.TOOL_NAMES[1]])
        self.assertEqual(info["image_count"], 17)
        self.assertEqual(info["shard_count"], 3)
        self.assertEqual(info["container_file_count"], 3)
        self.assertTrue(info["index"]["compatible"])
        self.assertEqual((self.output / "conversion/sources.txt").read_text().splitlines(), [str(path) for path in self.paths])
        result = self.verify()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_conversion_rejects_jpeg_configuration_corruption_before_publication(self):
        original = cli.run_native
        def corrupt_configuration(command, log, phase):
            original(command, log, phase)
            if phase == "Compression":
                path = sorted(log.parent.rglob("*.container"))[0]
                offset, size = read_directory(path)[2]
                data = bytearray(path.read_bytes())
                data[offset+size-1] ^= 1
                path.write_bytes(data)
        with patch.object(cli, "run_native", side_effect=corrupt_configuration), self.assertRaisesRegex(
            cli.ConversionError, "JPEG configuration CRC64"
        ):
            self.convert()
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.root.glob(".*fastlens-staging-*")), [])


class DefaultPartitionCanary(NativeCliFixture):
    """Run separately for the default 1024-image partition boundary."""

    def test_1025_images_with_default_partition_size(self):
        self.extend_inputs(1025)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main([
                "convert", "--input-list", str(self.listing), "--output", str(self.output), "--workers", "4",
            ]), 0)
        report = json.loads((self.output / cli.REPORT_NAME).read_text())
        self.assertEqual(report["partition_images"], 1024)
        self.assertEqual(report["input_image_count"], 1025)
        self.assertEqual(report["shard_count"], 2)
        self.assertEqual(report["verification"], "passed")
        info = cli.native_inspect(self.output, self.tools[cli.TOOL_NAMES[1]])
        self.assertTrue(info["index"]["compatible"])
        self.assertEqual(info["container_file_count"], 2)
        for image_id in (1023, 1024):
            result = subprocess.run([
                str(self.tools[cli.TOOL_NAMES[0]]), "--verify-manifest", str(self.output / "manifest.bin"),
                "--image-index", str(image_id), str(self.paths[image_id]),
            ], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
