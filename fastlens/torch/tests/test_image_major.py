"""Exercise the public DCT readers on both physical layouts."""

import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from fastlens import cli
from fastlens.profiles import DctModelProfile
from fastlens.profiles.rgbnomore import (
    SWINV2_BLOCK_MAJOR_VALIDATION, TRAINING_PLS, VALIDATION, VALIDATION_CENTER_CROP_512,
)
from fastlens.torch import DirectDctPipeline, DirectDctReader, TrainingPolicy


@unittest.skipUnless(
    os.environ.get("FASTLENS_REQUIRE_CUDA_SMOKE") == "1"
    or os.environ.get("FASTLENS_BUILD_DIR")
    or (cli.PACKAGE_DIR / "bin").is_dir(),
    "install the FastLens wheel or set FASTLENS_BUILD_DIR",
)
class ImageMajorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tools = cli.find_tools(None)
        import numpy as np
        import torch
        from PIL import Image

        if not torch.cuda.is_available():
            if os.environ.get("FASTLENS_REQUIRE_CUDA_SMOKE") == "1":
                raise RuntimeError("CUDA device/driver unavailable but FASTLENS_REQUIRE_CUDA_SMOKE=1")
            raise unittest.SkipTest("CUDA device/driver unavailable")

        build = os.environ.get("FASTLENS_BUILD_DIR")
        cls.module = Path(build).resolve() / "fastlens/torch" if build else None
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        root = Path(temporary.name)
        rng = np.random.default_rng(317)
        paths = []
        for i in range(5):
            path = root / f"{i}.jpg"
            Image.fromarray(rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)).save(
                path, quality=80 + i, subsampling=2)
            paths.append(path)
        listing = root / "paths.txt"
        listing.write_text("".join(f"{path}\n" for path in paths))
        cls.mapping = root / "mapping.csv"
        cls.mapping.write_text(
            "planned_physical_position,virtual_pls_id,position_in_pls,galp_image_id,logical_sample_id,label\n"
            + "".join(f"{i},{i // 2},{i % 2},{i},{path.name},{i}\n" for i, path in enumerate(paths)))
        cls.manifests = []
        for layout in ("spatial-major", "image-major"):
            store = root / layout
            subprocess.run([
                tools["fastlens_jpeg_dct_tool"], "--shard", "--out-dir", store,
                "--physical-layout", layout, "--shard-images", "2",
                "--metadata-profile", "reconstruct", "--threads", "4", "--input-list", listing,
            ], check=True, stdout=subprocess.DEVNULL)
            cls.manifests.append(store / "manifest.bin")

    def test_chroma_8x_resize_rounding(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            image = Image.new("YCbCr", (512, 512), (128, 128, 128))
            # Change one 4:2:0 chroma sample at the top left of the 224 crop.
            image.paste((128, 46, 128), (144, 144, 146, 146))
            image.save(source / "sample.jpg", subsampling=2, qtables=[[1] * 64, [1] * 64])
            profile = DctModelProfile(112, ((0, 0), (1, 1), (2, 0)))
            crop = dict(x=144, y=144, width=224, height=224)
            for layout in ("block-major", "image-major"):
                store = root / layout
                self.assertEqual(cli.main(["convert", str(source), "--output", str(store), "--layout", layout]), 0)
                with DirectDctPipeline(store / "manifest.bin", profile=profile, module_path=self.module) as pipe:
                    batch, = pipe.start([[0]], transforms_by_batch=[[dict(crop=crop, horizontal_flip=False)]])
                    # RGB-no-more FP32 resize gives -0.500000715. The generic
                    # horizontal-first transform gave -0.499998361 and rounded to 0.
                    self.assertEqual(batch.projected[0, 1, 5, 0].item(), -1)

    def test_block_major_pipeline_preserves_batches_across_resets(self):
        import torch

        reader = DirectDctReader(self.manifests[0], module_path=self.module)
        profile = SWINV2_BLOCK_MAJOR_VALIDATION
        with reader.pipeline(profile) as pipeline:
            for batches, expected_reads in (
                ([[0], [1, 2], [3]], [True, True, False]),
                ([[1, 0], [3, 2]], [True, True]),
                ([[2, 2], [1]], [True, True]),
            ):
                transforms = [[dict(logical_sample_id=str(i), augmentation_key=str(j))
                               for j, i in enumerate(ids)] for ids in batches]
                pipeline.start(batches, transforms_by_batch=transforms)
                reads = []
                for ids, descriptors in zip(batches, transforms):
                    batch = next(pipeline)
                    expected = reader.read(ids, profile, transforms=descriptors)
                    self.assertEqual(batch.sample_ids, ids)
                    self.assertEqual(batch.transform_descriptors, expected.transform_descriptors)
                    torch.testing.assert_close(batch.y, expected.y, rtol=0, atol=0)
                    torch.testing.assert_close(batch.cbcr, expected.cbcr, rtol=0, atol=0)
                    reads.append(batch.metrics.physical_bytes > 0)
                self.assertEqual(reads, expected_reads)
                with self.assertRaises(StopIteration):
                    next(pipeline)

        with reader.iter_batches([[0], [1]], profile=VALIDATION_CENTER_CROP_512) as batches:
            expected = reader.read([0, 1], VALIDATION_CENTER_CROP_512)
            for index, batch in enumerate(batches):
                self.assertEqual(batch.sample_ids, [index])
                torch.testing.assert_close(batch.y[0], expected.y[index], rtol=0, atol=0)
                torch.testing.assert_close(batch.cbcr[0], expected.cbcr[index], rtol=0, atol=0)

    def test_prefetch_counts_only_batches_covered_by_submitted_shards(self):
        from fastlens.diagnostics.direct_dct import pipeline_stats

        reader = DirectDctReader(self.manifests[0], module_path=self.module)
        with reader.pipeline(SWINV2_BLOCK_MAJOR_VALIDATION) as pipe:
            pipe.start([[0], [1], [2], [3, 4]])
            self.assertEqual(pipeline_stats(pipe)["prefetched_batch_count"], 3)
            self.assertEqual(next(pipe).sample_ids, [0])
            self.assertEqual(pipeline_stats(pipe)["prefetched_batch_count"], 4)
            self.assertEqual([batch.sample_ids for batch in pipe], [[1], [2], [3, 4]])

            pipe.start([[2], [3]])
            self.assertEqual(next(pipe).sample_ids, [2])
            stats = pipeline_stats(pipe)
            self.assertTrue(stats["ready"])
            self.assertTrue(stats["started"])
            self.assertEqual(next(pipe).sample_ids, [3])
        self.assertEqual(pipeline_stats(pipe)["prefetched_batch_count"], 0)

    def test_reordered_subset_with_duplicates_and_tail(self):
        import torch

        ids = [4, 1, 2, 1, 0]
        outputs = []
        for manifest in self.manifests:
            reader = DirectDctReader(manifest, module_path=self.module)
            batch = reader.read(ids, VALIDATION, coefficients=[5, 0, 2])
            self.assertEqual(batch.sample_ids, ids)
            outputs.append((batch.y.cpu(), batch.cbcr.cpu()))
            if manifest.parent.name == "image-major":
                stats = batch._native.execution_stats
                metrics = batch.metrics
                self.assertGreater(stats["coefficient_range_rowgroup_count"], 0)
                self.assertEqual(metrics.logical_bytes, stats["coefficient_logical_bytes_requested"])
                self.assertEqual(metrics.physical_bytes, stats["compressed_payload_bytes_read"])
                self.assertGreater(metrics.physical_bytes, metrics.logical_bytes)
                self.assertAlmostEqual(stats["read_amplification"], metrics.physical_bytes / metrics.logical_bytes)
        torch.testing.assert_close(*outputs, rtol=0, atol=0)

    def test_consumer_stream_keeps_output_alive_across_reads(self):
        import torch

        for manifest in self.manifests:
            reader = DirectDctReader(manifest, module_path=self.module)
            batch = reader.read([4, 0], VALIDATION)
            expected = (batch.y.cpu(), batch.cbcr.cpu())
            consumer = torch.cuda.Stream(device=batch.y.device)
            batch.record_stream(consumer)
            with torch.cuda.stream(consumer):
                # Keep the copy queued while the producer releases its batch.
                torch.cuda._sleep(10_000_000)
                copied = (batch.y.clone(), batch.cbcr.clone())
            del batch
            next_batch = reader.read([1, 2], VALIDATION)
            self.assertEqual(next_batch.sample_ids, [1, 2])
            torch.cuda.current_stream().wait_stream(consumer)
            torch.testing.assert_close(tuple(t.cpu() for t in copied), expected, rtol=0, atol=0)

    def test_rgb_requires_block_major(self):
        from fastlens.profiles.rgb import IMAGENET_224

        reader = DirectDctReader(self.manifests[1], module_path=self.module)
        with self.assertRaisesRegex(ValueError, "block-major"):
            reader.read([0], IMAGENET_224)

    def test_projected_normalization_accepts_negative_divisors(self):
        import torch

        policy = TrainingPolicy(mapping=self.mapping, seed=317, segment_images=2, segments_per_pool=3,
                                expected_mapping_sha256=hashlib.sha256(self.mapping.read_bytes()).hexdigest())
        for training in (None, policy):
            with self.subTest(training=training is not None):
                outputs = []
                for divisor in (2.0, -2.0):
                    profile = DctModelProfile(28, ((0, 0),), ((1.5, divisor),))
                    with DirectDctPipeline(self.manifests[1], profile=profile, training=training,
                                           batch_size=2, module_path=self.module) as pipe:
                        batches = pipe.start([[0, 1]]) if training is None else pipe.start_epoch(1)
                        outputs.append(next(batches).projected.cpu())
                self.assertTrue(torch.any(outputs[0] != 0))
                torch.testing.assert_close(outputs[1], -outputs[0], rtol=0, atol=0)

    def test_training_keeps_sample_order_and_augmentations(self):
        import torch

        policy = TrainingPolicy(mapping=self.mapping, seed=317, segment_images=2, segments_per_pool=3,
                                expected_mapping_sha256=hashlib.sha256(self.mapping.read_bytes()).hexdigest())
        outputs = []
        for manifest in self.manifests:
            with DirectDctPipeline(manifest, profile=TRAINING_PLS, training=policy, batch_size=2,
                                   module_path=self.module) as pipe:
                batches = [(batch.global_image_ids, batch.y.cpu(), batch.cbcr.cpu(), batch.targets.cpu())
                           for batch in pipe.start_epoch(1)]
            self.assertEqual(sorted(i for ids, *_ in batches for i in ids), list(range(5)))
            outputs.append(batches)
        torch.testing.assert_close(*outputs, rtol=0, atol=0)
