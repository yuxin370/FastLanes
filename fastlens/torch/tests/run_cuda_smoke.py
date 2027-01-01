"""Run mandatory CUDA tests against the installed wheel with python -I."""

import os
from pathlib import Path
import unittest


REQUIRED = {
    "test_image_major.py": {
        "test_image_major.ImageMajorTest.test_block_major_pipeline_preserves_batches_across_resets",
        "test_image_major.ImageMajorTest.test_chroma_8x_resize_rounding",
        "test_image_major.ImageMajorTest.test_prefetch_counts_only_batches_covered_by_submitted_shards",
        "test_image_major.ImageMajorTest.test_reordered_subset_with_duplicates_and_tail",
        "test_image_major.ImageMajorTest.test_consumer_stream_keeps_output_alive_across_reads",
        "test_image_major.ImageMajorTest.test_rgb_requires_block_major",
        "test_image_major.ImageMajorTest.test_projected_normalization_accepts_negative_divisors",
        "test_image_major.ImageMajorTest.test_training_keeps_sample_order_and_augmentations",
    },
    "test_rgb_imagenet.py": {
        "test_rgb_imagenet.ImageNetRgbTest.test_pretrained_pixels_order_flip_and_tail",
        "test_rgb_imagenet.ImageNetRgbTest.test_bicubic_and_rgbnomore_pixels",
        "test_rgb_imagenet.ImageNetRgbTest.test_incompatible_inputs",
    },
}


def test_ids(suite):
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from test_ids(test)
        else:
            yield test.id()


if __name__ == "__main__":
    os.environ["FASTLENS_REQUIRE_CUDA_SMOKE"] = "1"
    for pattern, required in REQUIRED.items():
        suite = unittest.TestLoader().discover(str(Path(__file__).parent), pattern=pattern)
        discovered = suite.countTestCases()
        missing = required.difference(test_ids(suite))
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        expected = required.intersection(test.id() for test, _ in result.expectedFailures)
        skipped = len(result.skipped)
        executed = max(0, result.testsRun - skipped)
        print(f"{pattern} discovered={discovered} executed={executed} skipped={skipped} "
              f"failures={len(result.failures)} errors={len(result.errors)} "
              f"expected_failures={len(result.expectedFailures)}", flush=True)
        if missing or expected or executed != discovered or skipped or not result.wasSuccessful():
            raise SystemExit(f"Mandatory CUDA tests failed or incomplete in {pattern}, "
                             f"missing={sorted(missing)} expected_failures={sorted(expected)}")
