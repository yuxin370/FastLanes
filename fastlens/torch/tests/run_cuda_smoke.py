"""Run mandatory CUDA tests against the installed wheel with python -I."""

import os
from pathlib import Path
import unittest


if __name__ == "__main__":
    os.environ["FASTLENS_REQUIRE_CUDA_SMOKE"] = "1"
    for pattern in ("test_image_major.py", "test_rgb_imagenet.py"):
        suite = unittest.TestLoader().discover(str(Path(__file__).parent), pattern=pattern)
        discovered = suite.countTestCases()
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        skipped = len(result.skipped)
        executed = max(0, result.testsRun - skipped)
        print(f"{pattern} discovered={discovered} executed={executed} skipped={skipped} "
              f"failures={len(result.failures)} errors={len(result.errors)}", flush=True)
        if not discovered or executed != discovered or skipped or not result.wasSuccessful():
            raise SystemExit(f"Mandatory CUDA tests failed or incomplete in {pattern}")
