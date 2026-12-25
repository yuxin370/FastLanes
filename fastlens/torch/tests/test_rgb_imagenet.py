"""CUDA integration test with locally generated JPEGs and the native converter."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from fastlens import cli
from fastlens.profiles.rgb import IMAGENET_224, IMAGENET_224_BICUBIC, RGBNOMORE_224, RGBNOMORE_256
from fastlens.torch import DirectDctPipeline, DirectDctReader


@unittest.skipUnless(
    os.environ.get("FASTLENS_REQUIRE_CUDA_SMOKE") == "1"
    or os.environ.get("FASTLENS_BUILD_DIR")
    or (cli.PACKAGE_DIR / "bin").is_dir(),
    "install the FastLens wheel or set FASTLENS_BUILD_DIR",
)
class ImageNetRgbTest(unittest.TestCase):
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
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        store = root / "store"
        cls.manifest = store / "manifest.bin"
        cls.paths = []
        rng = np.random.default_rng(317)
        for quality, sampling, side in [(40, 2, 512), (95, 2, 512), (100, 2, 512),
                                        (77, 2, 512), (83, 0, 512), (90, 2, 496)]:
            path = root / f"{len(cls.paths)}.jpg"
            pixels = rng.integers(0, 256, (side, side, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(path, quality=quality, subsampling=sampling)
            cls.paths.append(path)
        listing = root / "paths.txt"
        listing.write_text("".join(f"{path}\n" for path in cls.paths))
        subprocess.run([
            tools["fastlens_jpeg_dct_tool"], "--shard", "--out-dir", store,
            "--physical-layout", "spatial-major", "--shard-images", "2",
            "--metadata-profile", "reconstruct", "--threads", "4", "--input-list", listing,
        ], check=True)

    def test_pretrained_pixels_order_flip_and_tail(self):
        import torch
        from PIL import Image
        from torchvision.models import ViT_B_16_Weights

        transform = ViT_B_16_Weights.IMAGENET1K_V1.transforms()
        ids = [1, 0, 3, 2, 3]
        flips = [False, True, True, False, False]
        expected = []
        for i, flip in zip(ids, flips):
            with Image.open(self.paths[i]) as source:
                pixels = transform(source.convert("RGB"))
            expected.append(pixels.flip(-1) if flip else pixels)

        reference = torch.stack(expected)
        transforms = [{"horizontal_flip": flip} for flip in flips]
        reader = DirectDctReader(self.manifest, module_path=self.module)
        same_shard = reader.read(ids[:2], IMAGENET_224, transforms=transforms[:2])
        torch.testing.assert_close(same_shard.projected.cpu(), reference[:2], rtol=0, atol=0)

        with DirectDctPipeline(self.manifest, profile=IMAGENET_224, batch_size=2, module_path=self.module) as pipe:
            batches = list(pipe.start([ids], transforms_by_batch=[transforms]))
            self.assertEqual([batch.sample_ids for batch in batches], [[1, 0], [3, 2], [3]])
            views = [batch.projected for batch in batches]
        self.assertTrue(all(x.is_cuda and x.is_contiguous() for x in views))
        torch.testing.assert_close(torch.cat(views).cpu(), reference, rtol=0, atol=0)

    def test_bicubic_and_rgbnomore_pixels(self):
        import torch
        from PIL import Image
        from torchvision import transforms
        from torchvision.models import EfficientNet_B0_Weights

        def rgbnomore(side):
            return transforms.Compose([
                transforms.Resize(256), transforms.CenterCrop(side), transforms.ToTensor(),
                transforms.Lambda(lambda x: 2 * x - 1),
            ])

        reader = DirectDctReader(self.manifest, module_path=self.module)
        ids = [2, 0, 1]
        for profile, reference in (
            (IMAGENET_224_BICUBIC, EfficientNet_B0_Weights.IMAGENET1K_V1.transforms()),
            (RGBNOMORE_224, rgbnomore(224)),
            (RGBNOMORE_256, rgbnomore(256)),
        ):
            with self.subTest(profile=profile.id):
                expected = []
                for i in ids:
                    with Image.open(self.paths[i]) as image:
                        expected.append(reference(image.convert("RGB")))
                actual = reader.read(ids, profile).projected
                torch.testing.assert_close(actual.cpu(), torch.stack(expected), rtol=0, atol=0)

    def test_incompatible_inputs(self):
        reader = DirectDctReader(self.manifest, module_path=self.module)
        with self.assertRaisesRegex(RuntimeError, "all 64"):
            reader.read([0], IMAGENET_224, coefficients=[0, 1])
        with self.assertRaisesRegex(RuntimeError, "center crop"):
            reader.read([0], IMAGENET_224, transforms=[{"crop": [0, 0, 128, 128]}])
        with self.assertRaisesRegex(RuntimeError, "4:2:0"):
            reader.read([4], IMAGENET_224)
        with self.assertRaisesRegex(RuntimeError, "512x512"):
            reader.read([5], IMAGENET_224)
