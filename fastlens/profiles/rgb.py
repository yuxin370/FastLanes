"""ImageNet RGB from block-major 512×512 4:2:0 JPEGs.

The projected tensor is normalized FP32 NCHW, with a bilinear antialiased
resize to 256 and center crop to 224. All 64 source frequencies are required.
"""

from ._base import DirectDctProfile

IMAGENET_224 = DirectDctProfile(id="rgb-imagenet-224-v1")
