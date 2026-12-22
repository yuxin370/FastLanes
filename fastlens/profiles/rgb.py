"""ImageNet RGB from block-major 512×512 4:2:0 JPEGs.

All profiles use the 64 source frequencies, resize to 256, and emit FP32
NCHW. The 224 profiles center crop after resizing. RGB-no-more models
expect [-1, 1] instead of ImageNet mean and standard deviation.
"""

from ._base import DirectDctProfile

IMAGENET_224 = DirectDctProfile(id="rgb-imagenet-224-v1")
IMAGENET_224_BICUBIC = DirectDctProfile(id="rgb-imagenet-224-bicubic-v1")
RGBNOMORE_224 = DirectDctProfile(id="rgb-rgbnomore-224-v1")
RGBNOMORE_256 = DirectDctProfile(id="rgb-rgbnomore-256-v1")
