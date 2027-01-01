# Direct-DCT data loading

[Documentation index](../README.md)

The Python API is available through `fastlens.torch`. Run commands from the
repository root with a compiled Torch extension and a working CUDA device.
Prepare at least four 512×512 RGB, 4:2:0 JPEGs using the
[Converter](CONVERSION.md) for these examples. The DCT reader and training
pipeline accept both Block-major and Image-major stores.

## Reader and pipeline

```python
from fastlens.profiles.rgbnomore import VALIDATION
from fastlens.torch import DirectDctReader

reader = DirectDctReader(
    "fastlens/data/example-fastlens/manifest.bin",
    module_path="build/fastlens/torch",
)

with reader.iter_batches(
    [[0, 1], [2, 3]],
    profile=VALIDATION,
    coefficients=None,
) as batches:
    for batch in batches:
        print(batch.sample_ids, batch.y.shape, batch.cbcr.shape)
        # A compatible DCT model consumes batch.y and batch.cbcr on CUDA.
```

`module_path` points to the compiled PyTorch extension. The profile determines the input geometry, normalization, and tensor representation expected by the model.

Use `VALIDATION` for arbitrary subsets, reordered IDs and batches crossing
shards. For 512×512 Block-major input, use `VALIDATION_CENTER_CROP_512` for
the scheduled 28×28 luma grid or `SWINV2_BLOCK_MAJOR_VALIDATION` for the
32×32 SwinV2 grid. Both are available from `fastlens.profiles.rgbnomore`.

Pass model batches directly to `reader.iter_batches()` or `pipeline.start()`.
With the default two output slots, consecutive batches covering complete
shards in ascending order can share a decoded shard. A batch may cross a
boundary if it starts at most one new shard and fits alongside the previous
batch. The first batch using a shard reports its read bytes. Subsequent views
of that shard report no additional reads. A view keeps its entire decoded
shard in GPU memory, so peak memory can exceed that of individual batch reads.
Release consumed batches and their tensors as you iterate.

For example, pass groups of 50 consecutive IDs covering the full store for
SwinV2. FastLens handles the split at image 1024 internally. Incomplete,
reordered or repeated IDs use the profile's ordinary read path. The fixed
center-crop schedule requires complete, ordered shards.

By default, `coefficients=None` reads all 64 source DCT coefficients. You can also request specific frequencies:

```python
coefficients=[5, 0, 2]
```

For CNN workloads, `DctModelProfile` defines the output channels, geometry, and normalization. `DirectDctPipeline` then exposes the projected NCHW tensor as `batch.projected`.

For RGB inference on Block-major stores, choose a profile from `fastlens.profiles.rgb`.
These profiles require 512×512 4:2:0 JPEGs and all 64 frequencies. They reconstruct
RGB on CUDA, resize to 256 and return FP32 NCHW values in `batch.projected`.
The 224 variants take a center crop. Horizontal flips are supported.

| Profile | Output |
| --- | --- |
| `IMAGENET_224` | Bilinear resize and ImageNet normalization |
| `IMAGENET_224_BICUBIC` | Bicubic resize and ImageNet normalization |
| `RGBNOMORE_224`, `RGBNOMORE_256` | Bilinear resize with values in [-1, 1] |

The asynchronous pipeline accepts the same DCT profiles as the reader.

```python
from fastlens.profiles.rgbnomore import VALIDATION
from fastlens.torch import DirectDctPipeline

with DirectDctPipeline(
    "fastlens/data/example-fastlens/manifest.bin",
    profile=VALIDATION,
    batch_size=2,
    module_path="build/fastlens/torch",
) as pipeline:
    for batch in pipeline.start([[0, 1], [2, 3]]):
        print(batch.sample_ids, batch.y.shape, batch.cbcr.shape)
```

Training uses `TrainingPolicy` with a dataset mapping. Call `pipeline.start_epoch(epoch)` to start an epoch; training batches provide labels through `batch.targets`.

Batches retain their underlying CUDA storage. If a batch is consumed on another CUDA stream, call `batch.record_stream(consumer_stream)` before using it there.

A complete example with a small CUDA classifier is included:

```bash
python3 fastlens/examples/direct_dct_pipeline_demo.py \
  fastlens/data/example-fastlens/manifest.bin \
  --module-path build/fastlens/torch \
  --profile validation --batch-size 2 --steps 3
```

See the [architecture guide](../../ARCHITECTURE.md) and
[DCT augmentation semantics](DCT_AUGMENTATIONS.md) for details.

## Labels and classification

The existing tiny classifier demo can use real integer labels for evaluation
or training smoke checks (the input geometry must satisfy the chosen DCT profile):

```bash
python fastlens/examples/direct_dct_pipeline_demo.py ./train_store/manifest.bin \
  --module-path ./build/fastlens/torch --annotations --num-classes 1000 \
  --batch-size 32 --steps 3
# Add --train-smoke to run CrossEntropy backward and optimizer steps.
```

This demonstrates label alignment with a freshly initialized tiny model; its
loss is not a pretrained ImageNet accuracy result. In application code, validate
the sidecar once, then gather labels by the physical IDs returned by the reader:

```python
from pathlib import Path
import torch
from fastlens.annotations import load_annotations

samples, metadata = load_annotations(Path("train_store"))
# For classification, first check integer labels against your model's class range.
labels_by_id = torch.tensor([sample["label"] for sample in samples],
                            dtype=torch.long, device="cuda")
for batch in batches:  # Your DirectDctReader iterator; IDs may be nonsequential.
    ids = torch.tensor(batch.sample_ids, dtype=torch.long, device="cuda")
    targets = labels_by_id[ids]
    loss = torch.nn.functional.cross_entropy(model(batch.y, batch.cbcr), targets)
```

The sidecar format is documented in [Annotations](ANNOTATIONS.md). Native
manifest inputs and the published Store boundary are described in
[Store format](../spec/STORE.md).
