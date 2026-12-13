# FastLens

**FastLanes for High-Throughput AI Image Pipelines**

FastLens is a GPU-oriented image input system that combines selective compressed
storage, compressed host-to-device transfer, GPU decoding, and direct construction
of model-ready PyTorch tensors. It targets DCT-domain image training and inference,
where a model can consume representations derived from JPEG coefficients without
reconstructing RGB pixels. RGB output profiles feed conventional pretrained
models using the same compressed store.

This is the anonymous research artifact accompanying the
[FastLens paper](docs/paper/outputs/fastlens-final.pdf). The implementation lives
in `fastlens/` within the FastLanes repository. All commands below run from the
**repository root**, which contains the top-level `CMakeLists.txt`.

## How it works

```text
Offline preparation
  JPEG images -> quantized DCT coefficients + image metadata
              -> cross-image block-major FastLanes storage

Online input pipeline
  sample IDs + spatial transforms + source-frequency selection
    -> dependency-aware selection of compressed vectors
    -> selective reads and compressed host-to-device transfer
    -> mixed-dispatch GPU decoding
    -> direct tensor construction in logical sample order
    -> PyTorch model
```

- **Select before reading and decoding.** A cross-image block-major layout groups
  corresponding spatial blocks across images and stores DCT frequencies as
  columns. The planner maps spatial and frequency requests to compressed vectors,
  including the auxiliary data and referenced columns needed to decode them.
- **Keep transfers compressed.** The CPU plans and stages selected data; CUDA
  kernels decode heterogeneous FastLanes expressions through mixed dispatch.
- **Construct the requested tensors directly.** GPU kernels apply profile-specific
  geometry and numerical processing to decoded coefficients, avoiding full RGB
  reconstruction and unnecessary intermediate grids.
- **Preserve training locality.** Asynchronous preparation separates physical read
  order from model-visible sample order. The training policy shuffles partitions
  and samples within preparation pools, with partition-shared crops and
  per-sample augmentation.

Selection operates at the format's vector granularity, so physical reads can
include values beyond the logical request. Source-frequency selection is also
separate from output-channel selection: resizing can require source frequencies
that are absent from the final model tensor. Reducing source frequencies can
change model inputs and must match the model's preprocessing contract.

## Results reported in the paper

The matched DCT comparison uses the same source data, DCT model, and numerical
semantics for FastLens and the PyTorch DCT baseline. Across seven workloads on
ImageNet-1K, the paper reports these average speedups (§6.2.1):

| GPU | Training | Inference |
| --- | ---: | ---: |
| NVIDIA RTX 4090 | 3.80× | 6.17× |
| NVIDIA H100 | 4.20× | 7.95× |

The evaluation uses CUDA 12.8 and PyTorch 2.11. These are workload-specific
results, not expected speedups for every model or machine. The RGB deployment
comparisons use different input representations and should be interpreted
separately from the matched DCT comparison.

The layout trades storage space for selective access and parallel execution:
the evaluated training store occupies 2.12× the source JPEG size (§6.3). In the
compressed-transfer ablation, H2D traffic falls by 87.7% relative to raw `int16`
transfer for the same workload (§6.4).

## Requirements and build

The instructions below target Linux with an NVIDIA GPU.

- CMake 3.22 or newer and Ninja.
- A C++20 compiler; the root build defaults to Clang and requires Clang 13 or
  newer. It also accepts GCC 11 or newer. Use a CUDA-supported host compiler.
- A CUDA development toolkit, including `nvcc`, Thrust/CCCL, and a compatible
  NVIDIA driver. CUDA 12.8 is the paper's reference version.
- The libjpeg-compatible development API (`jpeglib.h` and `libjpeg`), for example
  `libjpeg-dev` or `libjpeg-turbo8-dev`. The TurboJPEG API alone is insufficient.
- Python 3.10 or newer and CUDA-enabled PyTorch for the Python interface;
  PyTorch 2.11 is the paper's reference version.

Configure the image tools and PyTorch extension in an environment containing
those dependencies:

```bash
cmake -S . -B build-fastlens -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DFLS_BUILD_FASTLENS=ON \
  -DBUILD_TESTING=OFF \
  -DFASTLENS_BUILD_TESTS=OFF \
  -DFASTLENS_BUILD_TOOLS=ON \
  -DFASTLENS_WITH_JPEG_DCT=ON \
  -DFASTLENS_BUILD_TORCH=ON \
  -DPython3_EXECUTABLE="$(command -v python3)" \
  -DCMAKE_CUDA_ARCHITECTURES="89;90"

cmake --build build-fastlens --parallel --target \
  fastlens_cli fastlens_jpeg_dct_tool fastlens_block_major_access_tool \
  _fastlens_direct_dct
```

`89;90` builds for RTX 4090 and H100; set the architecture list for the target
GPU. CMake discovers PyTorch through the selected Python interpreter. If libjpeg
is missing, configuration disables JPEG DCT support and the requested PyTorch
extension cannot be built.

For a C++-only build, set `FASTLENS_BUILD_TORCH=OFF` and omit
`_fastlens_direct_dct` from the build targets. Optional nvCOMP comparisons require
`FASTLENS_WITH_NVCOMP=ON`; nvCOMP is not needed for the input pipeline.

## Prepare a small image dataset

Place at least four 512×512 RGB JPEG images with 4:2:0 chroma subsampling in
`data/example-jpegs/` for the examples below. This matches the source geometry of
the demonstrated model profile. Dataset resizing and JPEG preparation are
separate from the conversion command.

```bash
build-fastlens/fastlens/tools/jpeg_dct/fastlens_jpeg_dct_tool \
  --shard --out-dir data/example-fastlens \
  --preset balanced --physical-layout spatial-major \
  --shard-images 1024 --metadata-profile reconstruct \
  data/example-jpegs

build-fastlens/fastlens/tools/jpeg_dct/fastlens_block_major_access_tool \
  data/example-fastlens/manifest.bin \
  --output-dir data/example-fastlens/block_major_access_v1
```

The CLI name `spatial-major` denotes the cross-image block-major organization.
Conversion extracts the JPEG's quantized DCT coefficients and writes
`manifest.bin`, compressed `shard_*.fls` files, and `shard_*.meta.bin` metadata.
The second command builds the access indexes used by the block-major reader.
Keep these files together. To control image ID assignment, replace the input
directory with `--input-list ordered_paths.txt`, containing one JPEG path per
line in the intended order.

Check that conversion preserves the source coefficients:

```bash
build-fastlens/fastlens/tools/jpeg_dct/fastlens_jpeg_dct_tool \
  --verify-manifest data/example-fastlens/manifest.bin data/example-jpegs
```

This verifies DCT data, not byte-for-byte reconstruction of the original JPEG
container. A small dataset exercises functionality; it does not reproduce the
paper's throughput measurements.

## Use the PyTorch interface

The public API is `fastlens.torch`. A profile specifies model-facing geometry,
normalization, and tensor representation. For a source build, `module_path`
points to the directory containing the compiled extension:

```python
from fastlens.profiles.rgbnomore import VALIDATION_CENTER_CROP_512
from fastlens.torch import DirectDctReader

reader = DirectDctReader(
    "data/example-fastlens/manifest.bin",
    module_path="build-fastlens/fastlens/torch",
)

with reader.iter_batches(
    [[0, 1], [2, 3]],
    profile=VALIDATION_CENTER_CROP_512,
    coefficients=None,
) as batches:
    for batch in batches:
        print(batch.sample_ids, batch.y.shape, batch.cbcr.shape)
        # A compatible DCT model consumes batch.y and batch.cbcr on CUDA.
```

`coefficients=None` requests all 64 source coefficients. An explicit iterable,
such as `[5, 0, 2]`, preserves the requested coefficient order. The model profile
controls the output representation; this selection does not imply an arbitrary
change to the model's input shape.

The repository also provides a complete example with a small CUDA classifier:

```bash
python3 fastlens/examples/direct_dct_pipeline_demo.py \
  data/example-fastlens/manifest.bin \
  --module-path build-fastlens/fastlens/torch \
  --profile validation-center-crop-512 --batch-size 2 --steps 3
```

For CNNs, `fastlens.profiles.DctModelProfile` defines output channels, geometry,
and normalization; `DirectDctPipeline` returns the projected NCHW tensor through
`batch.projected`. Training uses `TrainingPolicy` with a dataset mapping and
`pipeline.start_epoch(epoch)`, exposing `batch.targets`. The model profile and
labels must match the chosen dataset and checkpoint. The paper's
`FastLensPipeline` listing is illustrative; the implemented Python class is
`DirectDctPipeline`.

Returned tensors retain native storage. Before consuming a batch on a different
CUDA stream, call `batch.record_stream(consumer_stream)`.

## Pretrained RGB models

The profiles in `fastlens.profiles.rgb` take 512×512 YCbCr 4:2:0 JPEGs in
the indexed block-major store prepared above. Each produces a contiguous FP32
CUDA tensor of shape `[B, 3, H, W]`. Feed `batch.projected` directly to the
unmodified pretrained model. The benchmark selects the profile by model.

| `--model` | Profile | Pillow resize | Center crop | Normalization |
| --- | --- | --- | --- | --- |
| `mobilenet_v2`, `mobilenet_v2_dctnet`, `resnet50`, `vit_b_16` | `IMAGENET_224` | Bilinear to 256 | 224 | ImageNet |
| `efficientnet_b0` | `IMAGENET_224_BICUBIC` | Bicubic to 256 | 224 | ImageNet |
| `vitti` | `RGBNOMORE_224` | Bilinear to 256 | 224 | [−1, 1] |
| `swinv2_t` | `RGBNOMORE_256` | Bilinear to 256 | Full image | [−1, 1] |

```python
import torch
from torchvision.models import ViT_B_16_Weights, vit_b_16
from fastlens.profiles.rgb import IMAGENET_224
from fastlens.torch import DirectDctPipeline

model = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1).cuda().eval()
with torch.inference_mode(), DirectDctPipeline(
    "data/example-fastlens/manifest.bin", module_path="build-fastlens/fastlens/torch",
    profile=IMAGENET_224, batch_size=2,
) as pipeline:
    for batch in pipeline.start([[0, 1, 2, 3]]):
        logits = model(batch.projected)
```

For 224 outputs, spatial selection retains the interpolation borders, giving
58×58 luma blocks and two 30×30 chroma grids per image (5,164 of 6,144 blocks).
The 256 output needs all 6,144 blocks. All profiles keep compressed host-to-device
transfer, GPU decompression and asynchronous prefetch. They require all 64
frequencies per retained block. CUDA performs
dequantization and integer IDCT, then fuses chroma interpolation, RGB conversion,
resize, optional horizontal flip and normalization. The intermediate samples
are 8-bit YCbCr. No full-size RGB image is written to global memory.

### Measuring RGB throughput

Use one JPEG path per line in manifest image-ID order. For the model runs,
paths must follow `split/wnid/file.JPEG` with all 1,000 ImageNet class
directories present. Use the same list and CPU affinity for each pipeline.
FastLens reads compressed coefficients from the store. DALI reads the
original JPEGs. DALI's mixed decoder and GPU resize can differ numerically
from Pillow.

The torchvision models use ImageNet-1K V1 weights and WNIDs sorted in
lexicographic order. The ViT-Ti and SwinV2-T models use the RGB-no-more
class IDs from `indexbase_val.csv` for both splits. Set `--rgbnomore-root`
to the upstream checkout (default `~/RGB-no-more`) and `--rgbnomore-data`
to the directory containing `indexbase_val.csv` and `checkpoints/` (default
`fastlens/data/system_rgbnomore/e2e_v2`). The two checkpoint files are
`imgnetRGBViTTi_ep300_74.1.pth` and `imgnetSwinRGB_ep300_79.0.pth`.
The pretrained SwinV2-T uses 256 inputs and window size 8 for both inference
and fine-tuning. Its full-frame input precludes a smaller decode region.

`mobilenet_v2_dctnet` uses the [DCTNet RGB adapter](benchmarks/dct_models/rgb.py)
and the paper's `mobilenetv2_1.0-0c6065bc.pth` weights. Install the upstream
DCTNet tree at `fastlens/benchmarks/dct_models/DCTNet/classification/`
and place the checkpoint under
`fastlens/data/system_rgbnomore/e2e_v2/checkpoints/mobilenetv2_rgb_official/`.
Both MV2-DCT variants share this RGB model. The separate `mobilenet_v2` benchmark
uses torchvision's `mobilenet_v2-b0353104.pth`. Both RN50-DCT variants use
the same RGB ResNet-50. Its torchvision V1 weights match the tensors in
`resnet50-19c8e357.pth`. The eFUN-DCT comparison uses EfficientNet-B0.

```bash
export PYTHONPATH="$PWD:$PWD/build-fastlens/fastlens/torch"
export DCTNET_PROFILE=mobilenet24
for model in vitti swinv2_t mobilenet_v2_dctnet resnet50 efficientnet_b0 mobilenet_v2 vit_b_16; do
  train_load=0.65
  if [[ $model == swinv2_t || $model == vit_b_16 ]]; then train_load=1.0; fi
  for backend in fastlens dali dali-roi; do
    if [[ $model == swinv2_t && $backend == dali-roi ]]; then continue; fi
    options=(--model "$model" --pipeline "$backend" --threads 16)
    python -m fastlens.benchmarks.rgb_imagenet val/manifest.bin \
      --paths val/paths.txt "${options[@]}" --mode inference --hw-decoder-load 1.0
    python -m fastlens.benchmarks.rgb_imagenet train/manifest.bin \
      --paths train/paths.txt "${options[@]}" --mode finetune --images 16384 \
      --hw-decoder-load "$train_load"
  done
done
```

The benchmark defaults to pretrained ViT-B/16. It runs one warmup pass,
synchronizes at the start and end of each timed pass, then reports three
rates and their median. Timing includes the wait for the first batch.
The default model batch size is 64. FastLens prepares up to 1,024 images at
a time and returns views in request order. DALI uses a prefetch depth of two
and either full JPEG decode or a 480×480 region aligned to JPEG macroblocks.
Only DALI uses `--threads` and `--hw-decoder-load`. A load of `1.0` requests
hardware decoding for all eligible JPEGs. The default split is `0.65`.
To measure input alone, change `--mode inference` to `--mode input` and
run once per distinct output profile and decoder configuration.

Inference defaults to FP32. Use `--precision bf16` for BF16 autocast.
Fine-tuning uses BF16 autocast, cross entropy and SGD on all parameters
(learning rate 0.0001, momentum 0.9). Each pass starts from the same
pretrained weights. Inference and fine-tuning use the same fixed transforms
in the profile table. These runs measure throughput without testing random
crops or convergence.

Run the numerical regression test with the built image tools, torchvision,
Pillow and a free GPU.

```bash
FASTLENS_BUILD_DIR=build-fastlens python -m unittest fastlens.torch.tests.test_rgb_imagenet
```

### RGB results on ImageNet-1K

We used one H100 80 GB, 16 physical Xeon Gold 5318Y cores, PyTorch 2.11,
torchvision 0.26 and DALI 2.2. Each pipeline processed the same 512×512
images in the same order with batch size 64 and TF32 disabled. All rates
are median images/s across six timed passes. We ran the configurations
in forward and reverse order, with a fresh warmup and three timed passes
per configuration in each order. Timings include the first batch and
exclude offline preparation.

**RGB input only.** The table covers all 50,000 validation images. DALI used
16 threads, `hybrid_huffman_threshold=1000000` and the indicated
`hw_decoder_load`. The last column compares FastLens to the fastest DALI
median in that row.

| Output profile | FastLens | Full 0.65 | Region 0.65 | Full 1.0 | Region 1.0 | Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `IMAGENET_224` | 21,513 | 17,899 | 16,386 | 17,066 | 16,664 | +20.2% |
| `IMAGENET_224_BICUBIC` | 22,040 | 15,695 | 16,702 | 17,339 | 17,928 | +22.9% |
| `RGBNOMORE_224` | 22,191 | 16,253 | 16,338 | 17,087 | 17,855 | +24.3% |
| `RGBNOMORE_256` | 31,938 | 17,404 | — | 17,543 | — | +82.1% |

Each FastLens profile matched its Pillow 12.1.1 reference elementwise on
all 50,000 validation images and 1,024 training images. The 224 crops decoded
252,467 of 300,019 compressed vectors and transferred 4.11 GB to the GPU
versus 33.09 GB for those vectors as dense int16. The full 256 profile
decoded all vectors and transferred 4.88 GB versus 39.32 GB as dense int16.
The original validation JPEGs totaled 2.05 GB.

**End-to-end comparison.** Each pair is FastLens / DALI. The change
columns compare throughput with DALI. Inference and top-1 accuracy use the full
50,000-image validation set with FP32. BF16 fine-tuning uses 16,384 training
images per pass. We measured throughput with fixed preprocessing and did
not evaluate convergence.

We first compared DALI full and region decode where applicable, with
hardware decoder loads of 0.65 and 1.0. The ViT-B/16 FP32 screening used
8,192 images. We then reran each workload's fastest DALI setting alongside
FastLens on the same image list. For inference we used 1.0 throughout,
with region decode for ResNet-50 and EfficientNet-B0. For fine-tuning we
used 1.0 for SwinV2-T and ViT-B/16 and 0.65 for the other models, with
region decode for ResNet-50, torchvision MobileNetV2 and ViT-B/16. All
remaining cases used full decode.

| Pretrained RGB model | Top-1 (%) | Inference (images/s) | Change | Fine-tuning (images/s) | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| ViT-Ti | 74.100 / 74.102 | 5861.5 / 5736.0 | +2.19% | 1558.7 / 1602.0 | -2.70% |
| SwinV2-T | 79.006 / 78.958 | 1284.1 / 1274.9 | +0.72% | 725.7 / 726.6 | -0.12% |
| MobileNetV2 (DCTNet) | 70.746 / 70.772 | 7690.5 / 7504.1 | +2.48% | 1962.7 / 2012.5 | -2.47% |
| ResNet-50 | 74.784 / 74.856 | 2357.3 / 2313.6 | +1.89% | 1865.1 / 1864.5 | +0.03% |
| EfficientNet-B0 | 76.774 / 76.772 | 5926.2 / 5885.1 | +0.70% | 1618.9 / 1583.6 | +2.22% |
| MobileNetV2 (torchvision) | 70.300 / 70.334 | 7683.9 / 7511.1 | +2.30% | 1984.0 / 2013.3 | -1.45% |
| ViT-B/16 | 80.562 / 80.564 | 807.1 / 804.7 | +0.30% | 1370.3 / 1375.0 | -0.34% |

The first five models cover all seven RGB counterparts in Table 1 of the
paper. FastLens reproduced the reported RGB top-1 accuracies to two decimal
places except for ViT-Ti (74.10% here and 74.09% in Table 1). The two
pipelines differed by at most 0.072 percentage points in this run.

Higher input throughput yielded smaller changes once model execution was
included. Inference medians were 0.30–2.48% higher with FastLens. Small
differences such as the ViT-B/16 result were within run-to-run variation.
Fine-tuning ranged from 2.70% slower to 2.22% faster than DALI.

To check sensitivity to pass length we repeated the three fine-tuning
comparisons with an absolute difference over 2%, using `--images 65536`
and the same DALI settings. ViT-Ti ran at 1582.0 / 1641.0 images/s
(−3.59%), MobileNetV2 (DCTNet) at 2001.7 / 1987.0 (+0.74%) and
EfficientNet-B0 at 1639.4 / 1623.6 (+0.97%). The MobileNetV2 result
changed direction with the longer pass.

For the original DCT paths, we alternated the base (`016db4a`) and RGB-enabled
builds on 32,768 validation images. The first 64 outputs matched elementwise for
both profiles. Median throughput changed from 13,929 to 13,943 images/s for
the ViT center crop and from 8,579 to 8,603 images/s for the 24-channel
56×56 CNN projection.

## C++ interface

Use `<fastlens/fastlens.hpp>` for table decompression, or
`<fastlens/direct_dct.hpp>` for GPU-resident DCT batches. The public CMake targets
are `FastLens::core` and `FastLens::jpeg_dct_device`, respectively.

```cpp
#include <fastlens/fastlens.hpp>

int main() {
    fastlens::Reader reader("data/example-fastlens/shard_000000.fls");
    fastlens::DecompressOptions options;
    options.write_output = true;
    options.scope = fastlens::TableDecompressionScope::WholeTable;
    fastlens::Table table = reader.decompress(options);
    return table.empty() ? 1 : 0;
}
```

The materialized table API supports `int8_t` and `int16_t` columns. Rowgroup and
column views borrow storage from their owning `Table`. This API materializes
host-accessible results; use the Direct-DCT interface for model inputs that stay
on the GPU. Complete CMake consumers are in `fastlens/examples/`.

## Reproduce the paper

The experiment entry points in `fastlens/benchmarks/paper/` follow §§6.2–6.5 of
`fastlens-final.pdf`. Retained CSV/JSON results are under
`fastlens/benchmarks/paper/results/`.

To redraw the paper's ten plots from the retained results:

```bash
python3 -m fastlens.benchmarks.paper.reproduce figures
```

This requires the plotting dependencies, including NumPy and Matplotlib, but no
GPU, dataset, native build, or model checkpoint. Outputs go to
`results/reproduced/paper/figures/`. It redraws recorded measurements; it does
not collect new measurements.

For fresh experiments, the runner builds the native benchmark targets and
provides per-experiment help and command previews:

```bash
python3 -m fastlens.benchmarks.paper.reproduce build
python3 -m fastlens.benchmarks.paper.section_6_2_1.matched_dct.run --help
python3 -m fastlens.benchmarks.paper.section_6_2_1.matched_dct.run run --dry-run
```

| Paper section | Experiment directory under `fastlens/benchmarks/paper/` |
| --- | --- |
| §6.2.1: matched DCT training and inference | `section_6_2_1/matched_dct/` |
| §6.2.2: selected frequencies and compact inputs | `section_6_2_2/shape_preserving_selection/`, `section_6_2_2/compact_input/` |
| §6.2.3–6.2.5: deployment, resident reference, convergence | `section_6_2_3/deployment/`, `section_6_2_4/resident_training/`, `section_6_2_5/training_convergence/` |
| §6.3: storage and transfer volume | `section_6_3/storage/`, `section_6_3/h2d_traffic/` |
| §6.4: projection, staging, transfer, tensor construction | `section_6_4/projection_and_staging/`, `section_6_4/compressed_transfer_and_tensor/` |
| §6.5: locality and constrained read bandwidth | `section_6_5_1/block_major_locality/`, `section_6_5_2/read_bandwidth/` |

Each experiment directory has a `run.py` module with `--help`. Fresh measurements
require ImageNet data, prepared stores, model checkpoints, and the dependencies
for the selected baselines. The benchmark Python environment also uses
`torchvision`, NumPy, Pillow, `einops`, `psutil`, and Matplotlib. DALI, FFCV, CoorDL,
and L3 are needed for their respective comparisons; JPEG-B8 measurements require
the RGB-no-more `dct_manip` extension, and transfer diagnostics use Nsight Systems.

Some full-population inference and H2D replay experiments additionally require
prediction and execution-reference artifacts that are **not included** in the
small plotting tables. Those experiments cannot be reproduced from the CSVs
alone. Run timed measurements on an otherwise idle GPU and retain the protocol
of the selected experiment; dry-run output is not a completed experiment.

## Tests

For a separate test build, enable FastLens testing through the root option,
which also arranges the GoogleTest dependency:

```bash
cmake -S . -B build-fastlens-tests -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DFLS_ENABLE_FASTLENS_TESTING_AND_BENCHMARKING=ON \
  -DBUILD_TESTING=ON \
  -DFASTLENS_BUILD_TESTS=ON \
  -DFASTLENS_BUILD_BENCHMARKS=OFF \
  -DFASTLENS_BUILD_TOOLS=ON \
  -DFASTLENS_WITH_JPEG_DCT=ON \
  -DCMAKE_CUDA_ARCHITECTURES="89;90"
cmake --build build-fastlens-tests --parallel
ctest --test-dir build-fastlens-tests -L public-api --output-on-failure
ctest --test-dir build-fastlens-tests -L fastlens-cpu --output-on-failure
ctest --test-dir build-fastlens-tests -L fastlens-gpu --output-on-failure
```

CUDA tests need a working device, and some reader/integration tests also need
local datasets. Missing prerequisites can cause tests to skip; a skipped test
does not establish GPU correctness. The CUDA toolkit is required to configure
this component even when only CPU tests are selected.

## Source layout

| Path within `fastlens/` | Purpose |
| --- | --- |
| `include/fastlens/` | Public C++ API |
| `src/format/`, `src/core/` | Storage descriptors, readers, expression planning |
| `src/engine/`, `src/codecs/`, `src/cuda/` | Worksets, codecs, GPU execution, memory management |
| `src/direct_dct/` | Direct-DCT runtime and native pipeline |
| `torch/`, `profiles/` | PyTorch interface and model input profiles |
| `tools/` | Dataset conversion, access indexes, CLI |
| `examples/`, `tests/` | Usage examples and correctness checks |
| `benchmarks/paper/` | Paper reproduction entry points and retained results |
