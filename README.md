# FastLens

Code and experiments for **[FastLens: FastLanes for High-Throughput AI Image Pipelines](fastlens/docs/paper/outputs/fastlens.pdf)**.

FastLens is a GPU-oriented image input system that combines storage-level spatial and frequency selection, compressed host-to-device transfer, GPU-native decoding, and direct construction of model-ready tensors. It stores JPEG DCT coefficients in a compressed columnar representation and supplies DCT-domain training and inference workloads through a PyTorch-compatible pipeline.

## Key results

The paper compares FastLens with a PyTorch DCT baseline on seven ImageNet-1K workloads using matched data, models and numerical semantics (§6.2.1). Each workload contributes the median of three paired throughput ratios. The table weights the seven workloads equally.

| GPU | Phase | Arithmetic mean | Geometric mean | Median |
| --- | --- | ---: | ---: | ---: |
| NVIDIA RTX 4090 | Training | 3.80× | 2.58× | 2.10× |
| NVIDIA H100 | Training | 4.20× | 3.09× | 2.37× |
| NVIDIA RTX 4090 | Inference | 6.17× | 3.16× | 2.91× |
| NVIDIA H100 | Inference | 7.95× | 3.51× | 3.05× |

Workload choice matters. On H100, [inference speedups](fastlens/benchmarks/paper/results/section_6_2_1_matched_dct.csv) range from 1.005× for ResNet24 to 24.42× for MobileNet32.

FastLens also achieves 99.1% of GPU-resident training throughput on average. The evaluated training store uses 2.12× the space of the source JPEGs, while compressed transfer reduces H2D traffic by 87.7% compared with transferring raw `int16` coefficients.

These results are from the matched DCT evaluation. RGB deployment comparisons use different input representations and are reported separately.

See the [published tables](fastlens/benchmarks/paper/results/README.md) for individual measurements and aggregation details.

## How it works

FastLens combines three components:

- **Compressed image format and projection pushdown (§4.1).** A cross-image block-major layout groups corresponding spatial blocks across images and stores DCT frequencies as columns. Dependency-aware planning maps spatial and frequency requests to compressed vectors, including the referenced columns and auxiliary data required for decoding.
- **GPU-native compressed processing (§4.2).** The CPU plans and stages selected compressed data. A mixed-dispatch FastLanes decoder handles heterogeneous encodings on the GPU, preserving compression throughout host-to-device transfer.
- **Selection-preserving input pipeline (§4.3 and §5).** Locality-aware asynchronous scheduling separates physical reads from model-visible sample order. GPU kernels directly construct model-ready tensors from selected coefficients, with the geometry and augmentation required by the model profile.

```text
Offline: JPEG images -> quantized DCT coefficients + metadata
                     -> cross-image block-major compressed storage

Online:  sample IDs + spatial/frequency requests
         -> dependency-aware projection -> selective compressed reads
         -> compressed H2D transfer -> mixed-dispatch GPU decoding
         -> direct tensor construction -> PyTorch model
```

The CPU handles selection planning and data staging, while GPU kernels handle decompression and tensor construction.

Release v1 defaults to **Block-major**, which groups corresponding blocks
across images. Select **Image-major** with `--layout image-major` to store each
image in its own sequence of vectors. Both layouts use a manifest and one
container per partition. See the [conversion guide](fastlens/docs/guides/CONVERSION.md)
and [format specification](fastlens/docs/spec/README.md).

## Requirements and installation

The local Linux preview has three packages. Choose one CUDA directory for
each environment. Both directories use the same CPU wheel.

| Install | What it provides |
| --- | --- |
| `pyfastlanes` | Python bindings, CPU library, headers and `FLS::core` |
| `pyfastlanes[gpu]` | Adds `pyfastlanes-gpu` with `FLS::gpu` and the matching CUDA runtime |
| `pyfastlanes[fastlens]` | Adds `pyfastlanes-fastlens` with the GPU SDK, PyTorch, NumPy, converter, reader and training pipeline |

For the local wheels use CPython 3.11 on Linux x86-64-v3 (AVX2 and FMA),
`libjpeg.so.8` and a driver compatible with the selected CUDA release.
The GPU packages target SM 80, 89, 90 and 120, with compute 80 PTX. Use
`cu128` with PyTorch 2.11.0+cu128 or `cu130` with PyTorch 2.11.0+cu130.
The driver must support the selected device and, for PTX, its JIT compiler.

Set `WHEELS` to the directory containing the CPU wheel and the CUDA
subdirectories with all dependencies. Run outside the source checkout.

```bash
export FLS_CUDA_VARIANT=cu128
python -m pip install --no-index --only-binary=:all: --find-links "$WHEELS" \
  --find-links "$WHEELS/$FLS_CUDA_VARIANT" "pyfastlanes[fastlens]"
fastlens --help
```

Conversion and inspection need no GPU. To compile the two tools with just
the CPU SDK and libjpeg, see [Development](fastlens/docs/DEVELOPMENT.md).
On Linux the reader uses `io_uring` for batched reads when available.
If the kernel lacks it or the container denies setup, positioned reads
preserve the result and can affect throughput.

## Quick start

### Convert JPEGs

Four [bundled photographs](fastlens/data/example-jpegs/README.md) already meet the
512×512 RGB, 4:2:0 requirements of the tensor example. Run from the repository root.

```bash
python -m fastlens convert fastlens/data/example-jpegs \
  --output fastlens/data/example-fastlens --verify full
python -m fastlens convert --help
```

Conversion preserves original quantized DCT coefficients and their metadata.
It does not resize images or re-encode JPEGs, and the Store may be larger than
its source JPEGs. Directory inputs use sorted relative paths by default.
`--verify full` compares every image's coefficients, geometry, sampling and
quantization tables with the source before publication.

### Inspect the Store

```bash
python -m fastlens inspect fastlens/data/example-fastlens
```

A published Store contains `manifest.bin` and `partitions/*.container`, with
optional `annotations/` and removable `conversion/` records. Inspection checks
structure, metadata, indexes and source-order bindings; it does not checksum
all FLS payload bytes. Details are in [Store format](fastlens/docs/spec/STORE.md).

### Read DCT tensors

```python
from fastlens.profiles.rgbnomore import VALIDATION
from fastlens.torch import DirectDctReader

reader = DirectDctReader("fastlens/data/example-fastlens/manifest.bin")
with reader.iter_batches([[0, 1]], profile=VALIDATION) as batches:
    for batch in batches:
        print(batch.sample_ids, batch.y.shape, batch.cbcr.shape)
```

This profile requires compatible JPEG geometry and produces CUDA inputs for a
compatible DCT model. It is not an automatic input adapter for arbitrary RGB
models. See [Direct-DCT data loading](fastlens/docs/guides/DIRECT_DCT.md) for pipelines,
profiles, labels and CUDA stream ownership.

## Documentation

Contributors can start with [coding and interface conventions](fastlens/docs/DEVELOPMENT.md#coding-and-interface-conventions).

The [documentation index](fastlens/docs/README.md) provides reading paths for
using FastLens, understanding layouts, integrating APIs, modifying the runtime
and reproducing experiments. Continue from this Quickstart with
[Conversion](fastlens/docs/guides/CONVERSION.md) and
[Direct-DCT data loading](fastlens/docs/guides/DIRECT_DCT.md).

## Reproduce the paper

Start with the [paper reproduction guide](fastlens/benchmarks/paper/README.md)
and [reference preparation](fastlens/benchmarks/paper/REBUILDING_REFERENCES.md).
They define the datasets, class mappings, checkpoints, baseline dependencies and
measurement protocols. Published tables are linked under [Key results](#key-results).

```bash
python -m fastlens.benchmarks.paper.reproduce build
python -m fastlens.benchmarks.paper.section_6_2_1.matched_dct.run --help
```

Full experiments require prepared ImageNet data and model checkpoints. To redraw
the published plots using included measurements, without a GPU or dataset:

```bash
python -m fastlens.benchmarks.paper.reproduce figures
```

## Testing

[Development](fastlens/docs/DEVELOPMENT.md#converter-and-reader-tests) describes CPU/native checks,
strict GPU tests and the Quickstart integration tests.

## Repository layout

The [architecture guide](fastlens/ARCHITECTURE.md#source-organization) maps the
implementation packages; the [benchmark index](fastlens/benchmarks/README.md)
separates paper experiments, baseline implementations and development tools.

## License

See [LICENSE](LICENSE) for the FastLens license. The separately installed
FastLanes SDK is distributed under its own license.
