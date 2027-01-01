# Build, test and develop

[Documentation index](README.md)

Run commands from the repository root.

## Coding and interface conventions

FastLens uses its own C++ conventions at the boundary with the FastLanes SDK.
Follow the surrounding module and format edited lines with the repository
`.clang-format`. Use `fastlens` namespaces, standard library types, header
guards, `PascalCase` types, `snake_case` functions and trailing underscores
for private members. Use structs for data records and classes for owners.
Keep existing public spellings. Python uses four spaces and `snake_case`.

| Change | Where it belongs |
| --- | --- |
| Model geometry and normalization | Define the profile in `fastlens/include/fastlens/profiles/`. Expose its ID through `fastlens/profiles/`. |
| Reader or pipeline behavior | Keep one implementation behind `fastlens.torch`. Python normalizes user arguments. The native pipeline plans reads and owns CUDA work. |
| Per-image transforms | Pass `JpegDctImageCropRequest` through planning and execution. Preserve sample order, duplicate IDs and transform metadata. |
| Storage and GPU decode | Use the installed FastLanes SDK and its memory pools. Keep JPEG and model policy in FastLens. |
| Diagnostics and tests | Keep counters in diagnostics and test probes in builds with `FASTLENS_BUILD_TESTS=ON`. |

The [API boundaries](reference/API_BOUNDARIES.md) describe the stable and
advanced surfaces. Extend the existing reader or profile when it already owns
the behavior. A new wrapper should own a resource or enforce a distinct contract.

### Checking a performance change

Run the [reader tests](#converter-and-reader-tests) for the affected path.
Compare sample IDs, tensor values and model predictions before comparing speed.
Include the public default in the comparison. Alternate Release builds on the
same idle GPU with the same SDK, dataset, order, batch size, precision and
warmup. Report individual runs and median images per second together with peak
memory. Keep host synchronization outside the timed batch loop. Check
`batch.record_stream()` and early exit when changing tensor ownership.

## Dependencies

Use an NVIDIA driver compatible with the CUDA toolkit in your build.

Install the system build dependencies:

```bash
sudo apt-get update
sudo apt-get install -y build-essential clang cmake libjpeg-dev numactl
```

FastLens requires CMake 3.22+, a C++20 compiler (Clang 13+ or GCC 11+), Make or Ninja, and libjpeg development headers.

Create and activate the environment:

```bash
conda env create -f environment.yml
conda activate fastlens
```

[`environment.yml`](../../environment.yml) installs Python 3.11 and the CUDA 12.8.1 development toolkit, including `nvcc` and Thrust/CCCL. It also installs the packages pinned in [`requirements.txt`](../../requirements.txt): PyTorch 2.11.0 and torchvision 0.26.0 for CUDA 12.8, plus the common image, model, benchmark and plotting dependencies. The paper uses CUDA 12.8 and PyTorch 2.11.

If you already have Python 3.11 and a compatible CUDA development toolkit, you can install the Python dependencies separately:

```bash
python -m pip install -r requirements.txt
```

## Install the FastLanes SDK

Use the FastLanes integration checkout with GPU support. FastLens requires
the `core` and `gpu` components of FLS 0.1.8. Build both projects with the
same CUDA toolkit and architecture. This example uses sibling repositories
and targets an H100.

```bash
export FLS_PREFIX="$(cd .. && pwd)/sdk"
cmake -S ../FastLanes -B ../build-sdk -DCMAKE_BUILD_TYPE=Release \
  -DFLS_BUILD_SHARED_LIBS=ON -DFLS_BUILD_GPU=ON \
  -DCMAKE_CUDA_COMPILER="$CONDA_PREFIX/bin/nvcc" \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ \
  -DCMAKE_CUDA_ARCHITECTURES=90 -DCMAKE_INSTALL_PREFIX="$FLS_PREFIX"
cmake --build ../build-sdk --parallel
cmake --install ../build-sdk
```

The CPU and GPU wheels also install these CMake targets in a shared
`pyfastlanes` prefix. Only the GPU wheel supplies `libFlsGpu.so.1`. Both
repositories link to that library for their device and pinned memory pools.
When using the installed wheels for a native build, set the prefix with

```bash
export FLS_PREFIX="$(python -c 'from importlib.metadata import distribution; print(distribution("pyfastlanes").locate_file("pyfastlanes"))')"
```

### Build just the CPU converter

With `pyfastlanes` installed and libjpeg development headers available, run

```bash
cmake -S . -B build-converter -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$FLS_PREFIX" -DFASTLENS_CONVERTER_ONLY=ON
cmake --build build-converter --parallel
FASTLENS_BUILD_DIR="$PWD/build-converter" python -m fastlens convert --help
```

The two native tools require neither CUDA nor Torch. The complete FastLens
Python distribution includes Torch and uses the GPU SDK for tensor reads.

## Build the three preview wheels

Use the pinned FastLanes integration checkout as a sibling of FastLens.
Build on Linux x86-64-v3 with Python 3.11, Clang, g++, CMake, Ninja,
`scikit-build-core>=0.11.3,<0.12` and `pybind11>=2.12,<2.13`. Build the CPU
wheel once. For each GPU build select a separate environment with the matching
toolkit in `CUDA_HOME`, CUDA runtime and official PyTorch 2.11.0 wheel.
Use `FLS_CUDA_VARIANT=cu128` for CUDA 12.8 or `cu130` for 13.0.
The toolkit, GPU SDK and Torch CUDA versions must agree.

```bash
export WHEELS="$(cd .. && pwd)/wheels"
export CC=/usr/bin/clang CXX=/usr/bin/clang++ CMAKE_GENERATOR=Ninja
export CMAKE_BUILD_PARALLEL_LEVEL=8
export FLS_CUDA_VARIANT=cu128
export CUDACXX="$CUDA_HOME/bin/nvcc" CUDAHOSTCXX=/usr/bin/g++
variant="$WHEELS/$FLS_CUDA_VARIANT"
mkdir -p "$variant"
python -m pip wheel --no-deps --no-build-isolation -w "$WHEELS" ../FastLanes
python -m pip install --no-index --find-links "$WHEELS" pyfastlanes==0.1.8.dev1
export CMAKE_ARGS="-DCUDAToolkit_ROOT=$CUDA_HOME"
python -m pip wheel --no-deps --no-build-isolation -w "$variant" ../FastLanes/gpu
python -m pip install --no-index --find-links "$WHEELS" --find-links "$variant" \
  "pyfastlanes-gpu==0.1.8.dev1+$FLS_CUDA_VARIANT"
python -m pip wheel --no-deps --no-build-isolation -w "$variant" .
```

For offline installation, place NumPy, the matching Torch, CUDA runtime and their
dependencies in the selected directory. Test the [installation](../../README.md#requirements-and-installation)
in a clean environment outside both checkouts. Mixing both CUDA directories
can cause pip to pick a different local version. Pip cannot detect the driver
from the wheel tag.

The native CI job takes the integration repository and its pinned commit
from `FLS_SDK_REPOSITORY` and `FLS_SDK_REVISION`. The GPU job runs
on a trusted runner with CUDA toolkits under `/usr/local/cuda-12.8` and
`/usr/local/cuda-13.0`. Set `FLS_WHEELS` to the local wheel directory with
the pinned SDK, build dependencies, PyTorch and the matching torchvision,
NumPy and Pillow test dependencies. The job builds FastLens locally, then
installs and tests the wheel outside the checkout.

Dispatch the workflow with `run_gpu` for a candidate. Set the repository
variable `FLS_GPU_CI=true` to also test pushes to `fastlens` and
`simulate/fastlens`. The weekly schedule only runs when the workflow is
on the default branch. Pull requests never trigger the self-hosted job.
Each toolkit archives the installed packages, mandatory test log and a
four-image warm reader measurement. The latter reports the median of five
trials after warmup. Set `FLS_READER_MIN_IPS_CU128` or
`FLS_READER_MIN_IPS_CU130` in images/s to enforce a measured minimum for
that runner. Both limits are unset by default. This check times selected
reads and excludes model inference.

## Build and smoke test

With the `fastlens` environment active, build and run the smoke tests:

```bash
./scripts/build.sh \
  -DCMAKE_PREFIX_PATH="$FLS_PREFIX" \
  -DCMAKE_CUDA_COMPILER="$CONDA_PREFIX/bin/nvcc" \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ \
  -DCMAKE_CUDA_ARCHITECTURES=90
./scripts/smoke_test.sh
```

For a toolkit installed outside Conda, set `CMAKE_CUDA_COMPILER` to its `nvcc` path.
Select a CUDA-supported host compiler with `CMAKE_CUDA_HOST_COMPILER`.
Architectures 89 and 90 correspond to RTX 4090 and H100; select the architecture of your GPU on other hardware.

For a C++-only build without PyTorch or tests:

```bash
cmake -S . -B build-native -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$FLS_PREFIX" \
  -DBUILD_TESTING=OFF -DFASTLENS_BUILD_TESTS=OFF -DFASTLENS_BUILD_TORCH=OFF
cmake --build build-native --parallel
```

Additional build options:

- `FASTLENS_BUILD_DIR` selects a different build directory used by `build.sh`; documentation examples use `build/`.
- `CMAKE_BUILD_PARALLEL_LEVEL` controls parallel build jobs.
- CMake looks for GoogleTest locally and otherwise downloads v1.18.0 for tests. For an offline build, pass `-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=/path/to/googletest`.

DALI, FFCV, CoorDL, L3 and the RGB-no-more `dct_manip` extension have additional setup steps in the [benchmark guides](../benchmarks/README.md).

## Converter and Reader tests

Converter checks (native tests require Pillow and the built tools; CPU tests do not):

```bash
python -B -m unittest fastlens.tests.test_cli fastlens.tests.test_annotations -v
FASTLENS_REQUIRE_NATIVE_TESTS=1 python -B -m unittest fastlens.tests.test_cli_native.NativeCliTests -v
ctest --test-dir build --output-on-failure -LE nightly -R 'FastLensConverter|FastLensConvertedStore|JpegDctExactVerifier|JpegDctBlockMajorAccess'
```

To measure row group reads on a block-major or image-major partition, run
`build/fastlens/tools/jpeg_dct/fastlens_jpeg_dct_tool --benchmark-rowgroup-read STORE/partitions/000000.container --repeats 5`.
Each repeat times only the payload reads. The byte and read counts exclude
metadata and row groups with no payload.

The converter suites do not require PyTorch. `FastLensConvertedStoreTorchPython`
is registered separately when `FASTLENS_BUILD_TORCH=ON` and the native tools are
enabled. It requires the built extension and skips GPU execution when no CUDA
device is available (CTest reports it as skipped). GPU CI must set the existing
`FASTLENS_REQUIRE_CUDA_SMOKE=1` strict mode so missing CUDA fails the test. The
test uses distinct constant Y/Cb/Cr images with different quantizers and an
independent analytic DCT reference to check tensor values and image-ID ordering,
including cross-shard batches.

The native suite includes 17 mixed-geometry images with partitions of 8. A separate
nightly-labelled canary converts 1025 images with the default partition size of
1024 and checks the full source comparison, indexes, and boundary image reads:

```bash
ctest --test-dir build --output-on-failure -R '^FastLensConverterDefaultPartitionCanary$'
FASTLENS_REQUIRE_CUDA_SMOKE=1 ctest --test-dir build --output-on-failure -R '^FastLensConvertedStoreTorchPython$'
```

`FastLensPipelineFacadePython` covers the Python pipeline contract without a GPU
or the Torch extension. `FastLensDirectDctLifetimeTorchPython` uses a small generated
JPEG store to check tensor ownership, pending consumer streams, legacy lifetime
support, and metrics completion. It uses
the private `_fastlens_test_consumer` module, which is built only for testing.
The same strict CUDA setting applies to this suite.

```bash
FASTLENS_REQUIRE_CUDA_SMOKE=1 ctest --test-dir build --output-on-failure \
  -R 'FastLensPipelineFacadePython|FastLensDirectDctLifetimeTorchPython'
```

The optional native scheduler comparison probe can be built with
`cmake --build build --target _fastlens_phase2_native_ab`.
The runtime no-D2H check also enforces asynchronous submission; it scans native
runtime paths, leaving test reference calculations free to inspect CPU values.

## Test labels

The smoke script checks the public API, package consumption and Torch import. The default build also provides the following test groups:

```bash
ctest --test-dir build -L public-api --output-on-failure
ctest --test-dir build -L fastlens-cpu --output-on-failure --parallel 8
ctest --test-dir build -L fastlens-gpu --output-on-failure
```

GPU tests require a working CUDA device. Some integration tests also require local datasets, as documented in the corresponding test setup.

The native tensor tests require the CUDA toolkit. The converter-only build works with the CPU SDK.

## Documentation checks

Run the documentation checks without CUDA or third-party Python packages:

```bash
python -B -m unittest fastlens.tests.test_documentation -v
```

`FastLensDocumentationPython` runs the same checks through CTest. It validates
relative Markdown links against publishable files and directories, heading
anchors, introductory Python syntax, and specific internal-session phrases,
machine GPU UUIDs and dated temporary paths. Manuscript build notes retain
provenance; their relative links are still checked.
External URLs are not fetched by this check.

`FastLensConvertedStoreTorchPython` also executes the reader examples extracted
from the root README, architecture guide and Direct-DCT guide against a generated
four-image Store. Only data and extension paths are replaced for the fixture.
Use the strict CUDA command above to validate these examples on a GPU.

## C++ interface

FastLens also provides native C++ APIs:

- `<fastlens/stable.hpp>` for reading and decompressing compressed tables (`FastLens::core`).
- `<fastlens/advanced/direct_dct.hpp>` for GPU-resident DCT batches (`FastLens::jpeg_dct_device`).

```cpp
#include <fastlens/stable.hpp>

int main() {
    fastlens::Reader reader("fastlens/data/example-fastlens/partitions/000000.container");
    fastlens::DecompressOptions options;
    options.write_output = true;
    options.scope = fastlens::TableDecompressionScope::WholeTable;
    fastlens::Table table = reader.decompress(options);
    return table.empty() ? 1 : 0;
}
```

The materialized table API supports `int8_t` and `int16_t` columns. Rowgroup and column views refer to storage owned by the `Table`, so the table must remain alive while these views are in use.

For DCT batches that remain on the GPU, use the Direct-DCT interface instead of materializing a CPU table.

See [fastlens/examples/](../examples/) for complete CMake examples.

### API compatibility

See [API stability](reference/API_STABILITY.md) for compatibility and deprecation
policy, and [API boundaries](reference/API_BOUNDARIES.md) for stable, advanced and
diagnostic interfaces.
