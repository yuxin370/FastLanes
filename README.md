# FastLanes SDK 与 FastLens 发布预览 · 第三方审查与使用教程

本分支只放教程和[可运行的示例](examples)。两份源码来自同一公开 fork 的两个分支，按两个独立项目使用。**先安装 FastLanes，再让 FastLens 通过 `find_package` 消费它。** 本次固定的是模拟集成版本，未发布到 PyPI，也不代表上游 PR 已合入。

| 你要做的事 | 按顺序阅读 | 需要 GPU |
| --- | --- | --- |
| Review 代码、判断合并边界 | [1 取代码](#checkout) → [2 审查路线](#review) → [9 验收](#checks) | 否，运行 GPU 测试时需要 |
| 只用 CPU Python、C++ 或 JPEG 转换工具 | [1](#checkout) → [3 环境](#env) → [4 CPU](#cpu) | 否 |
| 原生 C++ SDK，独立于 Python wheel | [1](#checkout) → [3](#env) → [5 CMake](#native) → [9](#checks) | 运行 GPU 示例时需要 |
| 从源码构建并体验三个 Python 包 | [1](#checkout) → [3](#env) → [4.1 CPU wheel](#cpu) → [6 GPU 和 FastLens wheel](#wheels) → [7 转换](#convert) → [8 读取与训练](#python) | 读张量和训练时需要 |

只需仓库内的四张样图。以下命令使用 Bash，在同一个终端执行。每个路线都从工作目录 `$ROOT` 开始。需要重跑转换时使用新的输出目录。

<a id="checkout"></a>
## 1　取到同一组代码

| 本地目录 | 公开分支 | 本次审查的提交 | 本分支的比较起点 |
| --- | --- | --- | --- |
| `FastLanes/` | [simulate/sdk](https://github.com/yuxin370/FastLanes/tree/simulate/sdk) | [aec9dd4](https://github.com/yuxin370/FastLanes/tree/aec9dd41b0f0451f72632faeda82166e2a1108c9) | `9162863`，模拟合并前的上游 dev |
| `FastLens/` | [simulate/fastlens](https://github.com/yuxin370/FastLanes/tree/simulate/fastlens) | [32b48c0](https://github.com/yuxin370/FastLanes/tree/32b48c0e38b4108a413c119f0f8584d9d2f2f0e5) | `5586851`，双布局与 SDK 接入前的 Release v1 |
| `kit/` | [simulate/review](https://github.com/yuxin370/FastLanes/tree/simulate/review) | 本教程与示例 | 独立文档分支 |

```bash
export ROOT="$HOME/fastlens-check"
mkdir -p "$ROOT"
cd "$ROOT"
URL=https://github.com/yuxin370/FastLanes.git
SDK=aec9dd41b0f0451f72632faeda82166e2a1108c9
LENS=32b48c0e38b4108a413c119f0f8584d9d2f2f0e5
git clone --single-branch --depth 1 -b simulate/review "$URL" kit
git clone --single-branch --depth 12 -b simulate/sdk "$URL" FastLanes
git clone --single-branch --depth 12 -b simulate/fastlens "$URL" FastLens
git -C FastLanes switch --detach "$SDK"
git -C FastLens switch --detach "$LENS"
git -C FastLanes rev-parse HEAD
git -C FastLens rev-parse HEAD
```

核对末两行分别等于 `$SDK` 和 `$LENS`。若以后分支前移导致浅克隆找不到固定提交，在对应目录执行 `git fetch --depth 12 origin <完整提交号>` 后再切换。两个源码目录不能互相覆盖，直接比较两个分支头会把项目结构差异混进功能变更。

<a id="review"></a>
## 2　怎样 review

### 2.1 先建立两个可读的 diff

```bash
cd "$ROOT"
git -C FastLanes log --first-parent --oneline --reverse 9162863..HEAD
git -C FastLens  log --first-parent --oneline --reverse 5586851..HEAD
git -C FastLanes diff --check 9162863 HEAD
git -C FastLens  diff --check 5586851 HEAD
git -C FastLanes diff --stat 9162863 HEAD -- src gpu cmake CMakeLists.txt pyproject.toml python
git -C FastLens diff --stat 5586851 HEAD -- . ':(exclude)third_party/fastlanes/**'
git -C FastLens diff --shortstat 5586851 HEAD -- third_party/fastlanes
git -C FastLens ls-files third_party/fastlanes
```

最后一条应无输出。单独看被删除的内嵌依赖，避免几十万行删除淹没图像逻辑。`diff --check` 只查空白等补丁问题。在线可看 [SDK 完整对比](https://github.com/yuxin370/FastLanes/compare/916286313e0c0a43ee6f990a098b1727b36e1a76...aec9dd41b0f0451f72632faeda82166e2a1108c9) 和 [FastLens 完整对比](https://github.com/yuxin370/FastLanes/compare/55868518b6b5e5ca0649dcd869fe5d1954702218...32b48c0e38b4108a413c119f0f8584d9d2f2f0e5)。GitHub 截断大 diff 时，以本地命令为准。

### 2.2 按功能审查，从写入追到模型输入

| 顺序 | 先看哪些提交和文件 | 审查时具体问什么 |
| --- | --- | --- |
| 1. CPU 接口与编码 | FastLanes `ee0d589`、`6d56533`、`f6bf92d` 分别模拟 PR #74、#75、#76，随后是 `4c5c494`。从 `src/include/fls/connection.hpp` 追到 `src/table/memory_table.cpp`、`src/encoder/encoder.cpp`、`src/reader/range_reader.cpp` | 内存列、显式行组、越界与尾组如何处理？并行写入是否保持顺序？文件和内存的范围读取是否一致？ |
| 2. GPU 的通用接口 | FastLanes `647509b`、`6371d3f`、`74ed6a8`、`aec9dd4`。先读 [decode.hpp](https://github.com/yuxin370/FastLanes/blob/aec9dd41b0f0451f72632faeda82166e2a1108c9/gpu/include/fls/gpu/decode.hpp)，再读 `gpu/src/api/decode.cu`、`gpu/src/cuda/memory/device_pool.cpp` | 全列、稀疏列、向量选择和字典引用是否保留物理下标？工作区何时可复用？不同 GPU 的池是否隔离？ |
| 3. 两种布局和容器 | FastLens `77ef22f`、`5fae863`、`886161a`、`ef55061`。看 `fastlens/src/jpeg/jpeg_dct_container.cpp`、`jpeg_dct_shard_writer.cpp` 和 `fastlens/src/format/compact_descriptor_v3.cpp` | Block-major 是否仍默认？Image-major 的图像目录、几何、紧凑列大小和选中的编码表达式能否正确恢复？损坏的索引是否被拒绝？ |
| 4. 图像请求交给 GPU | FastLens `fastlens/src/jpeg/jpeg_dct_planner.cpp` → [jpeg_dct_device.cu](https://github.com/yuxin370/FastLanes/blob/32b48c0e38b4108a413c119f0f8584d9d2f2f0e5/fastlens/src/jpeg/jpeg_dct_device.cu#L4489) → `jpeg_dct_gather_kernels.cu`。重点看 `32b48c0` | Crop 与源频率如何转成列和向量？是否先解析依赖？全列如何进入 SDK 快速路径？稀疏读取、重复 ID、跨分区结果是否仍按请求顺序？ |
| 5. Tensor、调度与训练 | FastLens `fastlens/torch/direct_dct.py`、`direct_dct_torch.cpp`、`fastlens/src/direct_dct/native_logical_batch_pipeline.cpp`、`fastlens/src/api/direct_dct_pls.cpp` | 生产者事件由谁等待？Tensor 被保留或交给另一条流时存储是否仍有效？PLS 排序与标签、增强是否匹配？ |
| 6. 发布边界 | FastLens `f138143`、`8163013`、`6b612ab`。对照两边的 `CMakeLists.txt`、`cmake/FLSConfig.cmake.in`、`fastlens/cmake/FastLensConfig.cmake.in` 和三个 `pyproject.toml` | 只装 CPU 能否转换？独立进程能否找到安装后的库？原生接口与 Python 是否共享 GPU 解码器？已存在的论文目录有无进入 wheel？ |

```bash
# 合并提交按第一父提交看增量。以并行写入为例
git -C FastLanes diff 6d56533^1 6d56533 -- src/encoder test/src/unit_tests
# 只看最后两处性能改动
git -C FastLanes show aec9dd4 -- gpu/src/engine/operators/expr_ops.cuh
git -C FastLens show 32b48c0 -- fastlens/src/jpeg/jpeg_dct_device.cu
# 追踪图像格式的归属和真实调用点
git -C FastLanes grep -nE 'GALPCV3|FLXDIR01|CompactV3|ImageDirectory' -- src gpu/src gpu/include
git -C FastLens grep -nE 'GALPCV3|FLXDIR01|CompactV3|ImageDirectory' -- fastlens/src | head -20
git -C FastLens grep -nE 'resolve_dependencies|RowgroupRequest|decode_async|release_after_wait' \
  -- fastlens/src/jpeg/jpeg_dct_device.cu
```

第一条格式检索预期无匹配，`git grep` 此时返回 1。关键词只帮助定位。沿调用链验证 **FastLens 解析 FLXDIR01、CompactV3 与图像目录，FastLanes 接收通用物理描述**。原生 FLS 另有 `fastlanes::gpu::Reader` 入口。`FastLens/fastlens/include/fastlens/stable.hpp` 复用 SDK 表接口，图像张量走 `fastlens.torch`。

<a id="env"></a>
## 3　准备环境

以下示例用 Linux x86-64、CPython 3.11（含开发头文件与 `venv`）、CMake 3.22+、Ninja、Clang 18、G++ 和 libjpeg。预览 wheel 面向 x86-64-v3。原生 CPU 构建会探测宿主机指令集，跨机器使用时要检查目标 CPU。这里用 Ubuntu 的 `libjpeg.so.8`。

```bash
# Ubuntu 系统依赖。已有时跳过，Python 3.11 也可以由 Conda 提供
sudo apt-get update
sudo apt-get install -y git build-essential clang cmake ninja-build libjpeg-dev libgtest-dev
python3.11 --version
cmake --version
cd "$ROOT"
unset PYTHONPATH FASTLENS_BUILD_DIR CMAKE_ARGS TORCH_CUDA_ARCH_LIST
export CC=/usr/bin/clang CXX=/usr/bin/clang++ CMAKE_GENERATOR=Ninja
export CMAKE_BUILD_PARALLEL_LEVEL=4
export WHEELS="$ROOT/wheels"
mkdir -p "$WHEELS"
```

**只走 CPU 路线可直接跳到第 4 节。** GPU 需要匹配的 NVIDIA 驱动。编译 SDK / wheel 还要装完整 CUDA Toolkit（含 `nvcc`、头文件、Thrust/CCCL）。`nvidia-smi` 显示驱动能力，使用 `nvcc --version` 确认真正用于编译的版本。

| `V` | Toolkit | PyTorch | GPU wheel 的 CUDA 运行库依赖 | RGB 对照测试 |
| --- | --- | --- | --- | --- |
| `cu128` | 12.8 | `2.11.0+cu128` | `nvidia-cuda-runtime-cu12==12.8.90` | `torchvision==0.26.0+cu128` |
| `cu130` | 13.0 | `2.11.0+cu130` | `nvidia-cuda-runtime==13.0.96.*` | `torchvision==0.26.0+cu130` |

```bash
# 下面以 CUDA 12.8、H100 为例。切换 13.0 时同时修改 V 和 CUDA_HOME
export V=cu128
export CUDA_HOME=/usr/local/cuda-12.8
export FLS_CUDA_VARIANT="$V"
export CUDACXX="$CUDA_HOME/bin/nvcc" CUDAHOSTCXX=/usr/bin/g++
export PATH="$CUDA_HOME/bin:$PATH"
"$CUDACXX" --version
nvidia-smi --query-gpu=index,name,compute_cap,uuid --format=csv
# 把 0 换成上表的目标编号，再用 UUID 固定设备。已由作业调度器分配 GPU 时保留原设置
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)"
export SM=90
```

原生示例按所选设备设 `SM`，例如 A100 用 `80`、RTX 4090 用 `89`、H100 用 `90`、RTX PRO 6000 Blackwell 用 `120`。两侧保持一致。多架构 wheel 配置为 `80;89-real;90-real;120-real`，含 compute 80 PTX。切换工具链请使用新构建目录和虚拟环境。

<a id="cpu"></a>
## 4　只用 CPU 的路线

### 4.1 构建一次基础 wheel

GPU 两种版本都复用这个文件。使用单独的构建环境，避免将构建工具误认作运行时依赖。系统已提供 CMake 和 Ninja。

```bash
cd "$ROOT"
python3.11 -m venv build-env
source build-env/bin/activate
python -m pip install 'scikit-build-core>=0.11.3,<0.12' 'pybind11>=2.12,<2.13' setuptools wheel
python -m pip wheel --no-deps --no-build-isolation -w "$WHEELS" ./FastLanes
deactivate
```

### 4.2 在干净环境中使用 Python 和 C++

```bash
cd "$ROOT"
python3.11 -m venv .venv-cpu
source .venv-cpu/bin/activate
python -m pip install --no-index --find-links "$WHEELS" 'pyfastlanes==0.1.4.dev1'
python -m pip check
mkdir cpu-demo
(cd cpu-demo && python ../kit/examples/cpu.py)
```

[完整 Python 示例](examples/cpu.py) 创建带 `schema.json` 和 `data.csv` 的目录，写入 2,051 个有符号整数，再逐个比较读回值。以下片段可以在 `$ROOT/cpu-demo` 内执行，复用刚生成的输入。

```python
from pathlib import Path
import pyfastlanes as fls

source = Path("csv-input")
writer = fls.connect()
writer.inline_footer().read_csv(source).to_fls("second.fls")
reader = fls.connect()
reader.read_fls("second.fls").to_csv("second.csv")
```

应看到 `wheel 0.1.4.dev1 core 0.1.4 rows 2051`。前者为 Python 分发版本，后者为原生接口版本。继续用同一个 wheel 作为 CMake 安装前缀。

```bash
cd "$ROOT"
FLS_PREFIX=$(python -c 'from importlib.metadata import distribution; print(distribution("pyfastlanes").locate_file("pyfastlanes"))')
cmake -S kit/examples -B build-cpu-example -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$FLS_PREFIX"
cmake --build build-cpu-example
(cd cpu-demo && ../build-cpu-example/cpu_write)
```

[程序](examples/cpu_write.cpp) 通过 `read_memory(columns, groups)` 输入两组各 1,024 个 `int16_t`，`to_fls("signal.fls", 2)` 使用两个编码 worker。它还检查范围读取和 CPU 解压后的全部值。预期 `CPU rows 2048, first -300`。示例强制使用 FFOR I16，以便同一份文件也可被 GPU 读取。CPU 支持的类型和编码范围更广。

### 4.3 不装 CUDA、Torch 或 FastLens wheel，使用 JPEG 工具

仍在 `.venv-cpu` 内。这里有意在 FastLens 源码目录调用 Python CLI，并显式指定刚构建的两个工具。其余 Python 验证都在源码目录外执行。

```bash
cd "$ROOT"
cmake -S FastLens -B build-converter -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$FLS_PREFIX" -DFASTLENS_CONVERTER_ONLY=ON
cmake --build build-converter
ldd build-converter/fastlens/tools/jpeg_dct/fastlens_jpeg_dct_tool
(
  cd FastLens
  export FASTLENS_BUILD_DIR="$ROOT/build-converter"
  python -m fastlens convert fastlens/data/example-jpegs --workers 2 \
    --output "$ROOT/cpu-demo/block" --verify full
  python -m fastlens inspect "$ROOT/cpu-demo/block"
)
deactivate
```

`ldd` 应解析到 CPU 核心和 libjpeg，无 `libFlsGpu`、`libcudart`、`libtorch` 或 `not found`。四图应通过 `verification=passed`。如需 Image-major，把输出改为新的目录并加 `--layout image-major`。只做 CPU 转换可到此结束。

<a id="native"></a>
## 5　原生 C++ SDK 路线

不依赖第 4 节的 wheel。以下命令包含测试目标，使用 Ubuntu 的 `/usr/src/googletest`。若已在其他位置安装 GoogleTest 源码，改成对应路径。也可去掉该参数让 CMake 下载依赖。

### 5.1 安装 FastLanes，再安装 FastLens

```bash
cd "$ROOT"
cmake -S FastLanes -B build-sdk -DCMAKE_BUILD_TYPE=Release \
  -DFLS_BUILD_SHARED_LIBS=ON -DFLS_BUILD_GPU=ON -DFLS_BUILD_TESTING=ON \
  -DINSTALL_GTEST=OFF -DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=/usr/src/googletest \
  -DCMAKE_CUDA_COMPILER="$CUDACXX" -DCMAKE_CUDA_HOST_COMPILER="$CUDAHOSTCXX" \
  -DCUDAToolkit_ROOT="$CUDA_HOME" -DCMAKE_CUDA_ARCHITECTURES="$SM" \
  -DCMAKE_INSTALL_PREFIX="$ROOT/sdk"
cmake --build build-sdk --target FastLanes FlsGpu unit_test fls_reader_tests fls_gpu_tests fls_gpu_transfer_tests
cmake --install build-sdk

cmake -S FastLens -B build-lens -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$ROOT/sdk" -DCMAKE_INSTALL_PREFIX="$ROOT/lens" \
  -DCMAKE_CUDA_COMPILER="$CUDACXX" -DCMAKE_CUDA_HOST_COMPILER="$CUDAHOSTCXX" \
  -DCUDAToolkit_ROOT="$CUDA_HOME" -DCMAKE_CUDA_ARCHITECTURES="$SM" \
  -DFASTLENS_BUILD_TESTS=ON -DFASTLENS_BUILD_TORCH=OFF
cmake --build build-lens
cmake --install build-lens
```

SDK 使用 `FLS_BUILD_GPU`。旧的 `FLS_BUILD_CUDA`、`galp/` 及论文 benchmark 不参与这条构建路线。只需要原生 CPU 库时，可以单独使用以下命令，再把第 4 节的 `FLS_PREFIX` 指向 `$ROOT/sdk-cpu`。

```bash
cmake -S FastLanes -B build-core -DCMAKE_BUILD_TYPE=Release \
  -DFLS_BUILD_SHARED_LIBS=ON -DFLS_BUILD_GPU=OFF -DCMAKE_INSTALL_PREFIX="$ROOT/sdk-cpu"
cmake --build build-core
cmake --install build-core
```

### 5.2 外部工程如何链接

[可直接编译的 CMakeLists.txt](examples/CMakeLists.txt) 使用 C++20。已有项目只需为用到的组件链接对应 target。

```cmake
find_package(FLS 0.1.4 EXACT CONFIG REQUIRED COMPONENTS core gpu)
target_link_libraries(my_gpu_app PRIVATE FLS::gpu)
find_package(FastLens CONFIG REQUIRED)
target_link_libraries(my_image_app PRIVATE FastLens::core)
```

CPU 项目只请求 `COMPONENTS core` 并链接 `FLS::core`。原生 FastLens 额外导出 `FastLens::jpeg_dct_device` 等高级接口。Python 的 FastLens wheel 关闭了原生 FastLens 安装目标，需要 `FastLensConfig.cmake` 时用本节的 `cmake --install build-lens`。

```bash
cd "$ROOT"
cmake -S kit/examples -B build-example -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$ROOT/sdk;$ROOT/lens" -DCUDAToolkit_ROOT="$CUDA_HOME" \
  -DWITH_GPU=ON -DWITH_FASTLENS=ON
cmake --build build-example
mkdir native-demo
(
  cd native-demo
  ../build-example/cpu_write
  ../build-example/gpu_decode
  ../build-example/stable_read
)
```

三个程序在同一个目录依次运行。`cpu_write` 先生成 `signal.fls`。

| 程序 | 预期输出 | 验证内容 |
| --- | --- | --- |
| [cpu_write](examples/cpu_write.cpp) | `CPU rows 2048, first -300` | 内存输入、并行编码、RangeReader、全量回读 |
| [gpu_decode](examples/gpu_decode.cpp) | `GPU rows 2048, async sample -33` | 标准 FLS 文件全量比对，再从两列内存描述中只异步解码第 1 列（从 0 编号） |
| [stable_read](examples/stable_read.cpp) | `FastLens groups 2, first -300` | 只包含 `<fastlens/stable.hpp>` 的应用能否读取标准表 |

### 5.3 自定义物理输入与内存所有权

[GPU 示例](examples/gpu_decode.cpp) 的第二部分演示自定义格式解析器应该交给 SDK 的数据。给两列同时填写 `EXP_CONSTANT_I16` 和匹配的 `CONSTANTColumn<int16_t>`，值分别为 17 和 −33。只设置载荷会在表达式解析时报 `unsupported operator token`。

```cpp
gpu::resolve_dependencies(group);
const uint8_t selected[] = {1};
gpu::DecodeContext context;
const gpu::RowgroupRequest requests[]{{group, 0, selected}};
auto batch = context.decode_async(requests);
```

- `columns` 为空表示全列，`vectors == nullptr` 表示整个行组。输出保留物理下标加 `output_base`，不能用返回数组的顺序代替 `index`。字典和别名要在裁剪之前解析。
- 输入数据和后备存储至少保留到解码完成。一个 `DecodeContext` 同时只持有一个在用批次。`batch.i16()[0].data` 是设备指针。示例在 `batch.stream()` 上拷回一个值，并在同步之后调用 `release_after_wait()`。多流应用还要等待所有消费流完成，释放后视图失效。
- `Reader::decompress()` 输出可在主机访问的表。行组与列视图依赖 `Table` 的生命周期。`stable_read` 读取的是标准 FLS，FastLens 图像存储从第 7 节的 `manifest.bin` 进入。

<a id="wheels"></a>
## 6　构建并安装三种 Python 分发包

| 安装选择 | 分发与版本（以 cu128 为例） | 用法 |
| --- | --- | --- |
| `pyfastlanes` | `pyfastlanes==0.1.4.dev1` | `import pyfastlanes`、`FLS::core` |
| `pyfastlanes[gpu]` | 上一项加 `pyfastlanes-gpu==0.1.4.dev1+cu128` | 安装共享库、头文件、CMake `FLS::gpu` 和 CUDA runtime。没有同名 `import pyfastlanes_gpu` |
| `pyfastlanes[fastlens]` | 再加 `pyfastlanes-fastlens==0.1.0.dev1+cu128`、匹配的 Torch 与 NumPy | `fastlens` 命令、`from fastlens.torch import ...` |

方括号是 pip 的可选依赖语法。版本后缀由构建决定。**只给 pip 一个 CUDA 子目录**，环境变量 `FLS_CUDA_VARIANT` 本身不能让 pip 根据显卡选包。

### 6.1 生成 wheel 目录

先完成第 3 节和第 4.1 节。基础 wheel 在 `$WHEELS/`，GPU 和 FastLens wheel 及其运行依赖放在 `$WHEELS/$V/`。下面先从 PyTorch 官方索引获取相应 CUDA 构建，再下载依赖，便于后续离线安装。依赖较大，需预留下载、构建和两套环境的空间。已有对应完整 wheel 目录时，直接到 6.2。

```bash
cd "$ROOT"
source build-env/bin/activate
VAR="$WHEELS/$V"
mkdir -p "$VAR"
python -m pip install --no-index --find-links "$WHEELS" 'pyfastlanes==0.1.4.dev1'

export CMAKE_ARGS="-DCUDAToolkit_ROOT=$CUDA_HOME"
python -m pip wheel --no-deps --no-build-isolation -w "$VAR" ./FastLanes/gpu

# torchvision 和 Pillow 供第 9 节测试使用
python -m pip download --no-deps --only-binary=:all: --dest "$VAR" \
  --index-url "https://download.pytorch.org/whl/$V" \
  "torch==2.11.0+$V" "torchvision==0.26.0+$V"
python -m pip download --only-binary=:all: --dest "$VAR" \
  --find-links "$WHEELS" --find-links "$VAR" \
  "pyfastlanes-gpu==0.1.4.dev1+$V" "torch==2.11.0+$V" \
  "torchvision==0.26.0+$V" numpy pillow

python -m pip install --no-index --only-binary=:all: \
  --find-links "$WHEELS" --find-links "$VAR" \
  "pyfastlanes-gpu==0.1.4.dev1+$V" "torch==2.11.0+$V" numpy
python -c 'import torch; print(torch.__version__, torch.version.cuda)'
python -m pip wheel --no-deps --no-build-isolation -w "$VAR" ./FastLens
unset CMAKE_ARGS
deactivate
```

`--no-deps` 用在逐个构建 wheel 时。安装到用户环境时要让 pip 正常解析依赖。若只用 C++ GPU SDK，在构建 `./FastLanes/gpu` 后执行下面的命令即可跳到 6.2，省去 Torch 与 FastLens 的下载和构建。完整安装跳过此段。

```bash
python -m pip download --only-binary=:all: --dest "$VAR" --find-links "$WHEELS" \
  --find-links "$VAR" "pyfastlanes-gpu==0.1.4.dev1+$V"
unset CMAKE_ARGS
deactivate
```

### 6.2 在干净环境中安装并确认加载路径

以下按完整 FastLens 安装。只装 GPU SDK 时将 `[fastlens]` 换成 `[gpu]`，只执行到 `pip check`，随后转到 6.3。只装 CPU 见第 4 节。

```bash
cd "$ROOT"
python3.11 -m venv ".venv-$V"
source ".venv-$V/bin/activate"
python -m pip install --no-index --only-binary=:all: \
  --find-links "$WHEELS" --find-links "$WHEELS/$V" 'pyfastlanes[fastlens]==0.1.4.dev1'
python -m pip check
python - <<'PY'
from importlib.metadata import version
import os
import fastlens
import pyfastlanes
import torch

for name in ("pyfastlanes", "pyfastlanes-gpu", "pyfastlanes-fastlens", "torch"):
    print(name, version(name))
for name in ("pyfastlanes-gpu", "pyfastlanes-fastlens", "torch"):
    assert version(name).endswith("+" + os.environ["V"])
print(fastlens.__file__, pyfastlanes.__file__)
assert pyfastlanes.get_version() == "0.1.4"
print("CUDA available", torch.cuda.is_available())
PY
fastlens --help
```

期望 `No broken requirements found.`，两个模块都应来自当前虚拟环境的 `site-packages`。转换时可没有 GPU，执行第 8 节要看到 `CUDA available True`。直接在源码根目录启动 Python 可能优先加载同名源码包。

### 6.3 可选 · 直接让 CMake 使用 wheel 里的 GPU SDK

不需要第 5 节的安装前缀。仍然需要匹配的 CUDA Toolkit 来编译客户端。

```bash
cd "$ROOT"
FLS_PREFIX=$(python -c 'from importlib.metadata import distribution; print(distribution("pyfastlanes").locate_file("pyfastlanes"))')
cmake -S kit/examples -B build-wheel-example -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$FLS_PREFIX" -DCUDAToolkit_ROOT="$CUDA_HOME" -DWITH_GPU=ON
cmake --build build-wheel-example
(cd build-wheel-example && ./cpu_write && ./gpu_decode)
```

<a id="convert"></a>
## 7　转换 JPEG 并检查两种布局

使用 6.2 的完整安装。四张[样图](https://github.com/yuxin370/FastLanes/tree/32b48c0e38b4108a413c119f0f8584d9d2f2f0e5/fastlens/data/example-jpegs) 都是 512×512、RGB、4:2:0。示例将每分区上限设为 2，方便检验跨分区、乱序和重复读取。真实转换的默认上限为 1,024。

```bash
cd "$ROOT"
mkdir python-demo
cd python-demo
PHOTOS="$ROOT/FastLens/fastlens/data/example-jpegs"
fastlens convert "$PHOTOS" --output block --partition-images 2 --workers 2 --verify full
fastlens convert "$PHOTOS" --output image --partition-images 2 --workers 2 --verify full \
  --layout image-major
fastlens inspect block
fastlens inspect image
```

两次都应看到 `verification=passed`、4 张图、2 个分区。默认 Block-major 的内部名称是 `spatial-major-image-minor`，Image-major 是 `image-major-vector-rowgroups`。每个输出目录都有 `manifest.bin` 与 `partitions/*.container`。

- `--verify full` 对照源 JPEG 的全部量化 DCT 系数、几何、采样与量化表。`inspect` 默认检查结构与索引。若需要事后验证载荷，可在转换时加 `--record-payload-crc`，检查时加 `--check-payload`。
- 转换保留量化系数，不做缩放或重编码。存储可能大于源 JPEG，尤其是这种小分区。一般转换支持的图像比本教程使用的模型 profile 更广。
- 用自己的目录时，图像 ID 默认按相对路径排序从 0 开始。需要指定顺序时用 `--input-list`。分类标签可用 `--labels-from-folders` 或 `--labels-csv`。训练时应据真实物理顺序生成映射，详见[标签说明](https://github.com/yuxin370/FastLanes/blob/32b48c0e38b4108a413c119f0f8584d9d2f2f0e5/fastlens/docs/guides/ANNOTATIONS.md)。

<a id="python"></a>
## 8　Python 读取、裁剪、训练和推理

### 8.1 在终端直接读取一批数据

```bash
cd "$ROOT/python-demo"
python - <<'PY'
import torch
from fastlens.torch import DirectDctReader
from fastlens.profiles.rgbnomore import VALIDATION
from fastlens.profiles.rgb import IMAGENET_224

reader = DirectDctReader("image/manifest.bin")
batch = reader.read([3, 0, 3, 1], VALIDATION, coefficients=[5, 0, 2],
                    transforms=[{"crop": (32, 32, 448, 448)}] * 4)
print(batch.sample_ids, batch.y.shape, batch.cbcr.shape)
with reader.iter_batches([[0, 1], [2, 3]], profile=VALIDATION) as batches:
    for b in batches:
        print(b.sample_ids, b.y.device)

rgb_reader = DirectDctReader("block/manifest.bin")
pixels = rgb_reader.read([0, 1], IMAGENET_224).projected
print(pixels.shape, pixels.dtype)
PY
```

`sample_ids` 应为 `[3, 0, 3, 1]`，包括重复项。`crop` 按 `(x, y, width, height)` 表示。`coefficients=None` 读取全部 64 个源频率，`[5, 0, 2]` 请求其中三个。频率选择作用在变换前，模型张量仍保留 8×8 的频率维。输出如下。

| 访问方式 | 预期形状 | 含义 |
| --- | --- | --- |
| `batch.y` | `[4, 1, 28, 28, 8, 8]` | Y 亮度块 |
| `batch.cbcr` | `[4, 2, 14, 14, 8, 8]` | Cb、Cr 色度块 |
| `pixels` | `[2, 3, 224, 224]` | `float32` CUDA NCHW，已按 ImageNet 归一化 |

**本版本 DCT 支持两种布局。RGB profile 只支持 Block-major，且需要全部 64 个频率。** 不能把 DCT 张量直接当作 RGB 分类器的输入。

### 8.2 验证双布局与跨流使用

```bash
cd "$ROOT/python-demo"
python ../kit/examples/dct.py
```

[示例](examples/dct.py) 对完整频率和部分频率分别测试裁剪、翻转、重复 ID 和跨分区读取，要求两种布局的 Y 和 CbCr 逐元素相等。它还检查批次顺序、RGB 形状与跨流读取，末行应为 `Cross-stream Y matches`。

如果在流 A 取得张量、在流 B 消费，提交 B 的工作前调用 `batch.record_stream(consumer)`。本绑定会等待该批次产生，并登记实际消费流。在释放最后一个引用前提交所有消费者工作。下面的 `wait_stream` 让当前流能安全使用 B 上产生的结果。

```python
y = batch.y
consumer = torch.cuda.Stream(device=y.device)
batch.record_stream(consumer)
with torch.cuda.stream(consumer):
    copied = y.clone()
torch.cuda.current_stream().wait_stream(consumer)
```

### 8.3 运行一次 PLS 训练与推理

```bash
cd "$ROOT/python-demo"
python ../kit/examples/train.py
```

[完整训练示例](examples/train.py) 会在当前目录生成示例 `mapping.csv`，给四张图分配演示标签 0 到 3。每两张组成一段，固定种子，在两种布局上分别初始化同一个小分类器。训练时用 `TrainingPolicy` 指定映射文件、摘要、分段和类别数，`start_epoch(1)` 生成带 `targets` 的批次。推理时改为 `VALIDATION`，用 `start([[0, 1], [2, 3]])` 指定顺序。

```python
# features、model、optimizer、policy 和 manifest 见 train.py
with DirectDctPipeline(manifest, profile=TRAINING_PLS,
                       training=policy, batch_size=2) as pipe:
    for batch in pipe.start_epoch(1):
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model(features(batch)), batch.targets)
        loss.backward()
        optimizer.step()
```

检查四个 ID 都出现一次、loss 有限、权重实际更新、两种布局的样本顺序和推理输出一致。本组样图的运行结果为

```text
block PLS order [2, 3, 0, 1] logits [4, 4]
image PLS order [2, 3, 0, 1] logits [4, 4]
Train and inference agree
```

实际训练请使用真实类别、与转换顺序一致的映射及已确认的摘要。示例只取三个分量的平均 DC 系数，验证整个训练循环，不评估分类准确率。更多细节见 [Direct-DCT](https://github.com/yuxin370/FastLanes/blob/32b48c0e38b4108a413c119f0f8584d9d2f2f0e5/fastlens/docs/guides/DIRECT_DCT.md) 和 [增强语义](https://github.com/yuxin370/FastLanes/blob/32b48c0e38b4108a413c119f0f8584d9d2f2f0e5/fastlens/docs/guides/DCT_AUGMENTATIONS.md)。

<a id="checks"></a>
## 9　怎样判断审查通过

### 9.1 原生 SDK 定向测试

使用第 5 节的构建目录。用 `--no-tests=error` 避免筛选条件写错时空跑。先跑小组，再跑 GPU 套件。

```bash
cd "$ROOT"
ctest --test-dir build-sdk --no-tests=error --output-on-failure \
  -R '^(ReadSourceTest|MemoryTable|AlpEncoderScratch|ParallelEncoder|FinalLayoutDynamic|TableDescriptorTest)\.'
ctest --test-dir build-sdk/gpu --no-tests=error --output-on-failure
ctest --test-dir build-lens --no-tests=error --output-on-failure \
  -R '^(CompactDescriptorV3\.|ContainerV1\.|JpegDct\.TransformedGridSupportsArbitraryCoefficientSelections$|JpegDctMixedExpressions\.|FastLensPublicApi|FastLensPackageConsumerSmoke$|FastLensDirectDctRuntime(NoD2H|RejectsD2H)$)'
```

本次固定版本分别执行了 32 项 CPU、125 项 GPU 目录内测试及 15 项 FastLens 定向测试。它们覆盖行组边界、并行编码、范围读取、字典、稀疏向量、传输错误、CompactV3、损坏目录、跨分区解码、公开 API 和外部包消费。

单卡时 `DevicePool.CachedAllocationsStayOnTheirDevice` 会跳过。要复现双卡检查，选两张已获分配的卡，按需替换下面的编号。第一张要匹配原生编译架构。

```bash
FIRST=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
SECOND=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)
CUDA_VISIBLE_DEVICES="$FIRST,$SECOND" ctest --test-dir build-sdk/gpu \
  --no-tests=error --output-on-failure -R '^DevicePool\.CachedAllocationsStayOnTheirDevice$'
```

### 9.2 真实安装包的测试

用第 6.2 节的完整环境，在源码目录之外运行。测试只从仓库中读取测试文件，模块和工具应来自 wheel。两次均应显示 `Ran 3 tests` 和 `OK`，跳过不能视为通过。

```bash
cd "$ROOT"
python -m pip install --no-index --only-binary=:all: --find-links "$WHEELS/$V" \
  "torchvision==0.26.0+$V" pillow
python -m pip check
export FASTLENS_REQUIRE_CUDA_SMOKE=1
python -B -m unittest discover -s "$ROOT/FastLens/fastlens/torch/tests" -p 'test_image_major.py' -v
python -B -m unittest discover -s "$ROOT/FastLens/fastlens/torch/tests" -p 'test_rgb_imagenet.py' -v
```

第一组覆盖乱序、重复 ID、尾批、训练增强和 Image-major 上明确拒绝 RGB。第二组用 Pillow、torchvision 作像素对照，覆盖翻转、双三次插值和非法输入。

### 9.3 检查共享运行库和打包内容

在第 7 节的产物上实际读一批，再从同一个 Linux 进程检查映射文件。每个库应只有一个真实路径且位于当前环境。该检查可以发现同时加载两套库的情况，结合 `device_pool.cpp` 的实现和双卡测试判断池的归属。

```bash
cd "$ROOT/python-demo"
python - <<'PY'
from pathlib import Path
import sys
import torch
import pyfastlanes
from fastlens.profiles.rgbnomore import VALIDATION
from fastlens.torch import DirectDctReader

cpu = pyfastlanes.connect()
reader = DirectDctReader("image/manifest.bin")
batch = reader.read([0, 1], VALIDATION)
print(batch.y.shape)
torch.cuda.synchronize()
paths = {Path(line.split()[-1]).resolve() for line in Path("/proc/self/maps").read_text().splitlines()
         if ".so" in line and "/" in line}
for name in ("libFastLanes.so", "libFlsGpu.so", "libcudart.so"):
    matches = [p for p in paths if p.name == name or p.name.startswith(name + ".")]
    print(name, matches)
    assert len(matches) == 1 and matches[0].is_relative_to(sys.prefix)
PY
```

再抽查三个 wheel 的内容。应在基础包看到 CPU 库和 CMake 配置，GPU 包拥有 `libFlsGpu.so`，FastLens 包提供 CLI 工具和 Torch 扩展。注意检查是否夹带论文、模型、数据和 benchmark。

```bash
cd "$ROOT"
for w in "$WHEELS"/pyfastlanes-*.whl "$WHEELS/$V"/pyfastlanes_*.whl; do
  echo "$w"
  python -m zipfile -l "$w" | grep -E 'libFastLanes\.so|libFlsGpu\.so|FLS(Config|GpuTargets)\.cmake|fastlens/bin/|_fastlens_direct_dct|/(paper|benchmarks?)/|^fastlens/data/|\.pt(h)? '
done
```

### 9.4 性能复核和问题反馈

四张图只用于功能验收。评估吞吐时，固定输入数据、预处理、模型权重、GPU、CUDA/Torch 组合、批大小、预热与测量长度。在同机交替跑基线与候选，分别报告两种布局下 MobileNet24 和 SwinV2 的训练、推理。每项用五次独立进程的吞吐中位数，并记录峰值显存。先校对输入、样本顺序、标签、参数更新和预测，再算 `100 × (候选 / 基线 − 1)%`。负差应按模型、布局和基线分别报告。完整性能对照依赖相同的数据、模型与基线环境，示例包没有附带这些资产。

第三方报告建议包含两个提交号、GPU 型号、`nvcc --version`、实际安装版本、运行命令、期望与实际结果、失败用例和定位到的文件行号。若有跳过项请单列。不要在公开反馈中粘贴凭据、机器标识或私有数据路径。

| 现象 | 首先检查 |
| --- | --- |
| 找不到 `FLSConfig.cmake` 或 `FLS::gpu` | `CMAKE_PREFIX_PATH` 要指向安装前缀。CPU 包只提供 core。切换前缀要使用新的 CMake 构建目录 |
| `pyfastlanes.get_version()` 返回 `0.0.0`，或找不到 Torch 扩展 | 检查 `__file__`、当前 Python 和 `pip check`，离开源码目录并清除旧 `PYTHONPATH`、`FASTLENS_BUILD_DIR` |
| CUDA 版本不匹配或内核找不到 | 对照 `nvcc --version`、`torch.version.cuda`、两个 wheel 的后缀、实际可见 GPU 和 `SM`。CUDA 枚举顺序可能与 `nvidia-smi` 不同 |
| `libjpeg.so.8` 找不到 | 在目标系统安装匹配的运行库，或用目标系统的 libjpeg 开发包重新构建 |
| 容器里批量读取变慢 | Linux 的 `io_uring` 受内核和容器权限影响。记录是否回退到定位读取，再比较同配置吞吐 |
| 输出目录已存在或样本顺序不符 | 转换需要新目录或空目录。核对输入排序、`--shuffle-seed` 和 `conversion/sources.txt` |
