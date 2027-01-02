# FastLanes SDK 与 FastLens 发布预览 · 第三方审查与使用教程

本教程、[六个示例及 CMake 构建文件](examples) 采用 [MIT 许可](LICENSE)。两份源码来自同一公开 fork 的两个分支，按两个独立项目使用。**先安装 FastLanes，再让 FastLens 通过 `find_package` 消费它。** 本次固定的是模拟集成版本，未发布到 PyPI，也不代表上游 PR 已合入。

| 你要做的事 | 按顺序阅读 | 需要 GPU |
| --- | --- | --- |
| Review 代码、判断合并边界 | [1 取代码](#checkout) → [2 审查路线](#review) → [9 验收](#checks) | 否，运行 GPU 测试时需要 |
| 只用 CPU Python、C++ 或 JPEG 转换工具 | [1](#checkout) → [3 环境](#env) → [4 CPU](#cpu) | 否 |
| 原生 C++ SDK，独立于 Python wheel | [1](#checkout) → [3](#env) → [5 CMake](#native) → [9](#checks) | 运行 GPU 示例时需要 |
| 从源码构建并体验三个 Python 包 | [1](#checkout) → [3](#env) → [4.1 CPU wheel](#cpu) → [6 GPU 和 FastLens wheel](#wheels) → [7 转换](#convert) → [8 读取与训练](#python) | 读张量和训练时需要 |

功能示例只需仓库内的四张样图。以下命令使用 Bash，在同一个终端执行。每个路线都从工作目录 `$ROOT` 开始。需要重跑转换时使用新的输出目录。

<a id="checkout"></a>
## 1　取到同一组代码

| 本地目录 | 公开分支 | 本次审查的提交 | 本分支的比较起点 |
| --- | --- | --- | --- |
| `FastLanes/` | [simulate/sdk](https://github.com/yuxin370/FastLanes/tree/simulate/sdk) | [1c1b640](https://github.com/yuxin370/FastLanes/tree/1c1b640a4d9b761df868d366c22b9b7dc0039da0) | `9162863`，模拟合并前的上游 dev |
| `FastLens/` | [simulate/fastlens](https://github.com/yuxin370/FastLanes/tree/simulate/fastlens) | [681b241](https://github.com/yuxin370/FastLanes/tree/681b241836c3f24ba94d1b813e44fd0f0c2277b6) | `5586851`，双布局与 SDK 接入前的 Release v1 |
| `kit/` | [simulate/review](https://github.com/yuxin370/FastLanes/tree/simulate/review) | 本教程与示例 | 独立文档分支 |

```bash
export ROOT="$HOME/fastlens-check-1c1b640"
mkdir -p "$ROOT"
cd "$ROOT"
URL=https://github.com/yuxin370/FastLanes.git
SDK=1c1b640a4d9b761df868d366c22b9b7dc0039da0
LENS=681b241836c3f24ba94d1b813e44fd0f0c2277b6
git clone --single-branch --depth 1 -b simulate/review "$URL" kit
git clone --single-branch --depth 64 -b simulate/sdk "$URL" FastLanes
git clone --single-branch --depth 32 -b simulate/fastlens "$URL" FastLens
git -C FastLanes switch --detach "$SDK"
git -C FastLens switch --detach "$LENS"
git -C FastLanes rev-parse HEAD
git -C FastLens rev-parse HEAD
```

核对末两行分别等于 `$SDK` 和 `$LENS`。若以后分支前移导致浅克隆找不到固定提交，在对应目录执行 `git fetch --depth 64 origin <完整提交号>` 后再切换。两个源码目录不能互相覆盖，直接比较两个分支头会把项目结构差异混进功能变更。

<a id="review"></a>
## 2　怎样 review

### 2.1 复审本次修复

本轮更新 SDK 选列读取、并行编码和 FastLens 的批次管理。可对照[上一版教程](https://github.com/yuxin370/FastLanes/tree/58caeca54a17f18cb29fd782e5acfdd3ca1957dc)、[SDK 增量](https://github.com/yuxin370/FastLanes/compare/bfc328869e753ea28dfb66bd9076b7722632231f...1c1b640a4d9b761df868d366c22b9b7dc0039da0)和[FastLens 增量](https://github.com/yuxin370/FastLanes/compare/4e2519088ad2886ef7b57672ae49d9c941283852...681b241836c3f24ba94d1b813e44fd0f0c2277b6)。

```bash
cd "$ROOT"
git -C FastLanes log --reverse --oneline bfc3288..HEAD
git -C FastLens log --reverse --oneline 4e25190..HEAD
git -C FastLanes diff --check bfc3288 HEAD
git -C FastLens diff --check 4e25190 HEAD
git -C FastLanes diff bfc3288 HEAD -- src/reader/vector_read_plan.cpp gpu/src/format/reader.cu
git -C FastLens diff 4e25190 HEAD -- fastlens/src/direct_dct fastlens/torch/tests
```

| 提交 | 复审要点 | 回归测试 |
| --- | --- | --- |
| SDK `59d8314` | 按字节读取非对齐数据，修正 ALP 越界转换和 FSST 尾部读取 | `MemoryTable.*`、`Buffer.*` |
| SDK `9c9e0f5` | 并行准备行组、选择编码，按输入顺序写出 | `ParallelEncoder.*`、`AlpEncoderScratch.*` |
| SDK `2f89f4c`、FastLens `aeb73e8` | 选列计划与零拷贝视图共用行组信息，批读按请求顺序返回 | `Reader.CompactV3*`、`ReadSourceTest.*` |
| FastLens `c70998c` | 单槽阻塞前释放已完成的统计引用，按实际提交的分片计算预取批数 | `test_metrics_release_single_output_slot_before_next`、`test_prefetch_counts_only_batches_covered_by_submitted_shards` |
| FastLens `d836650`、`f8bbf94` | B8 下采样矩阵在线程启动前初始化，8 倍上采样按参考实现取整 | `test_b8_compact.py`、`test_chroma_8x_resize_rounding` |
| SDK `722fe4c` | `Rewind(offset)` 按自有容量检查偏移，越界抛出 `std::length_error` 并保留借用状态 | `Buffer.RewindChecksOwnedCapacityBeforeLeavingBorrowedStorage` |
| SDK `9210691`、FastLens `0d4e3a1` | 稀疏预加载、行组视图和批量读取在部分线程启动失败时先回收已启动线程，再向调用方传播异常 | 第 9.1 节的故障注入 |
| FastLens `4e25190` | 投影训练与推理都接受有限、非零的归一化除数 | `test_projected_normalization_accepts_negative_divisors` |
| SDK `bfc3288` | 单卡常规测试和双卡设备池专项分别核对必测 ID | 第 9.1 节 |
| SDK `e65f714` | `Buf` 禁止浅复制，移动后保留借用关系。每个编码槽按需扩容并复用 | `Buffer.*`、`ParallelEncoder.ReusesGrowingPayloads*` |
| SDK `ccb06fd`、FastLens `83598e5` | 按页区间统计覆盖量，按行组记录合并前的逻辑字节，保留实际发出的读取量 | `ReadSourceTest.ColumnPlan*`、`Reader.CompactV3*`、`test_reordered_subset_with_duplicates_and_tail` |
| SDK `2a6b82f`、FastLens `3d4c253` | 受信分支的双 CUDA 回归、安装包验证及读取器计时 | 第 9.1、9.2 节 |
| FastLens `858758d` | 分别列出 7 个模型加速比的算术平均、几何平均和中位数 | 论文第 6.2.1 节的 84 对读数和 56 行汇总 |
| SDK `fbaa2d4` | 写入连接只提供只读输入视图。异构候选池按列过滤，强制类型错误在建文件前报告。写入失败后保留原有文件并可在原路径重试 | `MemoryTable.InputViews*`、`MemoryTable.MixedPool*`、`MemoryTable.WrongToken*`、`ParallelEncoder.FailedWrite*` |
| SDK `fbaa2d4`、FastLens `de0028c` | 原生 SDK 0.1.5 使用 ABI 1，三个 wheel 更新预览版本及依赖 | 第 5.2、6.2、9.3 节 |
| FastLens `d105c36` | 必测 ID 被标为预计失败且实际失败时，运行器返回非零 | 第 9.2 节 |
| SDK `98e54eb` | 显式 `spell()` 与直接写入共用一次数据准备。每列、每个行组独立判断常量资格。缺少定长常量载荷或长度错误时，解码器报错 | `MemoryTable.*PlanningAndConstantPool`、`MemoryTable.Replanning*`、`MemoryTable.ConstantPool*`、`MemoryTable.RejectsMissing*` |
| SDK `a4c5576`、FastLens `ba0b449` | 按测试 ID 核对 8 项 SDK 测试和 7 项 wheel 测试。新增用例可以执行，删除必测项并以其他测试补足数量仍会失败 | 第 9.1、9.2 节 |
| SDK `5913539` | `float`、`double` 的无穷、NaN、负零按位往返。含特殊值的列在位模式一致时使用真实样本作为常量，混合值走原始存储。强制编码无法保真时在创建文件前报错 | `MemoryTable.*BitsRoundTrip` 和 `MemoryTable.SignedZero*` |
| SDK `c5bf57a` | 文件和内存读取在解析描述符前校验魔数、版本。每次范围读取只取一次长度，零长度不计入 `pread_count` | `ReadSourceTest.*` 和 `Reader.RejectsInvalidFileHeader*` |
| SDK `6d4837e` | 显式空选择和不一致的物理长度在提交内核前失败。检查批首、批尾、单独请求及相邻输出 | `DecodeContext.*` 和 `WorksetSelectedVectors.*` |
| FastLens `6577ba0` | 调用方持有 CompactV3 行组使用的连接。内嵌 FLS 也校验文件头 | `CompactDescriptorV3.RepeatedImage*` 和 `ContainerV1.*` |
| FastLens `a51103e` | 在计时区外展开分组调度，按工作集比较偏移与块索引 | 第 9.1 节的常规用例和独立微基准 |
| SDK `70b11e9`、FastLens `a1eba08` | 必测 CUDA 用例缺工具、未发现、失败或跳过时，工作流返回失败。用第二条流消费上一批张量 | 第 9.1、9.2 节 |

### 2.2 审查整个预览的差异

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

最后一条应无输出。单独看被删除的内嵌依赖，避免几十万行删除淹没图像逻辑。`diff --check` 只查空白等补丁问题。在线可看 [SDK 完整对比](https://github.com/yuxin370/FastLanes/compare/916286313e0c0a43ee6f990a098b1727b36e1a76...1c1b640a4d9b761df868d366c22b9b7dc0039da0) 和 [FastLens 完整对比](https://github.com/yuxin370/FastLanes/compare/55868518b6b5e5ca0649dcd869fe5d1954702218...681b241836c3f24ba94d1b813e44fd0f0c2277b6)。GitHub 截断大 diff 时，以本地命令为准。

### 2.3 按功能审查，从写入追到模型输入

| 顺序 | 先看哪些提交和文件 | 审查时具体问什么 |
| --- | --- | --- |
| 1. CPU 接口与编码 | FastLanes `ee0d589`、`6d56533`、`f6bf92d` 分别模拟 PR #74、#75、#76，随后是 `4c5c494`。从 `src/include/fls/connection.hpp` 追到 `src/table/memory_table.cpp`、`src/encoder/encoder.cpp`、`src/io/read_source.cpp` | 内存列、显式行组、越界与尾组如何处理？并行写入是否保持顺序？文件和内存的范围读取是否一致？ |
| 2. GPU 的通用接口 | FastLanes `647509b`、`6371d3f`、`74ed6a8`、`aec9dd4`。先读 [decode.hpp](https://github.com/yuxin370/FastLanes/blob/1c1b640a4d9b761df868d366c22b9b7dc0039da0/gpu/include/fls/gpu/decode.hpp)，再读 `gpu/src/api/decode.cu`、`gpu/src/cuda/memory/device_pool.cpp` | 全列、稀疏列、向量选择和字典引用是否保留物理下标？工作区何时可复用？不同 GPU 的池是否隔离？ |
| 3. 两种布局和容器 | FastLens `77ef22f`、`5fae863`、`886161a`、`ef55061`。看 `fastlens/src/jpeg/jpeg_dct_container.cpp`、`jpeg_dct_shard_writer.cpp` 和 `fastlens/src/format/compact_descriptor_v3.cpp` | Block-major 是否仍默认？Image-major 的图像目录、几何、紧凑列大小和选中的编码表达式能否正确恢复？损坏的索引是否被拒绝？ |
| 4. 图像请求交给 GPU | FastLens `fastlens/src/jpeg/jpeg_dct_planner.cpp` → [jpeg_dct_device.cu](https://github.com/yuxin370/FastLanes/blob/681b241836c3f24ba94d1b813e44fd0f0c2277b6/fastlens/src/jpeg/jpeg_dct_device.cu#L4383) → `jpeg_dct_gather_kernels.cu`。重点看 `32b48c0` | Crop 与源频率如何转成列和向量？是否先解析依赖？全列如何进入 SDK 快速路径？稀疏读取、重复 ID、跨分区结果是否仍按请求顺序？ |
| 5. Tensor、调度与训练 | FastLens `fastlens/torch/direct_dct.py`、`direct_dct_torch.cpp`、`fastlens/src/direct_dct/native_logical_batch_pipeline.cpp`、`fastlens/src/api/direct_dct_pls.cpp` | 生产者事件由谁等待？Tensor 被保留或交给另一条流时存储是否仍有效？PLS 排序与标签、增强是否匹配？ |
| 6. 发布边界 | FastLens `f138143`、`8163013`、`6b612ab`。对照两边的 `CMakeLists.txt`、`cmake/FLSConfig.cmake.in`、`fastlens/cmake/FastLensConfig.cmake.in` 和三个 `pyproject.toml` | 只装 CPU 能否转换？独立进程能否找到安装后的库？原生接口与 Python 是否共享 GPU 解码器？已存在的论文目录有无进入 wheel？ |

```bash
# 合并提交按第一父提交看增量。以并行写入为例
git -C FastLanes diff 6d56533^1 6d56533 -- src/encoder test/src/unit_tests
# 查看初审预览的两处性能改动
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

两种 CUDA 组合复用同一份基础 wheel。**本轮沿用 ABI 1，三个包的预览版本已更新。** 请从固定提交重建，使用独立的安装前缀、构建目录和虚拟环境，避免复用同名旧 wheel。GPU 库调用 0.1.8 新增的 compile_vector_read_plan 重载，CPU 库、GPU 库和原生客户端需配套构建。以下步骤假设系统已提供 CMake 和 Ninja，构建工具与运行时依赖分开安装。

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
python -m pip install --no-index --find-links "$WHEELS" 'pyfastlanes==0.1.8.dev1'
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

应看到 `wheel 0.1.8.dev1 core 0.1.8 rows 2051`。前者为 Python 分发版本，后者为原生接口版本。继续用同一个 wheel 作为 CMake 安装前缀。

```bash
cd "$ROOT"
FLS_PREFIX=$(python -c 'from importlib.metadata import distribution; print(distribution("pyfastlanes").locate_file("pyfastlanes"))')
cmake -S kit/examples -B build-cpu-example -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$FLS_PREFIX"
cmake --build build-cpu-example
(cd cpu-demo && ../build-cpu-example/cpu_write)
```

[程序](examples/cpu_write.cpp) 通过 `read_memory(columns, groups)` 输入两组各 1,024 个 `int16_t`，`to_fls("signal.fls", 2)` 使用两个编码 worker。它还检查范围读取和 CPU 解压后的全部值。预期 `CPU rows 2048, first -300`。示例强制使用 FFOR I16，以便同一份文件也可被 GPU 读取。CPU 支持的类型和编码范围更广。

**C++ 输入视图。** `read_memory` 复制输入。要选择、重排或重复某列，在调用前按所需顺序组织 `MemoryColumn` 数组。未实现的 CPU `Connection::project()` 已移出预览 API，GPU 物理列选择不受影响。要修改数据，更新源数组后重新调用 `read_memory`。

```cpp
const auto view = writer.get_table();
const auto rows = view.row_count(0);
const auto samples = view.values<int16_t>(0, 0); // 第一个行组的第一列，只读
```

视图随连接销毁、重置或换表失效。自动规划可能收窄物理类型，规划后应按当前物理类型重新取得列视图。读回并物化的独立表仍支持行组访问。

**C++ 编码规划。** 可以在 `read_memory(columns)` 和 `to_fls(path)` 之间调用 `spell()`。重新加载表或修改编码策略、采样大小会使旧规划失效。自动规划已把某列收窄到另一物理类型时，先设置新策略，再重新读入原始数据。直接对已转换的表强制编码会在创建文件前抛出 `std::invalid_argument`。

`force_schema` 按列指定编码。`force_schema_pool` 允许混用不同类型的编码，例如双精度列与有符号 64 位整数列可共用 `{EXP_UNCOMPRESSED_DBL, EXP_UNCOMPRESSED_I64}`。规划器逐行组、逐列筛选可独立使用的编码。强制类型不符或某列没有合适候选时，异常会列出列名与请求的编码。改正后可沿用输出路径。

对 `float` 和 `double`，强制普通或跨向量 RLE 遇到负零会在写前失败。使用常量与原始编码组成的候选池时，只有位模式相同的值才能选常量，载荷从样本复制 4 或 8 字节。无可用候选时写前报错。`verify_fls` 检查文件头尾，验证列值还需实际读回。

**输出文件。** `to_fls` 仅新建目标、外置 `table_descriptor.fbb` 和启用详细输出时的 `.json`。同一目录存放多个表时用 `inline_footer()`，或为各表使用不同目录。编码、写入或关闭文件抛出异常时，连接会清理这次新建的输出并丢弃不完整的计划。已有文件保持原样。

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
# 定向测试使用仓库内数据，避免配置时下载外部数据全集
export FASTLANES_DATA_DIR="$ROOT/FastLanes/data"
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

本轮原生 SDK 版本为 0.1.8。Linux 安装的共享库使用 `libFastLanes.so.1` 和 `libFlsGpu.so.1`，只安装带 ABI 号的库。请使用下方导出的 CMake 目标。旧版 0.1.4 的原生消费者与新版库不能混用。磁盘上的 FLS 版本标记仍为 0.1.4。

[可直接编译的 CMakeLists.txt](examples/CMakeLists.txt) 使用 C++20。已有项目只需为用到的组件链接对应 target。

```cmake
find_package(FLS 0.1.8 EXACT CONFIG REQUIRED COMPONENTS core gpu)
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

SDK 的 `Buf` 只能移动。需要独立副本时用 `destination.Clone(source)`。通过 `Swap` 借来的缓冲区在移动后仍由原所有者管理，要保证借用期间原存储有效。编码器的每个输出槽从 64 KiB 起步，随行组增长并复用。64 个活动槽的初始容量合计从 8 GiB 降至 4 MiB。这只是初始分配量，实际内存还取决于触页和后续扩容。普通 `Buf()` 的默认容量仍为 128 MiB。

[GPU 示例](examples/gpu_decode.cpp) 的第二部分演示自定义格式解析器应该交给 SDK 的数据。给两列同时填写 `EXP_CONSTANT_I16` 和匹配的 `CONSTANTColumn<int16_t>`，值分别为 17 和 −33。只设置载荷会在表达式解析时报 `unsupported operator token`。

```cpp
gpu::resolve_dependencies(group);
const uint8_t selected[] = {1};
gpu::DecodeContext context;
const gpu::RowgroupRequest requests[]{{group, 0, selected}};
auto batch = context.decode_async(requests);
```

- `columns` 为空表示全列，`vectors == nullptr` 表示整个行组。指向空列表的非空指针会抛出 `std::invalid_argument`。每个选中索引是连续 1、2 或 4 个完整向量的起点，宽度由 `unpack_n_vectors` 指定。
- 每个解码列的物理值数必须等于 `n_values = n_vecs × 1024`。只有最后一个向量可补齐。例如 1,025 行应设置 `n_tuples = 1025`、`n_vecs = 2`、`n_values = 2048`，并提供对应的物理载荷。整组解码后只消费前 1,025 个逻辑值。
- 输出的 `index` 是原物理列号加 `output_base`，与返回数组的顺序可以不同。字典和别名要在裁剪之前解析。
- 输入数据和后备存储至少保留到解码完成。一个 `DecodeContext` 同时只持有一个在用批次。`batch.i16()[0].data` 是设备指针。示例在 `batch.stream()` 上拷回一个值，并在同步之后调用 `release_after_wait()`。多流应用还要等待所有消费流完成，释放后视图失效。
- `Reader::decompress()` 输出可在主机访问的表。行组与列视图依赖 `Table` 的生命周期。`stable_read` 读取的是标准 FLS，FastLens 图像存储从第 7 节的 `manifest.bin` 进入。

<a id="wheels"></a>
## 6　构建并安装三种 Python 分发包

| 安装选择 | 分发与版本（以 cu128 为例） | 用法 |
| --- | --- | --- |
| `pyfastlanes` | `pyfastlanes==0.1.8.dev1` | `import pyfastlanes`、`FLS::core` |
| `pyfastlanes[gpu]` | 上一项加 `pyfastlanes-gpu==0.1.8.dev1+cu128` | 安装共享库、头文件、CMake `FLS::gpu` 和 CUDA runtime。没有同名 `import pyfastlanes_gpu` |
| `pyfastlanes[fastlens]` | 再加 `pyfastlanes-fastlens==0.1.0.dev5+cu128`、匹配的 Torch 与 NumPy | `fastlens` 命令、`from fastlens.torch import ...` |

方括号是 pip 的可选依赖语法。版本后缀由构建决定。**只给 pip 一个 CUDA 子目录**，环境变量 `FLS_CUDA_VARIANT` 本身不能让 pip 根据显卡选包。

GPU 包精确依赖基础包，FastLens 精确依赖带对应 CUDA 后缀的 GPU 包和 Torch。本机分别用两种 CUDA 组合离线试装。两组配套版本均通过，10 组跨版本或跨 CUDA 的冲突组合均被 pip 拒绝。

### 6.1 生成 wheel 目录

先完成第 3 节和第 4.1 节。基础 wheel 在 `$WHEELS/`，GPU 和 FastLens wheel 及其运行依赖放在 `$WHEELS/$V/`。下面先从 PyTorch 官方索引获取相应 CUDA 构建，再下载依赖，便于后续离线安装。依赖较大，需预留下载、构建和两套环境的空间。已有对应完整 wheel 目录时，直接到 6.2。

```bash
cd "$ROOT"
source build-env/bin/activate
VAR="$WHEELS/$V"
mkdir -p "$VAR"
python -m pip install --no-index --find-links "$WHEELS" 'pyfastlanes==0.1.8.dev1'

export CMAKE_ARGS="-DCUDAToolkit_ROOT=$CUDA_HOME"
python -m pip wheel --no-deps --no-build-isolation -w "$VAR" ./FastLanes/gpu

# torchvision 和 Pillow 供第 9 节测试使用
python -m pip download --no-deps --only-binary=:all: --dest "$VAR" \
  --index-url "https://download.pytorch.org/whl/$V" \
  "torch==2.11.0+$V" "torchvision==0.26.0+$V"
python -m pip download --only-binary=:all: --dest "$VAR" \
  --find-links "$WHEELS" --find-links "$VAR" \
  "pyfastlanes-gpu==0.1.8.dev1+$V" "torch==2.11.0+$V" \
  "torchvision==0.26.0+$V" numpy pillow

python -m pip install --no-index --only-binary=:all: \
  --find-links "$WHEELS" --find-links "$VAR" \
  "pyfastlanes-gpu==0.1.8.dev1+$V" "torch==2.11.0+$V" numpy
python -c 'import torch; print(torch.__version__, torch.version.cuda)'
python -m pip wheel --no-deps --no-build-isolation -w "$VAR" ./FastLens
unset CMAKE_ARGS
deactivate
```

`--no-deps` 用在逐个构建 wheel 时。安装到用户环境时要让 pip 正常解析依赖。若只用 C++ GPU SDK，在构建 `./FastLanes/gpu` 后执行下面的命令即可跳到 6.2，省去 Torch 与 FastLens 的下载和构建。完整安装跳过此段。

```bash
python -m pip download --only-binary=:all: --dest "$VAR" --find-links "$WHEELS" \
  --find-links "$VAR" "pyfastlanes-gpu==0.1.8.dev1+$V"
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
  --find-links "$WHEELS" --find-links "$WHEELS/$V" 'pyfastlanes[fastlens]==0.1.8.dev1'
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
assert pyfastlanes.get_version() == "0.1.8"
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

使用 6.2 的完整安装。四张[样图](https://github.com/yuxin370/FastLanes/tree/681b241836c3f24ba94d1b813e44fd0f0c2277b6/fastlens/data/example-jpegs) 都是 512×512、RGB、4:2:0。示例将每分区上限设为 2，方便检验跨分区、乱序和重复读取。真实转换的默认上限为 1,024。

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
- 用自己的目录时，图像 ID 默认按相对路径排序从 0 开始。需要指定顺序时用 `--input-list`。分类标签可用 `--labels-from-folders` 或 `--labels-csv`。训练时应据真实物理顺序生成映射，详见[标签说明](https://github.com/yuxin370/FastLanes/blob/681b241836c3f24ba94d1b813e44fd0f0c2277b6/fastlens/docs/guides/ANNOTATIONS.md)。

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

实际训练请使用真实类别、与转换顺序一致的映射及已确认的摘要。示例只取三个分量的平均 DC 系数，验证整个训练循环，不评估分类准确率。更多细节见 [Direct-DCT](https://github.com/yuxin370/FastLanes/blob/681b241836c3f24ba94d1b813e44fd0f0c2277b6/fastlens/docs/guides/DIRECT_DCT.md) 和 [增强语义](https://github.com/yuxin370/FastLanes/blob/681b241836c3f24ba94d1b813e44fd0f0c2277b6/fastlens/docs/guides/DCT_AUGMENTATIONS.md)。

<a id="checks"></a>
## 9　怎样判断审查通过

### 9.1 原生 SDK 定向测试

使用第 5 节的构建目录。用 `--no-tests=error` 避免筛选条件写错时空跑。先跑小组，再跑 GPU 套件。

```bash
cd "$ROOT"
ctest --test-dir build-sdk --no-tests=error --output-on-failure \
  -R '^(Buffer|ReadSourceTest|MemoryTable|AlpEncoderScratch|ParallelEncoder|FinalLayoutDynamic|TableDescriptorTest)\.'
ctest --test-dir build-sdk/gpu --no-tests=error --output-on-failure \
  -E '^DevicePool\.CachedAllocationsStayOnTheirDevice$'
ctest --test-dir build-lens --no-tests=error --output-on-failure \
  -R '^(CompactDescriptorV3\.|ContainerV1\.|JpegDct\.TransformedGridSupportsArbitraryCoefficientSelections$|JpegDctMixedExpressions\.|FastLensPublicApi|FastLensPackageConsumerSmoke$|FastLensDirectDctRuntime(NoD2H|RejectsD2H)$)'
```

第五轮的第一组定向测试通过 53/53，第二组单卡通过 127/127，第三组的 16 项均在完整 FastLens 套件中通过。

**线程启动失败。** 在本地提取 SDK 的 `parallel_for_views` 和 FastLens 的 `parallel_for_jpeg_dct_items`，用 ASan 和 UBSan 检查正常执行、回调抛错及第 1、2、4 次启动失败。第四轮在第 2、4 次启动失败时触发 `std::terminate`。第五轮两处均能捕获原始异常。另在独立 Linux 测试进程内让 `pthread_create` 在指定次数返回 `EAGAIN`，用两套已安装 SDK 实测稀疏预加载、Compact 分散读取和选列读取。三条路径都返回 `std::system_error`，解除注入后再次读取成功。没有在生产代码加入故障注入开关。

检查调度时，另行运行下面两项。第一项是常规的分组等价性测试，第二项是默认关闭的 1,000 图微基准。

```bash
cd "$ROOT"
ctest --test-dir build-lens --no-tests=error --output-on-failure \
  -R '^JpegDctBlockMajorPlan\.GroupedActiveOutputsMergeRationalOverlapsPerWorkset$'
build-lens/fastlens/tests/fastlens_block_major_access_tests \
  --gtest_also_run_disabled_tests \
  --gtest_filter='*RepresentativeActiveOutputScheduleMicrobenchmark' \
  --gtest_output=xml:"$ROOT/schedule.xml"
```

本机微基准的 4,704,000 次逻辑贡献对应 939,232 次实际访问。按每图 1,176 块展开，1,203,489 项工作集归属和偏移与参考实现完全一致。临时内存峰值为 904,612 字节，参考实现为 17,163,308 字节。

[GPU SDK 工作流](https://github.com/yuxin370/FastLanes/blob/1c1b640a4d9b761df868d366c22b9b7dc0039da0/.github/workflows/gpu-sdk.yml) 默认运行单卡套件。手动勾选 `include_dual_gpu` 后，每个 CUDA 版本另跑一次双卡专项。单卡检查 7 个必测 ID，双卡检查 `DevicePool.CachedAllocationsStayOnTheirDevice`，分别保存 JUnit。缺项、跳过、禁用或未执行都会失败。实测只给专项分配一张卡时，CTest 跳过该项，JUnit 检查返回非零。要复现双卡检查，选两张已获分配的卡，按需替换下面的编号。第一张要匹配原生编译架构。

```bash
FIRST=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
SECOND=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)
CUDA_VISIBLE_DEVICES="$FIRST,$SECOND" ctest --test-dir build-sdk/gpu \
  --no-tests=error --output-on-failure -R '^DevicePool\.CachedAllocationsStayOnTheirDevice$'
```

### 9.2 真实安装包的测试

使用第 6.2 节的完整环境，在源码目录之外运行。`-I` 让解释器从已安装的环境加载 FastLens，测试文件来自源码目录。运行器会自动设置 `FASTLENS_REQUIRE_CUDA_SMOKE=1`，核对两组必测 ID 以及发现、执行、跳过、失败和错误数。

```bash
cd "$ROOT"
python -m pip install --no-index --only-binary=:all: --find-links "$WHEELS/$V" \
  "torchvision==0.26.0+$V" pillow
python -m pip check
unset FASTLENS_BUILD_DIR
python -I "$ROOT/FastLens/fastlens/torch/tests/run_cuda_smoke.py"
```

本次固定版本应得到下列结果。必测 ID 缺失、跳过、执行失败或落入 `unittest` 的 `expectedFailures` 都会使运行器失败。摘要统计所有预计失败，允许新增非必测用例。第一组在两种布局上检查 `record_stream`、释放上一批引用和读取下一批，还验证 Image-major 的投影推理和 PLS 训练中，将除数从 2 改成 −2 后，输出逐值反号。第二组用 Pillow、torchvision 作像素对照，覆盖翻转、双三次插值和非法输入。

```text
test_image_major.py discovered=8 executed=8 skipped=0 failures=0 errors=0 expected_failures=0
test_rgb_imagenet.py discovered=3 executed=3 skipped=0 failures=0 errors=0 expected_failures=0
```

**上游 PR 本机复核。** [#74](https://github.com/cwida/FastLanes/pull/74) `180ffec1` 在 Release、Debug、ASan/UBSan 下各通过 24 项。[#75](https://github.com/cwida/FastLanes/pull/75) `343df3d9` 通过 14 项，另有 11 项通过 TSan。[#76](https://github.com/cwida/FastLanes/pull/76) `9241e0bd` 通过 11 项，Windows 路径仅做源码审查。在 `dev` 的 `91628631` 上本地合并三者后，36 项单元测试和 7 项读取测试通过。上游 CI 单独查看各 PR 的 Checks。

**本轮预览复核。** 使用 Linux x86-64、RTX PRO 6000 和 CPython 3.11。CPU SDK 的 48 项单元测试、9 项读取测试、安装包的 38 项测试及单卡 SDK 的 128 项测试均通过。FastLens 通过 104 项 C++ 测试（含补齐分片及 GPU 环境后重跑的两项）和 70 项 Python 测试。各入口有重叠。本轮未运行双卡专项。

| 安装环境 | 双布局与批次管理 | RGB | 外部消费者和示例 |
| --- | ---: | ---: | --- |
| cu128、Torch 2.11.0 | 8/8 | 3/3 | 通过 |
| cu130、Torch 2.11.0 | 8/8 | 3/3 | 通过 |

两套独立环境均通过 `pip check`、`ldd -r`、双布局 `--verify full`、C++ 写入与 GPU 解码，以及 Python 跨流读取和训练示例。批次测试覆盖单槽统计引用释放和跨分片预取计数。

**第五轮本机复核（历史结果）**使用 Linux x86-64、Clang 18、CPython 3.11 和 RTX PRO 6000 Blackwell。双卡专项另用一张 H100 80 GB。下表为本机测试结果。

| Toolkit 与 Torch | SDK 单卡 | SDK 双卡 | 双布局、投影及跨流 | RGB | 跳过 / 失败 | 每进程共享库 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 12.8 / 2.11.0+cu128 | 127/127 | 1/1 | 5/5 | 3/3 | 0 / 0 | CPU、GPU、CUDA runtime 各 1 份 |
| 13.0 / 2.11.0+cu130 | 127/127 | 1/1 | 5/5 | 3/3 | 0 / 0 | CPU、GPU、CUDA runtime 各 1 份 |

两套 SDK 均通过必测 ID 和零跳过检查。两套 wheel 均在独立虚拟环境通过 `pip check`、双布局 `--verify full`、C++ 解码、DCT 裁剪与频率选择、PLS 训练和推理。纯 CPU 转换器未链接 CUDA 或 Torch。CPU 单元测试通过 134/134，从基础 wheel 运行内存表和读取测试通过 34/34。FastLens 的 CLI 等 Python 测试通过 64/64，模拟接口测试通过 20/20。各入口有重叠。

两份工作流都支持手动验收。仓库变量 `FLS_GPU_CI=true` 可开启受信分支推送检查。GitHub 的每周调度只在默认分支上生效。FastLens 还会记录四张样图的选列读取吞吐，只有仓库设置了对应 CUDA 版本的最低吞吐才据此判定。详见[运行条件](https://github.com/yuxin370/FastLanes/blob/681b241836c3f24ba94d1b813e44fd0f0c2277b6/fastlens/docs/DEVELOPMENT.md)。

启用 `FASTLENS_BUILD_TORCH=ON`，提供训练集、映射和测试分片后，FastLens 原生 CTest 在 RTX PRO 6000 上通过 174/174，零跳过。默认关闭的调度微基准已独立通过。`FastLensDirectDctLifetimeTorchPython` 的 4 项检查包含消费流生命周期测试。`FastLensDirectDctTorchRuntimeSmoke` 用 CUDA 事件确认消费流仍在工作，提前回收量为 0，消费完成后回收了 1 个对象。

```bash
cd "$ROOT"
FASTLENS_DIRECT_DCT_TEST_MANIFEST="$ROOT/python-demo/block/manifest.bin" \
FASTLENS_REQUIRE_CUDA_SMOKE=1 ctest --test-dir build-lens --no-tests=error \
  --output-on-failure -R '^FastLensDirectDct(TorchRuntimeSmoke|LifetimeTorchPython)$'
```

**零载荷分片。** 本轮使用独立重建的 1,000 图样本。按 ImageNet 训练索引顺序，每类选第一张采样为 4:4:4 或 4:2:0 的兼容 JPEG，再按相对路径升序写入。按此顺序排列的相对路径清单（每行一项，LF 换行）的 SHA-256 为 `90a62553f71fe2d34e0c7fed739babca026477cd39972d4a4fda07a3298408be`。6 个零载荷行组落在图像 6、106、286、917，原断言通过。第三轮按源 JPEG 核对 7,875,509 个块，缺失、额外和系数差异均为 0。原始历史分片身份仍未验证。重建容器 `partitions/000000.container` 的 SHA-256 为 `cf227a46ca6d69053b023a1002f6730b4d4dc70d34850e884b5828eaf1203d76`。

```bash
cd "$ROOT"
# 将路径改为上面核对过的重建分片。未设置该环境变量时测试会跳过。
export FASTLENS_COMPACT_V3_ZERO_PAYLOAD_TEST_FILE="$ROOT/strict-1k/dct/partitions/000000.container"
sha256sum "$FASTLENS_COMPACT_V3_ZERO_PAYLOAD_TEST_FILE"
ctest --test-dir build-lens --no-tests=error --output-on-failure \
  -R '^Reader\.CompactV3Strict1kMetadataOnlyIntegration$'
```

### 9.3 检查共享运行库和打包内容

第四轮的 CMake 示例要求 FLS 0.1.6，指定旧的 0.1.5 安装前缀时配置失败。两种 CUDA 环境将新 FastLens wheel 与旧基础包一起交给 pip 解析，均报依赖冲突。

第三轮分别用首轮和第二轮的 0.1.4 头文件构建 CPU 消费者，与 0.1.5 作双向交叉验证。隔离安装目录后，版本不符时 CMake 的 `EXACT` 检查拒绝配置。只提供另一版本的运行库时，动态加载器拒绝启动，匹配组合均能执行。两个 CUDA 版本还分别用第二轮和第三轮的 `gpu_decode` 检查动态依赖。隔离库搜索路径后，4 个匹配组合解析成功，4 个交叉组合在加载阶段被拒绝。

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

再抽查三个 wheel 的内容。应在基础包看到 CPU 库和 CMake 配置，GPU 包拥有 `libFlsGpu.so.1`，FastLens 包提供 CLI 工具和 Torch 扩展。注意检查是否夹带论文、模型、数据和 benchmark。

```bash
cd "$ROOT"
for w in "$WHEELS"/pyfastlanes-*.whl "$WHEELS/$V"/pyfastlanes_*.whl; do
  echo "$w"
  python -m zipfile -l "$w" | grep -E 'libFastLanes\.so|libFlsGpu\.so|FLS(Config|GpuTargets)\.cmake|fastlens/bin/|_fastlens_direct_dct|/(paper|benchmarks?)/|^fastlens/data/|\.pt(h)? '
done
```

### 9.4 性能复核和问题反馈

#### 第六轮 SDK 与 FastLens 复测

**当前未通过严格零回退验收。** 以下均为本地测量。CPU 为 Xeon Gold 5318Y，运行时有其他任务共享 CPU。各项变化按两版中位数计算，耗时换算吞吐时取倒数。

**SDK 读取。** 固定 FastLens，分别加载元数据复用前的 0.1.7 和本轮 0.1.8。共 6,144 个行组，每组 64 列。预热后交替运行 14 对，选列取第 0 至 3 列，乱序使用同一种子。批读检查返回顺序。下表单位为行组/秒。

| 请求 | 单组旧版 → 本轮 | 吞吐变化 | 每批 32 组旧版 → 本轮 | 吞吐变化 |
| --- | ---: | ---: | ---: | ---: |
| 顺序全列 | 71,261 → 71,201 | −0.08% | 71,596 → 71,557 | −0.06% |
| 乱序全列 | 66,700 → 67,843 | +1.71% | 64,191 → 63,379 | −1.26% |
| 顺序选列 | 48,132 → 70,144 | +45.73% | 47,774 → 71,511 | +49.69% |
| 乱序选列 | 46,047 → 67,393 | +46.36% | 45,538 → 69,456 | +52.52% |

**SDK 编码。** 64 个 int16 列、1,048,576 行、32 个行组。内存装载后只计 `to_fls()`，预热后交替测 10 对。1、2、4、8 线程的本轮中位耗时分别为 687、381、193、127 ms。旧预览 0.1.6 分别为 765、700、668、635 ms。两份构建的指令集选项有差异，不能将全部变化归因于并行规划。各线程输出均与单线程参考文件逐字节相同（18,513,179 字节）。同编译参数的独立 CPU 实验见 [PR #75](https://github.com/cwida/FastLanes/pull/75)。

**数值验证。** R4.O2 在 MV2-DCT24、MV2-DCT32 上分别验证 crop224 和 full448，每组 50,000 张。输入、logits 的最大绝对误差均为 0，所有预测一致。Fig. 10 的 D3、D15 分别比较 8,194 个 CPU-DCT 样本，输入和标签逐元素一致。这里没有重测两款目标 GPU 的完整 Fig. 10 时间。

**R1.O3 转换。** 采用同一份源图顺序、Clang Release、`-march=native`、tcmalloc 和 CPU 12–23、60–71。布局线程为 24，同时处理 8 个分片，每片解码和编码各 4 线程。按相反顺序交替测量，历史和同期参考均为 `77ef22f1`。表中转换耗时不含排序，最后一列再加上独立测量 3 次的排序和标签准备中位数。单位为秒。

| 数据集 | 配对数 | 历史优化值 | 同期参考 | 本轮转换 | 相对同期吞吐 | 相对历史吞吐 | 本轮含排序 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 验证集 50,000 | 8 | 16.324 | 22.925 | 23.567 | −2.72% | −30.73% | 24.344 |
| 训练集 1,281,167 | 2 | 350.822 | 468.313 | 479.845 | −2.40% | −26.89% | 494.224 |

每次转换的清单都与参考相同。首轮逐字节比较两版输出中的 DCT 系数，验证集 49 个分片、训练集 1,252 个分片全部一致。两套输出大小分别为 4,257,925,876 和 106,356,949,812 字节。两版在同一组 24 个逻辑 CPU 上运行时，其他进程占用的核数中位数为 8.9–9.4。同期参考本身也慢于历史值，不能将历史差距全部归因于代码。

**GPU 读取。** RTX PRO 6000，默认双槽，1,024 张，每批 64 张。首批从启动已预热的流水线到第一批完成同步，吞吐另跑完整请求。每版 4 个进程各测 3 次吞吐。Block-major 追加 4 对首批计时。文件读取和工作集上传单独统计，表中为累计字节数，两版相同。每组首批对照了 Y 或 RGB 张量。

| 布局及输入 | 参考 → 本轮首批 (ms) | 参考 → 本轮吞吐 (张/秒) | 文件读取 | 上传 | 本轮瞬时内存峰值 (字节) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Block-major 全频 DCT | 140.54 → 104.25 | 788 → 890 | 1,176,740,272 | 1,519,057,664 | 138,338,841 |
| Block-major RGB | 83.94 → 112.18 | 962 → 1,149 | 1,158,038,592 | 1,310,468,480 | 153,626,021 |
| Image-major 前 4 列 | 47.48 → 23.16 | 1,707 → 4,142 | 17,757,596 | 74,667,176 | 10,485,760 |

RGB 首批延迟增加 33.65%，未达到零回退目标。

**MobileNetV2-DCT24 短测。** 同卡、同一检查点和数据，使用 FP32 和 64 张的小批次。每次推理处理 1,024 张，训练使用 PLS 每轮前 16 步。每个进程对每个场景预热一次再测 3 次，交换两版的运行顺序。最初每版 6 次推理的吞吐变化为 Block-major −1.61%、Image-major −5.19%。追加 4 对后，下表汇总所有测量，参考版本为 `77ef22f1`。

| 阶段 | 布局 | 每版测量次数 | 参考 (张/秒) | 本轮 (张/秒) | 吞吐变化 |
| --- | --- | ---: | ---: | ---: | ---: |
| 推理 | Block-major | 18 | 3,658.05 | 3,692.06 | +0.93% |
| 推理 | Image-major | 18 | 1,439.32 | 1,440.46 | +0.08% |
| 训练 | Block-major | 6 | 173.23 | 217.68 | +25.66% |
| 训练 | Image-major | 6 | 150.69 | 156.50 | +3.86% |

**训练轨迹。** 单独启用确定性计算，比较前 16 步的样本顺序、增强后输入、标签、logits 和损失。两种布局的样本顺序和标签均与参考一致。每种布局、每种裁剪策略各比较 308,281,344 个输入元素。共享裁剪（种子 317）有 76 个不同，独立裁剪（种子 11997733）有 213 个不同。两次诊断的种子不同，不能据此比较两种裁剪策略。临时对照只将 8 倍上采样换回旧取整路径，两种布局和策略的输入、logits 与损失差异均归零。候选版保留经 R4.O2 验证的修复。MobileNet 的 R3.O4 两种裁剪策略均需复测收敛。

H100、RTX 4090 上的 R4.O1 全部 16 组、受影响的 R3.O8 最佳配置和 Fig. 10 正式计时仍待复测。上面的单卡短测不能用于替代这些结果。

#### 第五轮稀疏读取与清零

用第 7 节的 Image-major 样例创建 `DirectDctReader`，调用 `reader.read([3, 2, 1, 0], VALIDATION, coefficients=cols)`，不加裁剪，读取 24 个行组。两套 CUDA 的结果一致。清零量按本次选列调用申请的缓冲长度 `compact_batch_buffer_requested_bytes` 和 SDK 的整块清零路径计算。上传量取工作集的 `workset_upload_dma_bytes`，包括压缩载荷之外的数据。

| 选列 | 逻辑字节 | 文件读取字节 | 主机清零字节 | 工作集上传字节 |
| --- | ---: | ---: | ---: | ---: |
| `[0]` | 25,475 | 25,475 | 438,055 | 450,183 |
| `[0, 1, 2]` | 69,891 | 69,891 | 438,055 | 478,287 |
| `[5, 0, 2]` | 66,497 | 105,563 | 438,055 | 476,407 |

**第五轮保留整块清零。** 调用方可复用缓冲区，未读区域和对齐间隙须保持为零。用两个分片各自倒序的行组和重建样本的零载荷行组，核对了复用后的完整缓冲内容和末端边界。

另在 Xeon Gold 5318Y 单核上对照整块清零和只清间隙。按两个分片的实际计划执行热缓存 `pread`，间隙已预先算好。每种方法预热 50 次，交替先后顺序运行 20 对，每次取 500 次操作的均值。选 `[0]` 时，两个分片的中位耗时分别从 9.31 变为 9.29 µs、从 8.78 变为 8.79 µs。选 `[5, 0, 2]` 时分别从 13.79 降至 13.19 µs、从 12.50 降至 11.89 µs。该对照只计清零和读取，未计间隙计算、解码和上传。下文 H100 吞吐和显存数据保留各轮原始版本，第五轮没有重测模型性能。

#### 第四轮选列读取与 CPU 规划

用第 7 节的两份 Store 和 [dct.py](examples/dct.py) 的图像 ID、裁剪和翻转参数，在 H100 上读一批。下表的分母为 `batch.metrics.logical_bytes`，包含依赖列并去重。分子为 `batch.metrics.physical_bytes`，包含同页合并时跨过的间隙。这里统计向文件请求的压缩载荷，页缓存命中时也会计入。两套 CUDA 组合的新版本读数相同，旧版对照为第三轮 cu128。

| 布局 | 选列 | 逻辑字节 | 读取字节 | 第三轮报告 | 第四轮报告 |
| --- | --- | ---: | ---: | ---: | ---: |
| Image-major | `[5, 0, 2]` | 50,541 | 81,760 | 1.0000× | 1.6177× |
| Image-major | `[0, 12, 24]` | 36,949 | 40,523 | 1.0000× | 1.0967× |
| Image-major | `[0, 1, 2]` | 52,935 | 52,935 | 1.0000× | 1.0000× |
| Block-major | `[5, 0, 2]` | 71,768 | 71,768 | 1.0000× | 1.0000× |

Image-major 的 18 个行组按各自的请求量计数。此次修正改变了统计值，四个样例容器与第三轮逐字节一致。对全列和四种子集分别读取，两种布局的 Y 与 CbCr 张量均完全一致。

CPU 对照将第三轮和第四轮 Release 共享库分别链接到相同的 C++ 消费程序。240 组合成输入的范围及全部统计字段相同，覆盖乱序文件偏移、重复选择、别名和字典依赖、空载荷及同页合并开关。计时用 Xeon Gold 5318Y 的同一逻辑核、1,024 个行组、每组 64 列、每列 2,048 字节、4 KiB 页。从第 0 列开始等距选列。每种列数交替先后跑 20 对独立进程，每进程预热 3 次，再取 8 次规划的平均耗时。

| 选列数 | 第三轮中位耗时 | 第四轮中位耗时 | 两版中位数之比 | 95% 配对区间 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 7.011 ms | 0.416 ms | 16.85× | 16.57× 至 17.05× |
| 8 | 8.819 ms | 0.937 ms | 9.41× | 9.25× 至 9.49× |
| 64 | 19.164 ms | 2.362 ms | 8.11× | 8.01× 至 8.29× |

每组用 NumPy `default_rng(20261227)` 按先后顺序分层重采样 100,000 次，保留完整进程对，报告比值的第 2.5 和 97.5 百分位数。这些加速只覆盖 CPU 读取规划。

<a id="h100-round4"></a>
#### 第四轮 H100 复测 · MobileNet24 Image-major 推理

**第四轮相对第三轮为 +0.117%，95% 配对区间为 −0.140% 至 +0.871%。** 四组主指标的区间均跨零。现有数据不足以判定持续提速、回退或等效。未预设吞吐损失上限或显存预算。

2026-12-28 沿用[第三轮的构建和计时方法](#h100-round3)，将第四轮安装包（SDK `2a6b82f`、FastLens `858758d`）与三个基线分别配对。首轮使用重建 1，第二轮和第三轮也使用上次测量时的独立安装目录。每组的两版都在本次重新计时。

测试在 H100 80 GB 上使用 CUDA 12.8、Torch 2.11.0+cu128 和 FP32。批大小为 64，使用 8 个主机线程和 512 MiB 解码工作集。CPU 与内存绑定 NUMA 节点 0。主计时前预热模型 20 批，确认 49 个分片的页缓存全部驻留。计时从创建读取器开始，涵盖 50,000 张图的推理、指标计算和预测回传。

| 对照基线 | 基线 → 第四轮（图/秒） | 中位数之比减一 | 95% 配对区间 | 逐对变化中位数 | 第四轮较慢 | 前 10 对 / 后 10 对主指标 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 首轮 | 2111.17 → 2198.45 | +4.134% | −0.219% 至 +4.778% | +0.057% | 9/20 | +0.009% / +0.052% |
| 第二轮 | 2199.16 → 2201.38 | +0.101% | −0.260% 至 +0.460% | +0.111% | 8/20 | −0.246% / +0.592% |
| 第三轮 | 2111.01 → 2113.47 | +0.117% | −0.140% 至 +0.871% | +0.271% | 6/20 | +0.415% / +0.271% |
| 首轮复测 | 2289.74 → 2293.20 | +0.151% | −0.061% 至 +0.536% | +0.198% | 6/20 | +0.173% / +0.186% |

**首轮对照的 +4.134% 对采样时段很敏感。** 前 10 对的两版吞吐均在约 2,100 图/秒，后段均升至约 2,290 图/秒。第 11 对跨过了这次变化，读数为 2,086.76 和 2,294.90。合并后，首轮的两个中央读数都来自较慢时段，第四轮的中央读数分居两个时段。单独去掉第 11 对，主指标变为 −0.300%。表中保留全部 20 对，另列事后独立复测的 20 对。复测没有重现相同幅度的变化。这些读数无法确定时段变化的成因。

**读取与正确性。** 四版各做一次 128 图检查，首批统计均记录了 6,144 个行组，全部系数都被选中，按列范围读取的行组数为 0。16 次显存测量中，每次完整推理均选择 300,000 个向量，读取 3,471,730,624 字节，上传 8,374,996,821 字节。这个负载不能用来估计选列规划的加速比。160 次主计时和 16 次显存测量的样本顺序及逐图前五项预测都与参考结果一致，Top-1 为 67.704%，Top-5 为 88.010%。

**显存。** 每组在第 10 对和第 20 对后分别用独立进程测两版显存。16 次计时窗口内的进程采样峰值均为 4,384 MiB，每次有 148 至 168 个样本，采样间隔中位数为 143.0 至 148.7 ms，可能遗漏短峰。Torch 分配峰值为 683.57 MiB，保留峰值为 1,136 MiB，两者与进程显存有重叠。

<details>
<summary>展开第四轮 80 对吞吐读数和区间复算方法</summary>

单位为图/秒，每两列组成一组比较。奇数对按第三轮、首轮、第二轮的顺序比较，每组先跑基线。偶数对反转比较顺序，每组先跑第四轮。最后两列为单独的首轮复测，沿用相同的先后规则。首轮对照第 12 对启动时与双卡测试重叠，计时程序停止该次试跑，等待空闲后重跑。表中只列完整进程对。

每组用两版各 20 个吞吐读数的中位数计算主指标。逐对变化先算同一对的第四轮吞吐除以基线吞吐减一，再取中位数。区间针对主指标，每组重新初始化 NumPy `default_rng(20261226)`，依次对第 1–10 对中的奇数、偶数和第 11–20 对中的奇数、偶数生成 4 组下标，每组用 `choice` 有放回抽取 100,000 × 5 个完整对。合并每行的 20 对重算主指标，取第 2.5 和 97.5 百分位数。相邻进程可能相关。

| 对次 | 首轮 | 第四轮 | 第二轮 | 第四轮 | 第三轮 | 第四轮 | 首轮复测 | 第四轮复测 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2096.569389 | 2085.588266 | 2085.781791 | 2087.165154 | 2097.577126 | 2096.308466 | 2314.823394 | 2310.912901 |
| 2 | 2084.684579 | 2086.963255 | 2082.481340 | 2075.244025 | 2079.244955 | 2077.254772 | 2289.896911 | 2294.260345 |
| 3 | 2106.584833 | 2109.391525 | 2118.001209 | 2095.013919 | 2092.776385 | 2101.327204 | 2286.255094 | 2288.570119 |
| 4 | 2095.886806 | 2089.318237 | 2103.522019 | 2115.627614 | 2090.390006 | 2104.555577 | 2291.132168 | 2304.342861 |
| 5 | 2115.747982 | 2101.439374 | 2097.927284 | 2096.057171 | 2084.981620 | 2087.245905 | 2304.235015 | 2313.057949 |
| 6 | 2098.149803 | 2099.387673 | 2096.491628 | 2099.745633 | 2105.587651 | 2111.486768 | 2284.644593 | 2294.535588 |
| 7 | 2078.315459 | 2095.726411 | 2070.740203 | 2092.168224 | 2096.294262 | 2099.189197 | 2315.509874 | 2291.576008 |
| 8 | 2098.333611 | 2085.790355 | 2099.567895 | 2088.638276 | 2089.608841 | 2085.104878 | 2278.626968 | 2305.956507 |
| 9 | 2098.293792 | 2101.291945 | 2100.649789 | 2087.584623 | 2116.433665 | 2111.657306 | 2296.512986 | 2292.132510 |
| 10 | 2077.722416 | 2104.043348 | 2105.085992 | 2115.143748 | 2077.898563 | 2102.800156 | 2295.928112 | 2300.444090 |
| 11 | 2086.758003 | 2294.896395 | 2280.323763 | 2288.403728 | 2092.865611 | 2115.284491 | 2282.621081 | 2297.683290 |
| 12 | 2287.407210 | 2309.909000 | 2305.016810 | 2304.829743 | 2295.934671 | 2304.690781 | 2309.135712 | 2281.052689 |
| 13 | 2311.139477 | 2310.832934 | 2285.643544 | 2292.160453 | 2286.403081 | 2309.190872 | 2286.459340 | 2291.002522 |
| 14 | 2293.532673 | 2287.504282 | 2303.651494 | 2293.337550 | 2293.187781 | 2285.513154 | 2289.580944 | 2290.984772 |
| 15 | 2287.847675 | 2289.640794 | 2282.007763 | 2316.936337 | 2289.743054 | 2303.468926 | 2282.837370 | 2304.879574 |
| 16 | 2289.927308 | 2291.168319 | 2284.102967 | 2312.973918 | 2287.751131 | 2286.262926 | 2298.423163 | 2287.791844 |
| 17 | 2296.251470 | 2289.456087 | 2295.778461 | 2295.419112 | 2287.911265 | 2305.808302 | 2292.091841 | 2280.898195 |
| 18 | 2282.144056 | 2293.455478 | 2286.278697 | 2287.135906 | 2284.813486 | 2287.835559 | 2277.987454 | 2287.392545 |
| 19 | 2302.787683 | 2292.395686 | 2286.896491 | 2314.230781 | 2279.071087 | 2293.711631 | 2286.802041 | 2308.975604 |
| 20 | 2311.674369 | 2310.271702 | 2293.487538 | 2316.825914 | 2288.342037 | 2294.334504 | 2279.422829 | 2290.800837 |

</details>

#### 前三轮对照记录

**首轮小范围读取复测**使用同一台 Xeon Gold 5318Y 的固定逻辑核，两个 SDK 都读取同一个 307,512 字节的 Image-major 容器。每版 5 个独立进程，交替运行。每种方式预热 1,000 次，轮换顺序计时 5 轮，每轮 50,000 次。先取各进程轮均耗时的中位数，再取 5 个进程的中位数。

| 热缓存读取 | 初审 SDK `aec9dd4` | 修复 SDK `70b11e9` | 耗时变化 |
| --- | ---: | ---: | ---: |
| `RangeReader::Read` 64 B | 4,687.15 ns | 2,587.99 ns | −44.79% |
| `RangeReader::Read` 4 KiB | 4,852.83 ns | 2,747.77 ns | −43.38% |

两次构建中，文件版 `ReadSource::ReadRange` 对照耗时变化分别为 +0.26% 和 +0.16%。这项测量只覆盖热缓存读取。训练和推理吞吐须单独测量。

<a id="h100"></a>
#### 首轮修复与初审版的 H100 训练和推理

以下为首轮修复的历史结果。**八组测试的采样峰值显存都与初审版相同。** 四组训练和 SwinV2 Image-major 推理的吞吐中位数提高。SwinV2 Block-major 训练有 3/5 轮低于初审版，同轮变化率的中位数为 −0.190%。其余三组推理低了 0.033%–0.285%，其中 MobileNet24 Image-major 有 4 轮低于配对的初审版。每组新旧版本的五轮吞吐范围都有重叠，这些结果不足以宣称没有性能回退。

2026-12-25 在同一张 H100 80 GB 上交替运行两套已安装的 wheel，分别为初审版（SDK `aec9dd4`、FastLens `32b48c0`）和修复版（SDK `70b11e9`、FastLens `a1eba08`）。使用同一套 ImageNet-512 数据、预处理、模型、CPython 3.11、Torch 2.11.0+cu128、CUDA 12.8 和 512 MiB 解码工作区。每个进程都核对了 FastLens 扩展、`libFastLanes.so` 和 `libFlsGpu.so` 的实际加载路径。CUDA 13.0 的功能验证见第 9.2 节。

- 训练使用 PLS、BF16 自动混合精度和 4,096 张图的准备池。每个微批 64 张，累积 16 次。预热 32 次参数更新后恢复初始状态，计时 64 次更新，共 65,536 张不同图像。
- 推理使用 FP32。MobileNet24 取 448 × 448 中心裁剪，每批 64 张。SwinV2 在 DCT 域缩放整图，每批 50 张。模型预热 20 批。计时从创建读取器开始，直到完成 50,000 张图的预测回传和指标计算。
- 每个版本的每项负载用 5 个独立进程计时，表中吞吐和整段耗时均取中位数。用原始吞吐计算 `100 × (修复版 / 初审版 − 1)%`。另起进程记录显存，每次查询后等待 100 毫秒。加上查询开销，16 次运行的采样间隔中位数在 138 至 149 毫秒之间，短时峰值可能漏采。一次中断的计时已补跑，只计完整轮次。两版合计 116 个完成进程，含 80 个计时、16 个检查、16 个显存采样和 4 个训练输入核对进程。

| 模型 | 任务 | 布局 | 初审版（图/秒） | 修复版（图/秒） | 变化 | 耗时（秒，初审 → 修复） | 峰值显存（MiB，初审 → 修复） |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| MobileNet24 | 训练 | Block-major | 2639.45 | 2658.31 | +0.715% | 24.829 → 24.653 | 12,574 → 12,574 |
| MobileNet24 | 训练 | Image-major | 1728.01 | 1735.55 | +0.437% | 37.926 → 37.761 | 12,478 → 12,478 |
| MobileNet24 | 推理 | Block-major | 5668.27 | 5666.38 | −0.033% | 8.821 → 8.824 | 4,384 → 4,384 |
| MobileNet24 | 推理 | Image-major | 2323.16 | 2316.53 | −0.285% | 21.522 → 21.584 | 4,384 → 4,384 |
| SwinV2 | 训练 | Block-major | 2131.43 | 2135.32 | +0.182% | 30.747 → 30.691 | 9,678 → 9,678 |
| SwinV2 | 训练 | Image-major | 1918.12 | 1929.51 | +0.594% | 34.167 → 33.965 | 9,454 → 9,454 |
| SwinV2 | 推理 | Block-major | 1185.28 | 1184.41 | −0.074% | 42.184 → 42.215 | 3,570 → 3,570 |
| SwinV2 | 推理 | Image-major | 1172.53 | 1174.43 | +0.162% | 42.643 → 42.574 | 3,506 → 3,506 |

<details>
<summary>逐轮吞吐与波动范围（图/秒，按实际执行顺序列出各版本的五轮）</summary>

| 模型 / 任务 / 布局 | 版本 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 第 4 轮 | 第 5 轮 | 最小–最大 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MobileNet24 / 训练 / Block-major | 初审 | 2658.06 | 2641.41 | 2621.99 | 2639.45 | 2606.85 | 2606.85–2658.06 |
| MobileNet24 / 训练 / Block-major | 修复 | 2678.16 | 2526.94 | 2591.77 | 2697.94 | 2658.31 | 2526.94–2697.94 |
| MobileNet24 / 训练 / Image-major | 初审 | 1757.95 | 1699.08 | 1709.93 | 1734.93 | 1728.01 | 1699.08–1757.95 |
| MobileNet24 / 训练 / Image-major | 修复 | 1773.74 | 1715.44 | 1709.18 | 1737.78 | 1735.55 | 1709.18–1773.74 |
| MobileNet24 / 推理 / Block-major | 初审 | 5677.85 | 5691.98 | 5668.27 | 5666.60 | 5660.45 | 5660.45–5691.98 |
| MobileNet24 / 推理 / Block-major | 修复 | 5621.25 | 5683.15 | 5666.38 | 5678.38 | 5666.01 | 5621.25–5683.15 |
| MobileNet24 / 推理 / Image-major | 初审 | 2334.12 | 2323.16 | 2326.89 | 2320.00 | 2320.02 | 2320.00–2334.12 |
| MobileNet24 / 推理 / Image-major | 修复 | 2321.13 | 2310.47 | 2316.53 | 2301.78 | 2330.55 | 2301.78–2330.55 |
| SwinV2 / 训练 / Block-major | 初审 | 2123.71 | 2126.55 | 2146.49 | 2131.43 | 2152.32 | 2123.71–2152.32 |
| SwinV2 / 训练 / Block-major | 修复 | 2119.68 | 2135.32 | 2161.12 | 2079.28 | 2144.85 | 2079.28–2161.12 |
| SwinV2 / 训练 / Image-major | 初审 | 1962.65 | 1918.12 | 1953.51 | 1901.22 | 1891.36 | 1891.36–1962.65 |
| SwinV2 / 训练 / Image-major | 修复 | 1938.14 | 1929.55 | 1881.09 | 1926.43 | 1929.51 | 1881.09–1938.14 |
| SwinV2 / 推理 / Block-major | 初审 | 1184.69 | 1184.15 | 1188.60 | 1187.65 | 1185.28 | 1184.15–1188.60 |
| SwinV2 / 推理 / Block-major | 修复 | 1185.70 | 1182.33 | 1190.40 | 1183.56 | 1184.41 | 1182.33–1190.40 |
| SwinV2 / 推理 / Image-major | 初审 | 1172.53 | 1172.99 | 1173.92 | 1169.10 | 1172.34 | 1169.10–1173.92 |
| SwinV2 / 推理 / Image-major | 修复 | 1180.22 | 1174.43 | 1177.88 | 1170.48 | 1171.33 | 1170.48–1180.22 |

</details>

#### 首轮正确性与 I/O 核对

每个模型先在两种布局间逐项比较 4,096 张图的输入张量、标签和顺序，再核对两个版本的结果。训练初始状态和计时段的样本顺序一致，损失有限，参数发生更新。SwinV2 的训练损失有微小波动，没有逐位比较训练后的权重。推理每轮的 50,000 个样本 ID 和前五项预测一致。MobileNet24 和 SwinV2 的 Top-1 准确率分别为 67.704% 和 79.370%。

显存采样进程按训练准备池或推理分片汇总。每项训练的 16 次记录、每项推理的 49 次记录中，两版的所选向量数、压缩数据读取量和上传量逐项相同。

两版在训练输入核对和推理首批检查中的 `io_uring_fallback_count` 均为 0。两个模型核对训练输入时，Block-major 各有 10,692 次 `io_uring` 请求，Image-major 为 0。推理首批均配置为 `io-uring`，实际请求数见下表。

| 推理首批 | 布局 | `io_uring` 请求 | `pread` | `preadv` |
| --- | --- | ---: | ---: | ---: |
| MobileNet24 | Block-major | 2,349 | 12 | 0 |
| SwinV2 | Block-major | 0 | 48 | 0 |
| 两种模型各自 | Image-major | 0 | 6 | 6 |

推理首批的 `sparse_read_fallback_rowgroup_count` 均为 0。这些计数只覆盖检查阶段，不能据此判定完整计时期间的回退次数。

#### 第二轮 H100 推理专项复测

**MobileNet24 Image-major 的吞吐负差在独立复测中再次出现。** 相对初审版，首轮修复低 0.661%，第二轮修复低 0.850%，处理 50,000 张图的中位耗时分别增加约 144 和 186 毫秒。两组比较各自重测基线，不能将两项百分比相减来估计第二轮改动的影响。

**MobileNet24 Image-major 直接比较同样出现负差。** 另取 20 对进程直接比较，吞吐中位数降低 0.657%，中位耗时增加约 145 毫秒，其中 18 对第二轮较慢。先跑首轮和先跑第二轮时，逐对变化中位数分别为 −0.540% 和 −0.619%。

2026-12-26 在同一张 H100 上复测原先有负差的三项推理，沿用上面的 FP32 模型、数据、计时范围和 CUDA 12.8 环境。第二轮使用 SDK `a4c5576` 与 FastLens `ba0b449`。每对串行运行两个独立进程，交替安排谁先跑，两种顺序各占一半。每项负载在各版本中的样本顺序和每张图的前五项预测一致。单独采样时，每个比较的 49 个分片所选向量数、读取和上传字节数均逐一相同。

| 基线 → 候选 | 推理负载 | 对数 | 吞吐中位数（图/秒） | 中位数之比减一 | 配对 bootstrap 95% 区间 | 逐对变化中位数 | 候选较慢 | 采样峰值（MiB） |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 初审版 → 首轮修复 | MobileNet24 Image-major | 20 | 2306.02 → 2290.78 | −0.661% | −0.851% 至 −0.147% | −0.475% | 14/20 | 4,384 → 4,384 |
| 初审版 → 首轮修复 | MobileNet24 Block-major | 6 | 5613.83 → 5618.96 | +0.091% | −0.646% 至 +0.226% | +0.049% | 3/6 | 4,384 → 4,384 |
| 初审版 → 首轮修复 | SwinV2 Block-major | 6 | 1184.70 → 1183.50 | −0.101% | −0.198% 至 +0.164% | +0.024% | 3/6 | 3,570 → 3,570 |
| 初审版 → 第二轮修复 | MobileNet24 Image-major | 20 | 2305.35 → 2285.76 | −0.850% | −1.093% 至 −0.426% | −0.810% | 17/20 | 4,384 → 4,384 |
| 初审版 → 第二轮修复 | MobileNet24 Block-major | 6 | 5618.63 → 5627.79 | +0.163% | −0.242% 至 +0.391% | −0.001% | 3/6 | 4,384 → 4,384 |
| 初审版 → 第二轮修复 | SwinV2 Block-major | 6 | 1183.61 → 1184.69 | +0.091% | −0.047% 至 +0.208% | +0.089% | 2/6 | 3,570 → 3,570 |
| 首轮修复 → 第二轮修复 | MobileNet24 Image-major | 20 | 2284.50 → 2269.48 | −0.657% | −0.996% 至 −0.261% | −0.542% | 18/20 | 4,384 → 4,384 |

区间按运行先后分层，每层等量、有放回地重采样整对数据，合并后计算候选与基线的吞吐中位数之比减一。每行重新初始化 NumPy `default_rng(20261226)`，先一次生成基线先跑的 100,000 组下标，再生成候选先跑的下标，取结果的 2.5% 和 97.5% 分位数。Block-major 每次只有 6 对，区间仅作描述。

计时进程另记录温度和时钟。显存用独立进程采样，14 次运行中，相邻采样间隔的中位数在 137 至 149 毫秒之间，可能漏掉短峰。未预设可接受的吞吐损失和显存上限，不能据此判定等效或满足发布要求。

<details>
<summary>逐对吞吐（图/秒）和运行先后</summary>

后四列并列展示两组比较。每组均按表中标注的先后顺序串行运行，每对的初审版独立重测。

| 负载 | 第几对 | 先运行 | 初审版 | 首轮修复 | 初审版 | 第二轮修复 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| MobileNet24 Image-major | 1 | 初审版 | 2309.42028 | 2312.43961 | 2331.64872 | 2317.09953 |
| MobileNet24 Image-major | 2 | 修复版 | 2301.21790 | 2313.57552 | 2327.61313 | 2296.01061 |
| MobileNet24 Image-major | 3 | 初审版 | 2302.10175 | 2290.51994 | 2308.05183 | 2289.38844 |
| MobileNet24 Image-major | 4 | 修复版 | 2309.74196 | 2312.72049 | 2320.48450 | 2292.21879 |
| MobileNet24 Image-major | 5 | 初审版 | 2294.19630 | 2284.21388 | 2305.78485 | 2290.67676 |
| MobileNet24 Image-major | 6 | 修复版 | 2305.49070 | 2289.12977 | 2300.08970 | 2286.44236 |
| MobileNet24 Image-major | 7 | 初审版 | 2307.87700 | 2285.20151 | 2304.91602 | 2286.21395 |
| MobileNet24 Image-major | 8 | 修复版 | 2304.73086 | 2285.04937 | 2320.07003 | 2287.58052 |
| MobileNet24 Image-major | 9 | 初审版 | 2302.73508 | 2290.32596 | 2310.34531 | 2285.29776 |
| MobileNet24 Image-major | 10 | 修复版 | 2307.53849 | 2314.20132 | 2308.95530 | 2287.44061 |
| MobileNet24 Image-major | 11 | 初审版 | 2308.83644 | 2290.62461 | 2291.34650 | 2279.24320 |
| MobileNet24 Image-major | 12 | 修复版 | 2299.47320 | 2297.60604 | 2308.64353 | 2283.25815 |
| MobileNet24 Image-major | 13 | 初审版 | 2295.85443 | 2319.49589 | 2303.57251 | 2260.99261 |
| MobileNet24 Image-major | 14 | 修复版 | 2308.97051 | 2291.60632 | 2290.86817 | 2267.09023 |
| MobileNet24 Image-major | 15 | 初审版 | 2312.11246 | 2290.93850 | 2266.02875 | 2277.54777 |
| MobileNet24 Image-major | 16 | 修复版 | 2320.75999 | 2280.24687 | 2279.67101 | 2283.90772 |
| MobileNet24 Image-major | 17 | 初审版 | 2291.21702 | 2281.75470 | 2278.52191 | 2273.82781 |
| MobileNet24 Image-major | 18 | 修复版 | 2313.97935 | 2282.54410 | 2293.63424 | 2298.05187 |
| MobileNet24 Image-major | 19 | 初审版 | 2294.86810 | 2303.16534 | 2310.89026 | 2262.28941 |
| MobileNet24 Image-major | 20 | 修复版 | 2306.54516 | 2296.21451 | 2276.62881 | 2273.79650 |
| MobileNet24 Block-major | 1 | 初审版 | 5644.96478 | 5634.35850 | 5614.48238 | 5646.37681 |
| MobileNet24 Block-major | 2 | 修复版 | 5609.36550 | 5617.43810 | 5627.21592 | 5632.06232 |
| MobileNet24 Block-major | 3 | 初审版 | 5603.16612 | 5620.47236 | 5655.68298 | 5624.32277 |
| MobileNet24 Block-major | 4 | 修复版 | 5612.37805 | 5623.67946 | 5619.99897 | 5631.25228 |
| MobileNet24 Block-major | 5 | 初审版 | 5615.28806 | 5612.69546 | 5615.47521 | 5610.16534 |
| MobileNet24 Block-major | 6 | 修复版 | 5646.26503 | 5583.97467 | 5617.26025 | 5612.31164 |
| SwinV2 Block-major | 1 | 初审版 | 1185.26400 | 1186.36694 | 1186.94271 | 1184.58270 |
| SwinV2 Block-major | 2 | 修复版 | 1185.55235 | 1188.61684 | 1183.57713 | 1186.74717 |
| SwinV2 Block-major | 3 | 初审版 | 1186.94448 | 1183.61638 | 1186.63890 | 1184.79515 |
| SwinV2 Block-major | 4 | 修复版 | 1182.29154 | 1183.38704 | 1183.64072 | 1185.22436 |
| SwinV2 Block-major | 5 | 初审版 | 1184.12838 | 1181.78241 | 1181.82408 | 1182.34862 |
| SwinV2 Block-major | 6 | 修复版 | 1180.90323 | 1180.38560 | 1176.93366 | 1181.31380 |

直接比较首轮和第二轮时，奇数对先跑首轮，偶数对先跑第二轮。

| MobileNet24 Image-major | 首轮修复 | 第二轮修复 |
| ---: | ---: | ---: |
| 第 1 对 | 2286.22589 | 2290.21755 |
| 第 2 对 | 2291.86143 | 2289.94961 |
| 第 3 对 | 2304.93521 | 2283.10063 |
| 第 4 对 | 2290.90953 | 2292.68400 |
| 第 5 对 | 2302.41829 | 2290.09782 |
| 第 6 对 | 2297.96703 | 2290.93866 |
| 第 7 对 | 2266.10967 | 2230.36522 |
| 第 8 对 | 2269.47464 | 2212.97553 |
| 第 9 对 | 2255.36348 | 2251.74801 |
| 第 10 对 | 2252.58267 | 2244.24231 |
| 第 11 对 | 2255.90994 | 2254.19150 |
| 第 12 对 | 2282.75242 | 2238.59832 |
| 第 13 对 | 2288.71218 | 2266.83224 |
| 第 14 对 | 2301.62153 | 2285.52208 |
| 第 15 对 | 2278.74396 | 2261.89190 |
| 第 16 对 | 2299.09534 | 2272.18244 |
| 第 17 对 | 2280.36869 | 2267.92514 |
| 第 18 对 | 2301.91960 | 2273.70671 |
| 第 19 对 | 2279.63654 | 2268.50041 |
| 第 20 对 | 2282.76642 | 2270.46486 |

</details>

<details>
<summary>MobileNet24 Image-major 分段诊断（毫秒）</summary>

每组比较另取 4 对进程，加入同步后计时。读取器构造单独计时。首批从流水线就绪到前 64 张图的预测回传完成，后续 781 批含尾批。模型、指标和预测回传列为全程累计，和批次计时有重叠。各列取 4 次中位数，分段数据不进入主吞吐统计。

| 比较 | 版本 | 构造读取器 | 设置流水线 | 首批 | 后续每批均值 | 模型 | 指标 | 预测回传 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 首轮修复 | 初审版 | 2.463 | 51.298 | 1187.318 | 26.240 | 6786.871 | 296.744 | 37.570 |
| 首轮修复 | 首轮修复 | 2.454 | 50.130 | 1179.261 | 26.439 | 6749.160 | 301.295 | 38.004 |
| 第二轮修复 | 初审版 | 2.441 | 50.092 | 1180.375 | 26.256 | 6800.219 | 296.732 | 36.750 |
| 第二轮修复 | 第二轮修复 | 2.461 | 50.253 | 1124.080 | 26.387 | 6776.536 | 296.644 | 37.115 |
| 直接比较 | 首轮修复 | 2.516 | 50.311 | 1180.389 | 26.556 | 6775.399 | 306.939 | 39.347 |
| 直接比较 | 第二轮修复 | 2.521 | 50.104 | 1186.174 | 26.726 | 6750.842 | 303.350 | 38.752 |

每个进程另记录 49 个分片的原生计时。下表先对每个进程的分片求和，再取 4 次中位数。等待分片是调用方执行 `next(source)` 的累计耗时，工作集构建来自解码器的 `build_ms`。不同阶段可以重叠，不能把各列加总。

| 比较 | 版本 | 等待分片 | 规划 | 打开描述符 | 主机 I/O 暂存 | 工作集构建 | 工作集上传 | 解码 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 首轮修复 | 初审版 | 14339.04 | 5951.59 | 2477.94 | 3730.65 | 3379.98 | 2332.73 | 194.07 |
| 首轮修复 | 首轮修复 | 14498.50 | 5786.90 | 2429.29 | 3750.66 | 3542.34 | 2314.58 | 198.59 |
| 第二轮修复 | 初审版 | 14307.61 | 5961.07 | 2494.09 | 3714.16 | 3384.00 | 2294.30 | 184.68 |
| 第二轮修复 | 第二轮修复 | 14359.25 | 6216.84 | 2598.60 | 3712.38 | 3479.47 | 2296.67 | 191.33 |
| 直接比较 | 首轮修复 | 14576.00 | 5728.80 | 2382.18 | 3821.19 | 3623.07 | 2358.17 | 201.18 |
| 直接比较 | 第二轮修复 | 14765.13 | 6189.75 | 2568.97 | 3852.84 | 3663.89 | 2417.89 | 194.30 |

在 4 对直接比较中，第二轮等待分片、规划、打开描述符和构建工作集的累计时间都超过首轮。累计等待时间的中位数多约 189 毫秒，构造读取器的中位耗时只差 0.005 毫秒。与初审版比较的另外 8 对中，两轮修复的累计等待和构建工作集耗时都更长，规划耗时的变化方向则不同。

每个进程选择 300,000 个向量，读取 3,471,730,624 字节，上传 8,374,996,821 字节，`pread` 和 `preadv` 各 293 次，`io_uring_fallback_count` 和 `sparse_read_fallback_rowgroup_count` 均为 0。同步会改变流水线重叠程度，以上结果只能缩小排查范围。

</details>

<a id="h100-round3"></a>
#### 第三轮 H100 复测 · MobileNet24 Image-major 推理

第三轮分别与首轮和第二轮直接配对。首轮 SDK 为 `70b11e9`，第二轮为 `a4c5576`，第三轮为 `fbaa2d4`。前两轮用同一份 FastLens `ba0b449`，与首轮 `a1eba08` 仅有测试运行器差异。第三轮用 `de0028c`，相对第二轮只改了依赖、构建配置、测试运行器和文档。三轮的生产读取器和 GPU 内核源码一致。

**重建对照。** 每套独立构建并安装三个 wheel，关闭编译缓存。用首轮 SDK 与相同的 FastLens 源码独立构建两次，得到 A/A 对照。另用首轮与第二轮作 A/B 对照。四套构建的完整文件哈希有差异。从每套 CUDA 12.8 产物提取面向 H100 的 `sm_90` cubin，按内容比较全部非空 `.text.*` 段并保留重复项，GPU SDK 的 125 段和 FastLens Torch 扩展的 33 段分别相同。这个检查只比较设备指令，无法据此判断主机调度或端到端吞吐。

沿用同一张 H100 80 GB、Torch 2.11.0+cu128、FP32、批大小 64、8 个主机线程和 512 MiB 解码工作集。进程的 CPU 及内存都绑定在 NUMA 节点 0。模型先预热 20 批。主计时开始前，49 个数据分片在系统页缓存中全部驻留。每个进程从构造读取器开始，计入 50,000 张图的模型推理、指标计算和预测回传。主计时不添加分段同步。

每组 20 对，奇数对先运行左列版本，偶数对先运行右列版本。先做 A/A，再依次将第三轮与首轮、第二轮各比 10 对。中间运行 A/B 和分片诊断，最后反转基线顺序，分别补齐另 10 对。A/A 开始前等待 45 秒稳定空闲。后续检测到卡上没有计算进程即启动。轮询期间一旦发现其他计算进程，停止当次试跑，等卡释放后重跑这一侧。已完成的一侧保留。轮询可能遗漏短暂重叠。

主指标为两版吞吐中位数之比减一。按运行先后顺序分层，分时段的比较还按时段分层。每层有放回地抽取原数量的完整进程对，合并后计算主指标。每组以 NumPy `default_rng(20261226)` 开始，重复 100,000 次，报告第 2.5 和 97.5 百分位数。时间上相邻的结果可能相关。没有预设吞吐损失上限或显存预算。

**结果。** 表中耗时差为每 50,000 张图的进程耗时中位数之差。变化率和耗时差的方向均为右侧版本相对左侧版本。

| 比较 | 吞吐中位数（图/秒） | 中位数之比减一 | 95% 配对区间 | 逐对变化中位数 | 后者较慢 | 耗时差（ms） | 窗口采样峰值（MiB） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 首轮 → 第三轮 | 2274.77 → 2274.47 | −0.013% | −1.024% 至 +0.451% | −0.004% | 10/20 | +2.9 | 4,384 → 4,384 |
| 第二轮 → 第三轮 | 2271.32 → 2273.68 | +0.104% | −0.460% 至 +0.395% | −0.090% | 10/20 | −22.8 | 4,384 → 4,384 |
| 首轮重建 1 → 重建 2 | 2262.19 → 2258.14 | −0.179% | −0.480% 至 +0.254% | −0.059% | 10/20 | +39.6 | 4,384 → 4,384 |
| 首轮 → 第二轮 | 2241.43 → 2224.19 | −0.769% | −2.084% 至 +1.341% | −0.356% | 12/20 | +172.9 | 4,384 → 4,384 |

分时段看，第三轮相对首轮的变化为 −0.495% 和 −0.187%，相对第二轮为 +0.351% 和 +0.148%。合并时用每个版本的 20 个读数重新计算中位数，不能对两个时段的变化率取平均。首轮和第二轮的重建对照也再次观察到负差，区间较上次更宽。

**两条直接对照均不足以判定持续回退、提速或等效。** 相对首轮的区间下界为 −1.024%，相对第二轮为 −0.460%。本次没有用测后选择的容差作放行判断，仍保留公开预览，暂缓稳定版。

**正确性与显存。** 2026-12-26 至 27 日共完成 224 个有效进程，包括四套构建各一次 128 图检查、160 次主计时、12 次独立显存测量和 48 次同步诊断。220 次完整推理的图像顺序和每张图的前五项预测均一致，Top-1 为 67.704%，Top-5 为 88.010%。每个比较的每个时段各为两版单独测量一次显存。12 次计时窗口的进程显存采样峰值均为 4,384 MiB，每次有 147–163 个窗口内样本，采样间隔中位数为 138.4–148.7 ms，可能漏掉短时峰值。Torch 分配峰值为 683.57 MiB，保留峰值为 1,136 MiB，两者与进程显存有重叠。

<details>
<summary>展开 80 对主计时读数、运行顺序及等待间隔</summary>

单位为图/秒。每两列是一项独立比较，从左到右依次为首轮的两次重建、首轮与第二轮、首轮与第三轮、第二轮与第三轮。后两项的 1–10 和 11–20 对分属两个时段。表中保留六位小数便于复算。

| 对次 | A/A 1 | A/A 2 | 首轮 | 第二轮 | 首轮 | 第三轮 | 第二轮 | 第三轮 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2278.140404 | 2265.752186 | 2286.027168 | 2269.501439 | 2277.613251 | 2287.201819 | 2205.987632 | 2255.130097 |
| 2 | 2255.694644 | 2262.775996 | 2240.255389 | 2273.352445 | 2267.138567 | 2273.602072 | 2283.165938 | 2271.205048 |
| 3 | 2270.923300 | 2267.172552 | 2260.141104 | 2191.568181 | 2244.326689 | 2275.330839 | 2292.772647 | 2267.033749 |
| 4 | 2263.206396 | 2259.360131 | 2266.178841 | 2151.330704 | 2269.121956 | 2272.128377 | 2197.325017 | 2239.966392 |
| 5 | 2259.114406 | 2255.134745 | 2192.730127 | 2265.668897 | 2258.380911 | 2247.326252 | 2211.112670 | 2212.014810 |
| 6 | 2253.662256 | 2267.810242 | 2287.051503 | 2264.491604 | 2221.997478 | 2225.411718 | 2199.284374 | 2207.113493 |
| 7 | 2244.343391 | 2256.914845 | 2286.167517 | 2217.504769 | 2254.540884 | 2217.290560 | 2225.934396 | 2218.023826 |
| 8 | 2278.362043 | 2246.625185 | 2209.382633 | 2223.135974 | 2243.207885 | 2243.257938 | 2246.021373 | 2222.499286 |
| 9 | 2274.956624 | 2278.488637 | 2242.610956 | 2204.281099 | 2260.833657 | 2233.423174 | 2283.597965 | 2249.701383 |
| 10 | 2261.627905 | 2250.195967 | 2148.027441 | 2225.242372 | 2253.999165 | 2208.914191 | 2267.680670 | 2247.697223 |
| 11 | 2231.033301 | 2238.119961 | 2163.541499 | 2198.652414 | 2287.032809 | 2293.345319 | 2281.151462 | 2284.568608 |
| 12 | 2250.161320 | 2247.457790 | 2165.966880 | 2156.705091 | 2295.909002 | 2282.846736 | 2269.432435 | 2293.259497 |
| 13 | 2249.348504 | 2250.813868 | 2197.167207 | 2238.316336 | 2280.622738 | 2287.859203 | 2273.210844 | 2280.198597 |
| 14 | 2258.189144 | 2240.188091 | 2215.198070 | 2209.246804 | 2297.481566 | 2285.096724 | 2261.969821 | 2284.530022 |
| 15 | 2271.921125 | 2251.702582 | 2200.187439 | 2273.592782 | 2277.502999 | 2258.471445 | 2267.501238 | 2276.149593 |
| 16 | 2263.005047 | 2268.852494 | 2273.489671 | 2267.032832 | 2292.218452 | 2226.618042 | 2284.756405 | 2278.509494 |
| 17 | 2266.866320 | 2295.836681 | 2293.350686 | 2222.006343 | 2272.043539 | 2285.587152 | 2299.778407 | 2288.332499 |
| 18 | 2262.747694 | 2253.914886 | 2268.317997 | 2268.437695 | 2312.362925 | 2295.343137 | 2303.711463 | 2297.771278 |
| 19 | 2271.440069 | 2271.473028 | 2273.576241 | 2244.814824 | 2282.508538 | 2282.269104 | 2286.205098 | 2288.086281 |
| 20 | 2260.468943 | 2273.974714 | 2234.700370 | 2211.013746 | 2301.996884 | 2308.982880 | 2298.265917 | 2293.212563 |

共因其他计算进程进入排除 27 次尝试，其中主计时 25 次、同步诊断 2 次。下表按两次进程启动记录的时间差计算间隔。去掉间隔最长的一对后重算主指标，仅检查敏感性。先跑哪一版的两列均为该顺序下逐对变化率的中位数。

| 比较 | 排除尝试 | 对内间隔中位数 / 最大值（秒） | 去掉间隔最长的一对 | 先跑左侧版本 | 先跑右侧版本 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 首轮 → 第三轮 | 8 | 28.73 / 104.82 | −0.095% | +0.133% | −0.268% |
| 第二轮 → 第三轮 | 13 | 28.25 / 102.55 | +0.296% | +0.062% | −0.239% |
| 首轮重建 1 → 重建 2 | 0 | 28.83 / 30.30 | −0.150% | +0.033% | −0.145% |
| 首轮 → 第二轮 | 4 | 29.24 / 261.00 | −0.764% | −0.994% | −0.276% |

160 个主计时进程从启动到写出结果约每 500 ms 采样一次，含加载和预热。取 GPU 利用率大于零的样本，各进程的 SM 时钟中位数均为 1,965 MHz，显存时钟中位数均为 2,619 MHz。观测温度为 27–49 °C，各进程主线程累计调度等待为 2.8–72.6 ms。不能排除主机负载和时间相关性对结果的影响。

</details>

<details>
<summary>展开冷、热缓存下的分片诊断</summary>

每组各做 4 对热缓存和 4 对冷缓存诊断。只对独立副本调整系统页缓存，按 `mincore` 核对 895,311 页全部驻留或全部未驻留。第一次冷缓存准备仍有 4 页驻留，计时前退出，重新释放副本的缓存并核对清零后再测。首轮与第二轮的第 3 对冷缓存诊断因等卡相隔 85.7 分钟。去掉该对，墙钟与等待分片的配对差中位数分别为 −142.59 和 −149.34 ms。

下表单位为毫秒。每个进程对 49 个分片分别累计各字段，再计算同一对中右侧版本减左侧版本的差，最后取 4 个差的中位数。墙钟覆盖一次完整推理。等待分片统计调用方执行 `next(source)` 的时间。

| 比较 | 页缓存 | 进程墙钟 | 等待分片 | 规划 | 编译 I/O 计划 | 并行解析读取器 | 打开描述符 | 等待静态元数据 | 构建工作集 | 模型 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 首轮 → 第三轮 | 热 | +30.97 | +36.49 | +472.77 | +217.33 | +210.58 | +207.09 | +0.00 | +22.01 | +9.28 |
| 首轮 → 第三轮 | 冷 | −113.68 | −121.99 | +620.15 | +375.36 | +375.07 | +367.16 | +0.00 | +9.25 | +8.84 |
| 第二轮 → 第三轮 | 热 | −88.88 | −75.00 | +3.61 | +13.64 | +18.08 | +18.78 | +0.00 | +8.04 | +13.79 |
| 第二轮 → 第三轮 | 冷 | −115.68 | −99.06 | +59.27 | +60.36 | +78.72 | +79.91 | +0.00 | −9.73 | +16.10 |
| 首轮 → 第二轮 | 热 | +88.42 | +117.28 | +429.60 | +176.06 | +178.43 | +172.77 | +0.00 | +27.40 | −18.67 |
| 首轮 → 第二轮 | 冷 | −145.72 | −134.37 | +791.95 | +512.09 | +502.59 | +498.27 | +0.00 | −10.58 | +10.68 |

相对首轮，第三轮在热、冷缓存各 4 对中的规划时间都更长，调用方等待和墙钟的配对差中位数在两种缓存状态下方向相反。按从 0 开始的分片号对齐，同时检查分片等待时间和从本次请求到下次请求的耗时，最后一个分片截至计时结束。要求这两项在 4 对中均增加时，相对首轮只有热缓存的 22 号和冷缓存的 48 号分片符合，相对第二轮只有热缓存的 17、30 号和冷缓存的 19 号分片符合。两种缓存状态下没有共同满足该条件的分片。

每次诊断选择 300,000 个向量，读取 3,471,730,624 字节，上传 8,374,996,821 字节。读取器与静态元数据缓存各未命中 49 次，均无命中，读取器未淘汰，静态元数据等待次数为 0。计划缓存命中、未命中和淘汰计数均为 0。`pread` 和 `preadv` 各 293 次，两类 I/O 回退计数均为 0。

这里的规划来自 GPU 格式读取路径，包含主机准备和 `CompileIoPlan`。并行解析计量工作线程组完成任务的时间，描述符打开计量首次加载静态元数据时各任务的累计耗时。分项存在重叠，诊断还加入了同步。不能将这些差值相加，也不能据此将主计时差异归因于 `Connection::spell()` 或某个 GPU 内核。

</details>

#### 复测和反馈

四张示例图只用于功能验收。复测需自行准备相同的输入数据、模型权重和基线环境。示例包不包含这些资产。

第三方报告建议包含两个提交号、GPU 型号、`nvcc --version`、实际安装版本、运行命令、期望与实际结果、失败用例和定位到的文件行号。若有跳过项请单列。不要在公开反馈中粘贴凭据、机器标识或私有数据路径。

| 现象 | 首先检查 |
| --- | --- |
| 找不到 `FLSConfig.cmake` 或 `FLS::gpu` | `CMAKE_PREFIX_PATH` 要指向安装前缀。CPU 包只提供 core。切换前缀要使用新的 CMake 构建目录 |
| `pyfastlanes.get_version()` 返回 `0.0.0`，或找不到 Torch 扩展 | 检查 `__file__`、当前 Python 和 `pip check`，离开源码目录并清除旧 `PYTHONPATH`、`FASTLENS_BUILD_DIR` |
| CUDA 版本不匹配或内核找不到 | 对照 `nvcc --version`、`torch.version.cuda`、两个 wheel 的后缀、实际可见 GPU 和 `SM`。CUDA 枚举顺序可能与 `nvidia-smi` 不同 |
| `libjpeg.so.8` 找不到 | 在目标系统安装匹配的运行库，或用目标系统的 libjpeg 开发包重新构建 |
| 容器里批量读取变慢 | Linux 的 `io_uring` 受内核和容器权限影响。记录是否回退到定位读取，再比较同配置吞吐 |
| 输出目录已存在或样本顺序不符 | 转换需要新目录或空目录。核对输入排序、`--shuffle-seed` 和 `conversion/sources.txt` |
