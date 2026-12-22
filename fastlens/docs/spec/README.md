# FastLens release v1 format specifications

[Documentation index](../README.md)

Release v1 supports Block-major and Image-major stores. Both use `FLXDIR01`
partition containers, JPEG configuration version 1 (`GJDCTMD1`) and a
216-byte geometry header. Convert source JPEGs with the [Converter](../guides/CONVERSION.md).

| Specification | Scope |
| --- | --- |
| [Store](STORE.md) | Container sections, relocation, integrity and accounting |
| [Manifest](MANIFEST.md) | Partition ranges, sizes and source-order binding |
| [Block-major](BLOCK_MAJOR.md) | Cross-image block groups |
| [Image-major](STORE.md#image-major) | Independent image vectors and embedded index |
| [JPEG configuration](IMAGE_METADATA.md) | Shared quantization matrices and image records |
| [Geometry](GEOMETRY.md) | Spatial index and rank/select |
| [Annotations](ANNOTATIONS.md) | Labels and sample-order binding |
| [Test vectors](TEST_VECTORS.md) | Native release v1 examples |

All integers are little-endian unless a hash contract explicitly says otherwise.
`uN` / `iN` mean unsigned / signed N-bit integers. Offsets are zero-based;
there is no implicit struct padding. `\0` in magic strings means one zero byte.

Block-major coefficient and block-group sections use the bundled FastLanes codec with
inline FlatBuffers descriptors. See its
[header](../../../third_party/fastlanes/src/include/fls/file/file_header.hpp),
[footer](../../../third_party/fastlanes/src/include/fls/file/file_footer.hpp), and
[descriptor bindings](../../../third_party/fastlanes/src/include/fls/footer/table_descriptor_generated.h).
