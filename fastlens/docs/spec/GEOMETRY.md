# Release v1 geometry

Normative. [Format index](README.md). The fourth container section starts on a
4096-byte boundary and can be mapped independently. Both layouts have a
216-byte header. [Image-major](STORE.md#image-major) uses the header alone.
The fields and five following spatial-index sections described below apply to
Block-major. Image records and quantization matrices come from the
[JPEG configuration](IMAGE_METADATA.md).

CRC64-ECMA uses polynomial `0x42f0e1eba9ea3693`, initial zero, no reflection or
final xor. Geometry CRC is calculated over the entire geometry section with
bytes 24–31 treated as zero. JPEG and group CRCs cover complete section bytes.

| Offset | Type | Meaning |
| ---: | --- | --- |
| 0 | byte[8] | `GALPBMA\0` |
| 8 | u16 | format version, 1 |
| 10 | u16 | header bytes, 216 |
| 12 | u32 | required flags, 15 |
| 16 | u64 | complete geometry bytes |
| 24 | u64 | geometry CRC64 |
| 32 | byte[32] | source-order SHA-256, identical to manifest |
| 64 | u64 | optional DCT payload CRC64, zero when unavailable |
| 72 | u64 | complete embedded DCT FLS section bytes |
| 80 | u64 | first global image ID |
| 88 | u32 | partition ID |
| 92 | u32 | local image count |
| 96 | u32 | vectors per DCT rowgroup |
| 100 | u32 | FastLanes vector size, 1024 |
| 104 | u32 | DCT rowgroup count |
| 108 | u32 | semantic slot count |
| 112 | u32 | positive block-group count |
| 116 | u32 | rank-cell count |
| 120 | u32 | topology-checkpoint count |
| 124 | u16 | bitmap rank checkpoint stride, 256 |
| 126 | u16 | topology coordinate stride, 128 |
| 128 | u64[5] | offsets of slots, thresholds, cells, rank payload, topology |
| 168 | u64 | real coefficient rows |
| 176 | u64 | physical coefficient rows |
| 184 | u64 | JPEG configuration CRC64 |
| 192 | u64 | JPEG configuration bytes |
| 200 | u64 | block-group FLS CRC64 |
| 208 | u64 | block-group FLS bytes |

Flags 0–3 mean little-endian, CRC64, shared threshold/rank cells and topology
checkpoints. All are required; other bits are rejected. Offsets are relative to
geometry, monotonic, and bounded by the section size. Threshold and rank payload
sections may end with zero padding for 8-byte alignment. Fixed sections have exact
record counts. There is no external dataset index.

## Shared presence/rank cells

For one semantic slot, let `W` and `H` be the sorted distinct positive component
block widths and heights in the shard. Coordinate `(x,y)` maps to
`lower_bound(W,x+1) * |H| + lower_bound(H,y+1)`. Coordinates with the same width
and height thresholds share one presence/rank payload even when many physical
block groups use it.

Each 8-byte cell record contains `u16 present_count`, `u8 encoding`, one reserved
byte, and a shard-payload-relative `u32 offset`. The builder measures actual
encoded bytes and chooses the smallest of:

- `Empty` or `AllPresent`, with no payload;
- `SparseList`, sorted present local-image IDs encoded as delta ULEB128;
- `MissingList`, sorted missing local-image IDs encoded as delta ULEB128;
- `BitmapRank`, one image bit plus a u16 prefix rank at the configured image
  stride.

Sparse/missing lists are selected only when their complete delta stream is
smaller than the bitmap representation. Rank is the number of present local
image IDs strictly below the query image. Select returns the local image at a
present rank. This is exactly the source layout's image-minor row offset.

Encoding IDs are Empty=0, AllPresent=1, SparseList=2, MissingList=3 and BitmapRank=4.
Cell offsets are relative to the rank-payload section. Delta lists encode the first
ID directly and then strictly positive differences, using unsigned LEB128. Their
element counts are respectively `present_count` and `image_count-present_count`.
Bitmap payload starts with `ceil(image_count/8)` bytes; bit `i % 8` of byte `i / 8`
represents image i. Then `ceil(image_count/stride)` little-endian `u16` checkpoints
store the number of set bits strictly before each stride boundary. Empty and
AllPresent consume no payload.

## Group topology

Each 64-byte semantic-slot record stores maximum block dimensions, threshold
ranges, cell ranges, coordinate/group ranges, topology-checkpoint ranges, and
the raster/Morton order flag. Zero-presence coordinates are omitted exactly as
they are in the block-group table.

A 24-byte checkpoint stores, before one bounded coordinate interval, the
positive-group rank, cumulative physical row, FLS rowgroup, and row within that
rowgroup. The reader computes a coordinate's dense raster/Morton rank and scans
at most one checkpoint stride. Per-coordinate row counts come from shared rank
cells. Applying the original block-group-aligned rowgroup capacity reconstructs
`group_id`, `row_start`, `row_count`, `fls_rowgroup_index`, and
`row_start_in_rowgroup` without a per-group record array.

The source metadata's `z_order_index` can contain gaps inherited from a
global maximum grid. It is not persisted: coordinate order and every physical
row/rowgroup field are validated directly.

## Spatial records

| Section | Record fields | Bytes |
| --- | --- | ---: |
| Slots | `u32 semantic_slot,max_width,max_height`; `u16 width_count,height_count`; `u32 first_width,first_height,first_cell,cell_count,coordinate_count,first_group,group_count,first_topology,topology_count,z_order`; 8 reserved zero bytes | 64 |
| Thresholds | `u16` widths/heights, referenced by element index from each slot | 2 |
| Cells | `u16 present_count`; `u8 encoding,reserved`; `u32 payload_offset` | 8 |
| Topology | `u32 positive_before,reserved`; `u64 row_start`; `u32 rowgroup,row_in_rowgroup` | 24 |

Slot `z_order` is 0 for raster and 1 for Morton order. Reserved bytes are zero.
The native writer builds these sections as part of each container; no separate
index-building command is needed. `fastlens inspect` validates the spatial
mapping against the compressed block-group table.
