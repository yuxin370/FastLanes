# Release v1 Store

Normative. [Format index](README.md).

```text
store/
  manifest.bin
  partitions/
    000000.container
    ...
  container_crc64.txt               # optional complete-file checksums
  annotations/                     # optional labels and identities
    samples.jsonl
    metadata.json
    class_to_idx.json               # folder labels only
  conversion/                      # removable preparation records
    sources.txt
    report.json
```

Keep `manifest.bin` and `partitions/` together. Each partition container holds
compressed DCT coefficients, JPEG configuration and the index for its layout.
Readers need no original JPEGs or external geometry files.
The native writer publishes these paths directly. The public Converter stages the
whole store and publishes it only after inspection and requested verification.

## Container sections

The container starts with a complete inline-footer DCT FLS file. Its original
24-byte footer is retained. Block-major adds a compressed block-group FLS file.
Image-major leaves this section empty. The JPEG configuration follows, with
zero padding to align the geometry start to 4096 bytes.
After geometry are a 72-byte directory and a copy of the original DCT FLS footer.
The copied footer keeps absolute DCT descriptor offsets usable by FastLanes.

The directory starts at `file_size - 96`:

| Offset | Type | Meaning |
| ---: | --- | --- |
| 0 | u64 | DCT FLS offset, zero |
| 8 | u64 | DCT FLS bytes, including original footer |
| 16 | u64 | block-group FLS offset |
| 24 | u64 | block-group FLS bytes |
| 32 | u64 | JPEG configuration offset |
| 40 | u64 | JPEG configuration bytes |
| 48 | u64 | geometry offset, divisible by 4096 |
| 56 | u64 | geometry bytes |
| 64 | byte[8] | `FLXDIR01` |

Sections are ordered, bounded and nonoverlapping. Geometry ends at the directory.
The trailing footer must equal the DCT section's footer. The DCT descriptor
ends immediately before the original footer.

## Block-major

Both FLS sections use inline descriptors. Block-group descriptor and rowgroup
offsets are relative to the start of the embedded block-group FLS section.

The block-group table has six u32 columns, in order: semantic slot, block x,
block y, image-row count, DCT rowgroup index, row offset within that rowgroup.
Rows follow Block-major spatial order. Cumulative row starts and spatial ranks
are derived rather than stored. JPEG configuration contains one shared matrix
dictionary; geometry contains only spatial access data.

## Image-major

`FLXIMA01` identifies an Image-major store. Each image starts a new sequence of
rowgroups. Each rowgroup contains one vector of up to 1024 real coefficient
rows. The final vector of an image may be short. Images never span partitions.
Each row has 64 signed 16-bit coefficients. Present components follow semantic
slot order. Each component uses 32×32-block tiles in row-major order, with
Morton order inside each tile. Edge tiles omit coordinates outside the grid.

The DCT section uses the FastLens [CompactV3 descriptor](../../src/format/compact_descriptor_v3.hpp)
(`GALPCV3\0`, version 3). The image directory records the first rowgroup,
rowgroup count, real row count and component range. A component's row offset
plus the tiled Morton rank gives its block index within the image. Dividing by
1024 gives the local rowgroup and the remainder gives the lane. The descriptor
also records coefficient ranges and the payload CRC64.

The [geometry header](GEOMETRY.md) uses `FLXIMG01`, flags 3 (little-endian
and CRC64), one vector per rowgroup and equal real and physical row counts.
Its size is exactly 216 bytes. The Block-major fields at bytes 108–167 and
200–215 are zero. The empty block-group section starts at the end of the DCT
section. The JPEG configuration uses row order 3.

## Physical source-order binding

The [manifest](MANIFEST.md) and geometry carry the source-order SHA-256.
[Annotations](ANNOTATIONS.md) bind both this digest and the complete manifest.
`conversion/sources.txt` records canonical source paths in physical order and is
needed for source-based annotation creation or exact verification. It can be
removed for deployment. Annotation loading and GPU reading remain available.

## Inspection and storage accounting

`python -m fastlens inspect STORE --json` checks container structure, JPEG and
geometry CRCs, layout-specific mappings and source-order bindings. It checks the
block-group CRC for Block-major and validates the compact descriptor for
Image-major. The check does not scan the DCT coefficient payload.

`core_storage_bytes` is manifest bytes plus complete container bytes, including
alignment and directories. Section sizes (`coefficient_bytes`, `block_group_bytes`,
`metadata_bytes`, `index_bytes`) describe contents and must not be counted again.
`index_bytes` counts the geometry section. The Image-major descriptor is
included in `coefficient_bytes`. `container_file_count` counts physical partition files. `annotation_bytes` and
`conversion_record_bytes` are separate. `total_stored_bytes` includes all current
files. The conversion report's `total_output_bytes` records publication size.

## Optional complete container checksums

`convert --record-payload-crc` writes `container_crc64.txt`; `inspect --check-payload`
checks it. The first ASCII line is `fastlens-container-crc64-ecma-1`. Remaining
lines contain a decimal partition ID, one space, and a 16-digit lowercase hex CRC,
in manifest order, exactly one per partition.

CRC64-ECMA uses polynomial `0x42f0e1eba9ea3693`, initial zero, no reflection and
no final xor. These optional checksums cover each **complete container**, including
padding, sections, directory and both DCT footers; no field is zeroed. The check
value for ASCII `123456789` is `6c40df5f0b497347`. Missing or mismatched records fail
explicit checking. The checksum file contributes to total storage, not core
storage. It remains usable after relocation and removal of conversion records.
CRCs detect accidental corruption and do not authenticate files.
