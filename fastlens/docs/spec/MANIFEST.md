# Release v1 manifest

Normative. [Format index](README.md).

`manifest.bin` has a 52-byte header followed by one 32-byte entry per partition.
Its exact size is `52 + 32 * partition_count`; trailing bytes are invalid.

| Offset | Type | Meaning |
| ---: | --- | --- |
| 0 | byte[8] | `FLXMAN01` for Block-major or `FLXIMA01` for Image-major |
| 8 | u32 | partition count, positive |
| 12 | u64 | total image count |
| 20 | byte[32] | source-order SHA-256 |

Each partition entry is packed as follows:

| Offset | Type | Meaning |
| ---: | --- | --- |
| 0 | u32 | partition ID |
| 4 | u64 | first global image ID |
| 12 | u32 | local image count, positive and at most 65535 |
| 16 | u64 | complete container bytes |
| 24 | u64 | geometry section bytes |

IDs are contiguous from zero. Image ranges are contiguous, nonoverlapping and
cover the total image count. The path is derived from the ID:
`partitions/NNNNNN.container`, using at least six decimal digits. Paths are relative
to the manifest directory; escaping symlinks are rejected. No path strings,
layout extensions or external geometry index are stored.

The source-order digest hashes one canonical absolute source path followed by LF
per image, encoded as UTF-8 in physical image order. The same 32 bytes appear in
every geometry header. It binds annotations to the original physical order and
survives relocation and removal of conversion records. It does not hash JPEG
contents. `conversion/sources.txt`, when retained, must hash to this digest.

Rowgroup capacity and counts are read from each partition's geometry header.
`rowgroups_per_shard` in inspection reports the maximum actual rowgroup count;
the requested writer limit is a conversion option, not a manifest field.
