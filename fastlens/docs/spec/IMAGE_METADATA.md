# Release v1 JPEG configuration

Normative. [Format index](README.md). This is the container's third section.
It stores image interpretation once, including a shared quantization dictionary.

## Header

The header is 38 bytes:

| Offset | Type | Meaning |
| ---: | --- | --- |
| 0 | byte[8] | `GJDCTMD1` |
| 8 | u16 | metadata version, 1 |
| 10 | u16 | profile: 0 DCT, 1 reconstruct, 2 preserve markers |
| 12 | u16 | ragged policy, 1 |
| 14 | u16 | row order, 2 for Block-major or 3 for Image-major |
| 16 | u16 | flags: bit 0 zigzag coefficient columns, bit 1 Morton block order |
| 18 | u64 | local image count |
| 26 | u32 | semantic slot count |
| 30 | u32 | encoding profile count |
| 34 | u16 | compression partition policy |
| 36 | u16 | coefficient encoding |

Compression partition IDs: 0 by semantic slot, 1 by encoding profile. Coefficient encoding
IDs follow the native `JpegDctCoefficientEncoding` enum; the writer default is 0.

## Tagged sections

Each section is `u16 tag, u64 payload_bytes, payload`. Tags are strictly increasing,
unique and limited to 1–5. Tags 1–3 are required. Tag 4 is required for reconstruct
and preserve profiles; tag 5 for preserve. All sizes must match consumed bytes.

| Tag | Payload |
| --- | --- |
| 1 | One 28-byte semantic-grid record per slot: `u32 slot, component_index`; `i32 component_id`; `u32 width,height,padded_width,padded_height` |
| 2 | `u32 matrix_count`, profile records, then shared matrix records |
| 3 | Fixed-stride image/component records in local image order |
| 4 | Reconstruction mode 1 and direct references to the shared matrix dictionary |
| 5 | Original JPEG markers |

Tag 2 has one 20-byte record per encoding profile:
`u32 profile_id; i32 h_sampling,v_sampling,quant_table_number; u32 matrix_id`.
Each matrix record is `u64 fingerprint; u16 values[64]` (136 bytes). Values use
natural 8×8 frequency order, regardless of coefficient column order. Equal
matrices share an ID even when JPEG table IDs or sampling profiles differ.
The fingerprint uses FNV-1a, initial `1469598103934665603`, multiplier
`1099511628211`, over each u16 value's low byte then high byte, modulo 2^64.

Tag 3 has `17 + 25 * slot_count` bytes per image. The 17-byte image header is
`u32 width,height; u8 precision; i32 JPEG_color_space; u32 warning_count`.
Each component is `u8 present; u32 slot,local_component; i32 component_id;
u32 width_blocks,height_blocks,profile_id`. Profile ID `0xffffffff` means absent
profile; present components refer to valid profiles. Sampling and quantization
are obtained from that profile. Missing chroma is represented by absent slots.

Tag 4 starts with `u8 mode=1; u64 image_count`. Each image stores `u32 table_count`
then `table_count` pairs of `u8 JPEG_table_id; u32 matrix_id`. Image dimensions and
precision reuse tag 3. This preserves original table numbering and unused tables
without duplicating matrices. Invalid matrix references are errors.

Tag 5 starts with `u64 image_count`. Each image has `u32 marker_count`, followed
by `u8 marker; u64 payload_bytes; byte[payload_bytes]` records. Reconstruct stores
coefficients and interpretation, not the original entropy-coded JPEG stream.
