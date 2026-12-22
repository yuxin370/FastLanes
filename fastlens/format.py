"""Read the FastLens release v1 manifest and container directory without CUDA."""
from pathlib import Path
import struct

MANIFEST = struct.Struct("<8sIQ32s")
ENTRY = struct.Struct("<IQIQQ")
DIRECTORY = struct.Struct("<8Q8s")
IMAGE_MAJOR = "image-major-vector-rowgroups"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def read_manifest(path: Path) -> dict:
    path = Path(path).resolve(strict=True)
    data = path.read_bytes()
    _require(len(data) >= MANIFEST.size, "truncated release v1 manifest")
    magic, count, images, digest = MANIFEST.unpack_from(data)
    _require(magic in (b"FLXMAN01", b"FLXIMA01"), "unsupported FastLens manifest; expected release v1")
    _require(count > 0 and len(data) == MANIFEST.size + count * ENTRY.size, "invalid manifest length")
    shards = []
    first = 0
    for i in range(count):
        pid, start, n, size, geometry = ENTRY.unpack_from(data, MANIFEST.size + i * ENTRY.size)
        _require(pid == i and start == first and 0 < n <= images - first, "invalid partition image range")
        name = f"partitions/{i:06d}.container"
        member = (path.parent / name).resolve()
        _require(member.is_relative_to(path.parent), "partition escapes store root")
        shards.append(dict(shard_id=i, first_global_image_index=start, image_count=n,
                           fls_file_size=size, geometry_file_size=geometry,
                           fls_file_name=name, metadata_file_name=name,
                           fls_path=str(member), metadata_path=str(member)))
        first += n
    _require(first == images, "manifest image count mismatch")
    layout = IMAGE_MAJOR if magic == b"FLXIMA01" else "dct-major/spatial-major-image-minor"
    return dict(path=str(path), version=1, physical_layout=layout,
                image_count=images, source_order_sha256=digest.hex(), shard_count=count, shards=shards)


def read_region(path: Path, offset: int, size: int) -> bytes:
    with Path(path).open("rb") as stream:
        stream.seek(offset)
        data = stream.read(size)
    _require(len(data) == size, "truncated container region")
    return data


def read_directory(path: Path) -> tuple[tuple[int, int], ...]:
    path = Path(path)
    size = path.stat().st_size
    _require(size >= 144, "truncated container")
    tail = read_region(path, size - 96, 96)
    *fields, magic = DIRECTORY.unpack_from(tail)
    _require(magic == b"FLXDIR01" and read_region(path, 0, 8) == b"FastLane", "unsupported container directory")
    regions = tuple(zip(fields[::2], fields[1::2]))
    end = 0
    for offset, length in regions:
        _require(end <= offset <= size - 96 and 0 <= length <= size - 96 - offset, "invalid section bounds")
        end = offset + length
    _require(regions[0][0] == 0 and regions[0][1] >= 48 and regions[3][0] % 4096 == 0
             and regions[3][1] >= 216 and end == size - 96, "invalid DCT or geometry region")
    footer = read_region(path, regions[0][1] - 24, 24)
    _require(footer == tail[72:] and footer[16:] == b"FastLane", "inconsistent FLS footers")
    return regions


def parse_manifest(path: Path) -> dict:
    """Load partition geometry counters for scheduling and storage accounting."""
    manifest = read_manifest(path)
    image_major = manifest["physical_layout"] == IMAGE_MAJOR
    geometry_magic = b"FLXIMG01" if image_major else b"GALPBMA\0"
    capacity = None
    for shard in manifest["shards"]:
        member = Path(shard["fls_path"])
        regions = read_directory(member)
        head = read_region(member, regions[3][0], 216)
        u32 = lambda offset: struct.unpack_from("<I", head, offset)[0]
        u64 = lambda offset: struct.unpack_from("<Q", head, offset)[0]
        _require(member.stat().st_size == shard["fls_file_size"] and regions[3][1] == shard["geometry_file_size"],
                 "manifest container size mismatch")
        _require(head[:8] == geometry_magic and struct.unpack_from("<HH", head, 8) == (1, 216)
                 and u64(16) == regions[3][1], "unsupported geometry header")
        _require(head[32:64].hex() == manifest["source_order_sha256"] and
                 u64(80) == shard["first_global_image_index"] and u32(88) == shard["shard_id"] and
                 u32(92) == shard["image_count"], "manifest geometry identity mismatch")
        _require(u64(72) == regions[0][1] and u64(192) == regions[2][1] and u64(208) == regions[1][1],
                 "geometry section size mismatch")
        _require(u32(96) > 0 and u32(100) == 1024 and u64(176) >= u64(168), "invalid geometry row counts")
        if image_major:
            _require(regions[1][1] == 0 and regions[3][1] == 216 and u32(96) == 1 and u32(112) == 0
                     and u64(168) == u64(176), "invalid image-major geometry")
        _require(capacity is None or capacity == u32(96), "inconsistent rowgroup capacity")
        capacity = u32(96)
        shard.update(rowgroup_count=u32(104), block_group_count=u32(112), real_row_count=u64(168),
                     physical_row_count=u64(176), padding_row_count=u64(176)-u64(168),
                     coefficient_bytes=regions[0][1], block_group_file_size=regions[1][1],
                     metadata_file_size=regions[2][1])
    manifest.update(rowgroup_vectors=capacity,
                    rowgroups_per_shard=max(s["rowgroup_count"] for s in manifest["shards"]))
    return manifest
