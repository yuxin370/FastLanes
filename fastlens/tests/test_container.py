"""Release v1 container structural validation."""
from pathlib import Path
import shutil
import tempfile
import unittest
from fastlens.format import parse_manifest, read_directory, read_manifest

FIXTURE = Path(__file__).parent / "fixtures/formats/release-v1"


def write_manifest_fixture(path, image_counts=(4,), rowgroup_vectors=128):
    """Vary manifest/geometry counters for Python header-reader unit tests."""
    import struct
    from fastlens.format import MANIFEST, ENTRY
    source = FIXTURE / "partitions/000000.container"
    original = source.read_bytes()
    geometry = read_directory(source)[3]
    data = bytearray(MANIFEST.pack(b"FLXMAN01", len(image_counts), sum(image_counts), original[geometry[0]+32:geometry[0]+64]))
    (path.parent / "partitions").mkdir(exist_ok=True)
    first = 0
    for pid, count in enumerate(image_counts):
        member = bytearray(original)
        struct.pack_into("<QIII", member, geometry[0]+80, first, pid, count, rowgroup_vectors)
        (path.parent / f"partitions/{pid:06d}.container").write_bytes(member)
        data.extend(ENTRY.pack(pid, first, count, len(member), geometry[1]))
        first += count
    path.write_bytes(data)
    return path


class ContainerTests(unittest.TestCase):
    def test_partitions_and_sections(self):
        manifest = parse_manifest(FIXTURE / "manifest.bin")
        self.assertEqual(manifest["image_count"], 4)
        self.assertEqual([s["image_count"] for s in manifest["shards"]], [3, 1])
        for shard in manifest["shards"]:
            regions = read_directory(Path(shard["fls_path"]))
            self.assertTrue(all(size > 0 for _, size in regions))
            self.assertEqual(regions[3][0] % 4096, 0)

    def test_reject_invalid_magic_and_manifest_length(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "manifest.bin"
            original = (FIXTURE / "manifest.bin").read_bytes()
            for data in (original[:-1], b"BADMAGIC" + original[8:], original + b"x"):
                path.write_bytes(data)
                with self.assertRaises(ValueError):
                    read_manifest(path)

    def test_reject_corrupt_directory_and_geometry_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "store"
            shutil.copytree(FIXTURE, root)
            member = root / "partitions/000000.container"
            original = member.read_bytes()
            regions = read_directory(member)
            for offset in (len(original)-32, regions[3][0]+32):
                data = bytearray(original)
                data[offset] ^= 1
                member.write_bytes(data)
                with self.assertRaises(ValueError):
                    parse_manifest(root / "manifest.bin")
                member.write_bytes(original)


if __name__ == "__main__":
    unittest.main()
