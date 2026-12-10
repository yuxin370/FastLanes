"""Read small format vectors independently using the normative Markdown field tables."""
import json
from pathlib import Path
import re
import struct
import unittest

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / 'fastlens/docs/spec'
VECTORS = Path(__file__).parent / 'fixtures/formats'


def crc64(data, zero_field=None):
    # Bitwise reference, independent of the production table-based implementation.
    crc = 0
    for index, byte in enumerate(data):
        if zero_field is not None and zero_field <= index < zero_field + 8:
            byte = 0
        crc ^= byte << 56
        for _ in range(8):
            crc = ((crc << 1) ^ (0x42f0e1eba9ea3693 if crc >> 63 else 0)) & ((1 << 64) - 1)
    return crc


def header(data, document, table=0):
    """Use the published offsets and types, so a wrong table fails on real bytes."""
    source = (SPEC / document).read_text()
    tables = re.findall(r'\| Offset \| Type \| Meaning \|\n[^\n]+\n((?:\|[^\n]+\n)+)', source)
    values = {}
    for line in tables[table].splitlines():
        position, kind, meaning = [cell.strip() for cell in line.split('|')[1:4]]
        offset = int(position.split('..')[0])
        if kind == '6 × (u64 offset, u64 size)':
            kind = 'u64[12]'
        match = re.fullmatch(r'(byte|[ui](?:8|16|32|64))(?:\[(\d+)\])?', kind)
        if match is None:
            raise ValueError(f'unsupported field type in {document}: {kind}')
        base, count = match[1], int(match[2] or 1)
        if base == 'byte':
            value = data[offset:offset + count]
            assert len(value) == count
            if offset == 0:
                magic = re.search(r'`([^`]+)`', meaning)[1].replace('\\0', '\0').encode('ascii')
                assert value == magic, (document, value, magic)
            value = value.hex()
        else:
            codes = {'u8': 'B', 'u16': 'H', 'u32': 'I', 'u64': 'Q',
                     'i8': 'b', 'i16': 'h', 'i32': 'i', 'i64': 'q'}
            decoded = struct.unpack_from('<' + codes[base] * count, data, offset)
            value = decoded[0] if count == 1 else list(decoded)
            constant = re.search(r'(?:format version, (?:currently )?|metadata version, |version, |header bytes, )`?(\d+)', meaning)
            if constant:
                assert value == int(constant[1]), (document, offset, value, constant[1])
        values[str(offset)] = value
    return values


class Cursor:
    def __init__(self, data, offset):
        self.data, self.offset = data, offset

    def take(self, fmt):
        result = struct.unpack_from('<' + fmt, self.data, self.offset)
        self.offset += struct.calcsize('<' + fmt)
        return result

    def string(self):
        size, = self.take('I')
        value = self.data[self.offset:self.offset + size]
        assert len(value) == size
        self.offset += size
        return value.decode('utf-8')


def describe_store(root):
    data = (root / 'manifest.bin').read_bytes()
    manifest = header(data, 'MANIFEST.md')
    assert len(data) == 52 + manifest['8'] * 32
    partitions = []
    first = 0
    for index in range(manifest['8']):
        pid, start, count, size, geometry_size = struct.unpack_from('<IQIQQ', data, 52 + index * 32)
        assert pid == index and start == first
        first += count
        raw = (root / f'partitions/{pid:06d}.container').read_bytes()
        assert len(raw) == size
        directory = header(raw[-96:-24], 'STORE.md')
        sections = [(directory[str(at)], directory[str(at+8)]) for at in (0, 16, 32, 48)]
        assert sections[0][0] == 0 and sections[3][0] % 4096 == 0
        assert raw[sections[0][1]-24:sections[0][1]] == raw[-24:]
        assert sections[3][0] + sections[3][1] == len(raw) - 96
        assert all(offset+length <= sections[i+1][0] for i, (offset, length) in enumerate(sections[:-1]))
        jpeg = raw[sections[2][0]:sum(sections[2])]
        meta = header(jpeg, 'IMAGE_METADATA.md')
        assert meta['18'] == count
        cursor, tags = Cursor(jpeg, 38), []
        while cursor.offset < len(jpeg):
            tag, length = cursor.take('HQ')
            payload = jpeg[cursor.offset:cursor.offset+length]
            assert len(payload) == length
            if tag == 1:
                assert length == meta['26'] * 28
            elif tag == 2:
                matrices, = struct.unpack_from('<I', payload)
                assert length == 4 + meta['30'] * 20 + matrices * 136
                for profile in range(meta['30']):
                    ref, = struct.unpack_from('<I', payload, 4 + profile * 20 + 16)
                    assert ref < matrices
            elif tag == 3:
                assert length == count * (17 + meta['26'] * 25)
            elif tag == 4:
                assert payload[0] == 1 and struct.unpack_from('<Q', payload, 1)[0] == count
            tags.append([tag, length])
            cursor.offset += length
        assert cursor.offset == len(jpeg)
        assert [t for t, _ in tags] == sorted(set(t for t, _ in tags))
        geometry = raw[sections[3][0]:sum(sections[3])]
        geom = header(geometry, 'GEOMETRY.md')
        assert geom['16'] == geometry_size == len(geometry)
        assert geom['24'] == crc64(geometry, 24)
        assert geom['32'] == manifest['20']
        assert geom['80'] == start and geom['88'] == pid and geom['92'] == count
        assert geom['72'] == sections[0][1]
        assert geom['192'] == len(jpeg) and geom['184'] == crc64(jpeg)
        groups = raw[sections[1][0]:sum(sections[1])]
        assert geom['208'] == len(groups) and geom['200'] == crc64(groups)
        offsets = geom['128'] + [len(geometry)]
        assert offsets == sorted(offsets) and offsets[0] == 216
        for section, key, stride in ((0, '108', 64), (2, '116', 8), (4, '120', 24)):
            assert offsets[section+1]-offsets[section] == geom[key] * stride
        partitions.append(dict(id=pid, first_image=start, images=count,
                               directory=directory, metadata_header=meta,
                               metadata_sections=tags, geometry_header=geom))
    assert first == manifest['12']
    return dict(manifest_header=manifest, partitions=partitions)


class BinarySpecificationTests(unittest.TestCase):
    def test_published_vectors_match_normative_fields(self):
        for layout in ('release-v1',):
            with self.subTest(layout=layout):
                root = VECTORS / layout
                expected = json.loads((root / 'expected.json').read_text())
                self.assertEqual(describe_store(root), expected)


if __name__ == '__main__':
    unittest.main()
