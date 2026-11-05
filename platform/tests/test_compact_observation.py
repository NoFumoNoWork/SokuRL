import ctypes
import struct

import pytest

from sokurl_platform.compact_observation import Header, FieldMemory


def pack(*regions):
    return b''.join(struct.pack('<II', a, len(b)) + b for a, b in regions)


def test_layout_and_sparse_boundaries():
    assert ctypes.sizeof(Header) == 112
    assert Header.frame.offset == 16 and Header.requestFull.offset == 40
    memory = FieldMemory(pack((0x100, struct.pack('<4f', 1, 2, 3, 4)),
                              (0x112, struct.pack('<b', -1))), 2)
    assert memory.field_reader(0x100)(4, 'f') == 2
    assert memory.field_reader(0x100)(0x12, 'b') == -1
    with pytest.raises(ValueError, match='uncaptured'): memory.read(0x110, 1)
    with pytest.raises(ValueError, match='uncaptured'): memory.read(0x10C, 5)


def test_payload_truncation_and_duplicates():
    for data, count in ((b'abc', 1), (pack((0x100, b'ab'))[:-1], 1),
                        (pack((0x100, b'a')), 0)):
        with pytest.raises(ValueError): FieldMemory(data, count)
    memory = FieldMemory(pack((0x100, b'ab'), (0x100, b'abcd')), 2)
    assert memory.read(0x100, 4) == b'abcd'
    with pytest.raises(ValueError, match='inconsistent'):
        FieldMemory(pack((0x100, b'ab'), (0x100, b'ax')), 2)
