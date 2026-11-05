"""Strict existing-field reads at x86 allocation boundaries; no game required."""
import ctypes
import os
import struct
from ctypes import wintypes

import pytest

from sokurl_platform.memory import ProcessMemory
from sokurl_platform.native_layout import FIGHTER_FIELDS, SPECIAL_FIELDS
from sokurl_platform.native_reader import PrivilegedReader


class BytesMemory(ProcessMemory):
    def __init__(self, address=0x10000, size=0x1000):
        self.base = address
        self.data = bytes((i * 17 + 3) % 256 for i in range(size))
        self.pages = {}
        self.calls = []

    def _read_exact(self, address, size):
        self.calls.append((address, size))
        start = address - self.base
        if not 0 <= start <= len(self.data) - size:
            raise OSError(299, f'required data unreadable: {address:#x}+{size:#x}')
        return self.data[start:start + size]


def test_only_requested_bytes_and_frame_local_cache():
    memory = BytesMemory(address=0x10FFD, size=6)
    assert memory.read(0x10FFD, 6) == memory.data
    assert memory.calls == [(0x10FFD, 3), (0x11000, 3)]
    assert memory.read(0x10FFE, 4) == memory.data[1:5]
    assert len(memory.calls) == 2
    memory.begin_frame()
    assert memory.read(0x10FFE, 1) == memory.data[1:2]
    assert memory.calls[-1] == (0x10FFE, 1)
    with pytest.raises(OSError, match='required data unreadable'):
        memory.read(0x11003, 1)


@pytest.mark.parametrize('address,size', [(True, 1), (1, True), (0, 1),
    (-1, 1), (2**32, 1), (2**32-1, 2), (1, 0), (1, 65537), (1, 1.5)])
def test_invalid_x86_ranges_fail(address, size):
    with pytest.raises(ValueError, match='invalid 32-bit'):
        BytesMemory().read(address, size)


@pytest.mark.parametrize('character', range(20))
def test_typed_fighter_fields_equal_original_dense_values(character):
    memory = BytesMemory()
    reader = PrivilegedReader(memory)
    read = reader.fighter_reader(memory.base, character)
    fields = list(FIGHTER_FIELDS.values()) + [(0x5E4, 'H'), (0x5E6, 'B'),
        (0x5EC, 'I'), (0x5F0, 'I'), (0x5F4, 'I'), (0x5F8, 'i'), (0x750, 'I')]
    fields += [(offset, kind) for owner, offset, kind in SPECIAL_FIELDS.values()
               if owner in (-1, character)]
    if character == 10:
        fields += [(0x8A0, 'i'), (0x8A0, 'f')]
    for offset, kind in fields:
        expected = struct.unpack_from('<' + kind, memory.data, offset)[0]
        actual = read(offset, kind)
        assert struct.pack('<' + kind, actual) == struct.pack('<' + kind, expected)
    assert memory.read(memory.base + 0x6C4, 16) == memory.data[0x6C4:0x6D4]
    if character == 1:
        assert max(address + size - memory.base for address, size in memory.calls) == 0x894
        with pytest.raises(ValueError, match='undeclared fighter field'):
            read(0x924, 'h')


@pytest.mark.parametrize('character', range(20))
def test_complete_fighter_output_matches_dense_reference(character):
    class DenseReference(PrivilegedReader):
        def fighter_reader(self, address, character):
            data = self.memory.read(address + 0x400, 0x530)
            return lambda offset, kind: struct.unpack_from('<' + kind, data, offset - 0x400)[0]

    def make(reader_type):
        memory = BytesMemory()
        values = bytearray(4096)
        for name, (offset, kind) in FIGHTER_FIELDS.items():
            struct.pack_into('<' + kind, values, offset, 1.25 if kind == 'f' else 2)
        memory.data = bytes(values)
        reader = reader_type(memory)
        reader.entity = lambda address, previous: {'act': 400, 'hp': 10000}
        reader.character = lambda seat: character
        reader.player_keys = lambda address, manager: (-3, 2, 1, 0, 4, 0, 0, 0)
        reader.objects = lambda seat: ()
        reader.deck = lambda seat: tuple(range(20))
        return reader

    sparse, dense = make(PrivilegedReader), make(DenseReference)
    assert sparse.fighter(0x10000, 0, 0) == dense.fighter(0x10000, 0, 0)
    # Persistent float and card semantics must also survive repeated observations.
    sparse.previous[0] = sparse.fighter(0x10000, 0, 0)
    dense.previous[0] = dense.fighter(0x10000, 0, 0)
    assert sparse.fighter(0x10000, 0, 11) == dense.fighter(0x10000, 0, 11)


def test_required_fighter_field_cannot_be_dropped():
    memory = BytesMemory(size=0x893)
    with pytest.raises(OSError, match='required data unreadable'):
        PrivilegedReader(memory).fighter_reader(memory.base, 1)


@pytest.mark.parametrize('success,transferred', [(False, 0), (False, 2), (True, 2)])
def test_partial_read_is_never_accepted_or_zero_filled(success, transferred):
    class Kernel:
        def ReadProcessMemory(self, handle, address, buffer, size, count):
            ctypes.cast(count, ctypes.POINTER(ctypes.c_size_t))[0] = transferred
            ctypes.set_last_error(299)
            return success
    memory = ProcessMemory.__new__(ProcessMemory)
    memory.kernel, memory.handle, memory.pages = Kernel(), 1, {}
    memory._region = lambda address: {'test_address': address}
    with pytest.raises(OSError, match='requested=0x4, transferred=') as caught:
        memory.read(0x10000, 4)
    assert caught.value.errno == 299
    assert memory.pages[0x10000] == []


@pytest.mark.skipif(os.name != 'nt', reason='Windows ReadProcessMemory validation')
def test_windows_marisa_fields_at_guard_page_boundary():
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD]
    kernel.VirtualAlloc.restype = ctypes.c_void_p
    kernel.VirtualProtect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD,
                                     ctypes.POINTER(wintypes.DWORD)]
    kernel.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD]
    allocation = kernel.VirtualAlloc(0x35000000, 8192, 0x3000, 4)
    assert allocation and allocation + 8192 < 2**32
    memory = None
    try:
        old = wintypes.DWORD()
        assert kernel.VirtualProtect(allocation + 4096, 4096, 1, ctypes.byref(old))
        fighter = allocation + 4096 - 0x894
        memory = ProcessMemory(os.getpid())
        with pytest.raises(OSError, match='game memory read failed') as caught:
            memory.read(fighter + 0x400, 0x530)
        assert 'protect' in str(caught.value) and 'transferred=' in str(caught.value)
        memory.begin_frame()
        read = PrivilegedReader(memory).fighter_reader(fighter, 1)
        assert read(0x892, 'h') == 0
        memory.begin_frame()
        with pytest.raises(OSError, match='game memory read failed'):
            PrivilegedReader(memory).fighter_reader(fighter + 2, 1)
    finally:
        if memory is not None:
            memory.close()
        assert kernel.VirtualFree(allocation, 0, 0x8000)
