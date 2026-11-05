"""Opt-in immutable known-field capture; never a fallback to process reads.

Uses the existing native_reader semantics with sparse, explicitly captured
fields. Teacher lists remain complete (up to the existing 1024 bound). Student
32/48 overflow is metadata, never truncation of the teacher's input.
"""
import ctypes
import struct
import time
from bisect import bisect_right

from sokurl_platform.native_reader import PrivilegedReader
from sokurl_platform.native_observation import NativeObservation

MAGIC, VERSION, MAX_OBJECTS, DATA_BYTES = 0x504D4353, 2, 1024, 2 * 1024 * 1024


class Header(ctypes.LittleEndianStructure):
    _pack_ = 4
    _fields_ = [('magic', ctypes.c_uint32), ('version', ctypes.c_uint32),
        ('sequence', ctypes.c_int32), ('result', ctypes.c_int32),
        ('frame', ctypes.c_uint64), ('segment', ctypes.c_uint32),
        ('hashValid', ctypes.c_uint32), ('hash', ctypes.c_uint64),
        ('requestFull', ctypes.c_int32), ('studentCapacity', ctypes.c_uint32),
        ('overflow', ctypes.c_uint32 * 2), ('counts', ctypes.c_uint32 * 2),
        ('players', ctypes.c_uint32 * 2), ('world', ctypes.c_int32 * 6),
        ('regionCount', ctypes.c_uint32), ('payloadBytes', ctypes.c_uint32), ('mapFrame', ctypes.c_uint64)]


class FieldMemory:
    def __init__(self, data, count):
        self.blocks = {}; offset = 0
        for _ in range(count):
            if offset + 8 > len(data): raise ValueError('truncated compact region')
            address, size = struct.unpack_from('<II', data, offset); offset += 8
            if not address or not 0 < size <= 65536 or offset + size > len(data) or address + size > 2**32:
                raise ValueError('invalid compact field')
            block = data[offset:offset + size]; offset += size
            if address in self.blocks and self.blocks[address] != block:
                old = self.blocks[address]
                if old[:min(len(old), size)] != block[:min(len(old), size)]:
                    raise ValueError('inconsistent compact field')
                block = max((old, block), key=len)
            self.blocks[address] = block
        if offset != len(data): raise ValueError('extra compact payload')
        self.addresses = sorted(self.blocks)

    def read(self, address, size):
        if type(address) is not int or type(size) is not int or not 0 < size <= 65536:
            raise ValueError('invalid field read')
        for i in range(bisect_right(self.addresses, address) - 1, -1, -1):
            start = self.addresses[i]; delta = address - start
            if delta >= 65536: break
            block = self.blocks[start]
            if delta + size <= len(block): return block[delta:delta + size]
        raise ValueError(f'uncaptured compact field {address:#x}, size {size}')

    def field_reader(self, base):
        return lambda offset, kind: struct.unpack('<' + kind,
            self.read(base + offset, struct.calcsize('<' + kind)))[0]

    def close(self): pass


class CompactClient(PrivilegedReader):
    def __init__(self, pid, observation_type=NativeObservation):
        from sokurl_platform.bridge_shared import _kernel32
        self.kernel = _kernel32; self.handle = self.view = None
        self.bytes_read = 0; self.frames_read = 0; self.last = None
        super().__init__(None, observation_type)
        self.handle = self.kernel.OpenFileMappingW(6, False, rf'Local\SokuRLCompact_{pid}')
        if not self.handle: raise OSError(ctypes.get_last_error(), 'compact mapping unavailable')
        self.view = self.kernel.MapViewOfFile(self.handle, 6, 0, 0,
            ctypes.sizeof(Header) + 2 * MAX_OBJECTS * 4 + DATA_BYTES + 2 * 1152 * 4)
        if not self.view:
            self.close(); raise OSError(ctypes.get_last_error(), 'cannot map compact observation')

    def character(self, seat): return self.characters[seat]
    def objects(self, seat): return tuple(self.entity(a, None) for a in self.object_addresses[seat])
    def deck(self, seat): return (0,) * 20

    def player_keys(self, address, manager_pointer):
        if not manager_pointer:
            if self.battle_mode != 2: raise RuntimeError('null key manager outside VSCOM')
            return self.value(address + 0x754, '8i')
        return self.value(self.value(manager_pointer, 'I') + 0x38, '8i')

    def observe(self, raw, client):
        before = client.snapshot()
        if before.run_state_name != 'PAUSED' or before.game_frame != raw.frameId:
            raise RuntimeError('compact observation requires exact paused frame')
        data = ctypes.string_at(self.view, ctypes.sizeof(Header)); header = Header.from_buffer_copy(data)
        if (header.magic != MAGIC or header.version != VERSION or header.sequence <= 0 or header.sequence & 1
                or header.result != 1 or header.frame != raw.frameId or header.segment != raw.segmentId
                or header.studentCapacity not in (32, 48) or header.hashValid not in (0, 1)
                or any(c > MAX_OBJECTS for c in header.counts) or header.payloadBytes > DATA_BYTES):
            raise RuntimeError('invalid/stale/unsupported compact observation')
        at = self.view + ctypes.sizeof(Header)
        self.object_addresses = [struct.unpack('<' + 'I' * count,
            ctypes.string_at(at + seat * MAX_OBJECTS * 4, count * 4)) for seat, count in enumerate(header.counts)]
        payload = ctypes.string_at(at + 2 * MAX_OBJECTS * 4, header.payloadBytes)
        coverage = None
        if header.mapFrame == raw.frameId:
            import numpy as np
            coverage = np.frombuffer(ctypes.string_at(at + 2 * MAX_OBJECTS * 4 + DATA_BYTES, 2 * 1152 * 4),
                                     dtype='<f4').reshape(2, 3, 16, 24).copy()
            if not np.isfinite(coverage).all() or (coverage < 0).any() or (coverage > 1).any():
                raise RuntimeError('invalid native danger field')
        if ctypes.c_int32.from_address(self.view + 8).value != header.sequence:
            raise RuntimeError('compact producer advanced during capture')
        self.memory = FieldMemory(payload, header.regionCount)
        if self.segment != raw.segmentId: self.previous = [None, None]; self.segment = raw.segmentId
        self.characters = (int(raw.p1.characterId), int(raw.p2.characterId)); self.battle_mode = int(raw.battleMode)
        world = dict(zip(('battle_time', 'weather', 'weather2', 'weather_time', 'stage_number', 'bgm_number'), header.world))
        world['frame'] = int(header.frame)
        players = tuple(self.fighter(int(address), seat, world['weather']) for seat, address in enumerate(header.players))
        self.previous = players
        after = client.snapshot()
        if after.run_state_name != 'PAUSED' or (after.game_frame, after.latest.segmentId) != (raw.frameId, raw.segmentId):
            raise RuntimeError('game advanced during compact decoding')
        self.bytes_read += len(data) + sum(header.counts) * 4 + len(payload); self.frames_read += 1
        self.last = dict(frame=int(header.frame), segment=int(header.segment),
            hash_valid=bool(header.hashValid), state_hash=int(header.hash) if header.hashValid else None,
            capacity=int(header.studentCapacity), overflow=tuple(bool(x) for x in header.overflow),
            counts=tuple(header.counts), payload_bytes=len(payload), regions=int(header.regionCount))
        return tuple(self.observation_type(world, players if seat == 0 else players[::-1],
            coverage=None if coverage is None else dict(frame=int(header.frame), segment=int(header.segment),
                values=coverage[seat], kind='past_motion_swept_aabb_not_engine_trajectory')) for seat in (0, 1))

    def request_full(self, client, timeout=5.):
        if client.snapshot().run_state_name != 'PAUSED': raise RuntimeError('pause before full snapshot request')
        ctypes.c_int32.from_address(self.view + Header.requestFull.offset).value = 1
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            sequence = ctypes.c_int32.from_address(self.view + 8).value
            header = Header.from_buffer_copy(ctypes.string_at(self.view, ctypes.sizeof(Header)))
            if sequence == header.sequence and sequence > 0 and not sequence & 1 and not header.requestFull and header.hashValid:
                snapshot=client.snapshot()
                if (snapshot.run_state_name=='PAUSED' and snapshot.game_frame==header.frame
                        and snapshot.latest.segmentId==header.segment and snapshot.latest.stateHash==header.hash):
                    return snapshot
            time.sleep(.001)
        raise TimeoutError('full compact snapshot request not acknowledged')

    def close(self):
        if self.view: self.kernel.UnmapViewOfFile(self.view); self.view = None
        if self.handle: self.kernel.CloseHandle(self.handle); self.handle = None
