"""Opt-in native local-match lifecycle; separate from the training ABI12."""
from dataclasses import dataclass
import ctypes
import struct
import time

MAGIC, VERSION, SIZE = 0x484D4B53, 1, 64
WIRE = struct.Struct('<12IQ2I')
PHASES = ('menu', 'loading', 'battle', 'postmatch')


@dataclass(frozen=True)
class HumanMatchSnapshot:
    scene: int
    phase: str
    match: int
    round: int
    scores: tuple[int, int]
    stage: int
    music: int
    frame: int
    cards_disabled: bool


def decode_status(data):
    if len(data) != SIZE:
        raise ValueError('Human-match status requires64 bytes')
    magic, version, size, sequence, scene, phase, match, round_id, left, right, stage, music, frame, cards, reserved = WIRE.unpack(data)
    if (magic, version, size) != (MAGIC, VERSION, SIZE):
        raise ValueError('Human-match lifecycle ABI differs; use the human-session Bridge')
    if sequence & 1:
        raise ValueError('Incomplete human-match publication')
    if phase >= len(PHASES) or cards not in (0, 1) or reserved:
        raise ValueError('Invalid human-match lifecycle status')
    return HumanMatchSnapshot(scene, PHASES[phase], match, round_id,
                              (left, right), stage, music, frame, bool(cards))


class HumanMatchClient:
    def __init__(self, pid):
        from .realtime import _Mapping
        self.mapping = _Mapping(pid, 'HumanMatch', SIZE, False)
        try:
            self.snapshot()
        except BaseException:
            self.close()
            raise

    def snapshot(self):
        end = time.monotonic()+.25
        while time.monotonic() < end:
            before = ctypes.c_uint32.from_address(self.mapping.view+12).value
            if not before & 1:
                data = ctypes.string_at(self.mapping.view, SIZE)
                after = ctypes.c_uint32.from_address(self.mapping.view+12).value
                if before == after == WIRE.unpack(data)[3]:
                    return decode_status(data)
            time.sleep(.001)
        raise TimeoutError('Human-match lifecycle publication remained busy')

    def close(self):
        self.mapping.close()
