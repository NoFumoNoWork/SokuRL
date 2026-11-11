"""Command 16 transport only: local ctypes memory, no mapping or native game."""

import ctypes
from enum import IntEnum

import pytest

from sokurl_platform.bridge_shared import (
    BridgeClient, BridgeMapping, COMMAND_FORFEIT_ROUND,
)


@pytest.fixture
def client():
    # Bypass __init__: it opens a real named Windows mapping.
    instance = BridgeClient.__new__(BridgeClient)
    mapping = BridgeMapping()
    instance._mapping_pointer = ctypes.pointer(mapping)
    return instance


@pytest.mark.parametrize("seat", [0, 1])
def test_forfeit_encodes_command16_and_only_transport_fields(client, seat):
    block = client.block
    block.commandSeq = 41
    block.ackSeq = 40
    block.durationFrames = 100
    block.commandArgument = 999
    block.currentFrame = 7200
    block.latest.p1.hp = 9000
    block.latest.p2.hp = 8000
    expected = type(block).from_buffer_copy(bytes(block))
    expected.commandType = 16
    expected.commandArgument = seat
    expected.durationFrames = 0
    expected.commandSeq = 42

    assert COMMAND_FORFEIT_ROUND == 16
    assert client.forfeit_round(seat) == 42
    # Sending is not an acknowledgement, HP intervention, reset or score result.
    assert bytes(block) == bytes(expected)


class Seat(IntEnum):
    LEFT = 0


@pytest.mark.parametrize("seat", [
    False, True, -1, 2, 0xFFFFFFFF, 0.0, 1.0, "0", "1", None, Seat.LEFT,
])
def test_invalid_seat_never_writes_transport(client, seat):
    client.block.commandSeq = 19
    client.block.commandType = 7
    before = bytes(client.block)
    with pytest.raises(ValueError, match="seat 0 or 1"):
        client.forfeit_round(seat)
    assert bytes(client.block) == before


def test_forfeit_sequence_wraps_to_nonzero_and_next_request_advances(client):
    client.block.commandSeq = 0xFFFFFFFF
    assert client.forfeit_round(0) == 1
    assert client.forfeit_round(1) == 2
    assert client.block.commandArgument == 1


def test_forfeit_transport_failure_is_not_a_match_loss(monkeypatch, client):
    def fail_send(*args, **kwargs):
        raise OSError("transport unavailable")

    monkeypatch.setattr(client, "_send", fail_send)
    with pytest.raises(OSError, match="transport unavailable"):
        client.forfeit_round(0)
