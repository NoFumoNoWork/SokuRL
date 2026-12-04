"""Protocol tests only. Live comparisons use the original serial reader."""
import pickle
from unittest.mock import Mock

import pytest

from sokurl_platform import split_seat_reader as split


def make_reader():
    reader = object.__new__(split.SplitSeatReader)
    reader.seq = 0
    reader.segment = 7
    reader.pipe = Mock()
    reader.value = lambda address, kind: address
    reader.fighter = Mock(return_value={"seat": 0})
    reader.buf = memoryview(pickle.dumps({"seat": 1, "objects": (1, 2)}))
    return reader


def test_merge_uses_same_frame_and_p1_p2_order():
    reader = make_reader()
    frame = 2**32 + 1
    reader.pipe.recv_bytes.return_value = split._REPLY.pack(1, 7, frame, len(reader.buf))
    players = reader._players(100, {"frame": frame, "weather": 3})
    assert players == ({"seat": 0}, {"seat": 1, "objects": (1, 2)})
    reader.fighter.assert_called_once_with(112, 0, 3)
    assert split._REQUEST.unpack(reader.pipe.send_bytes.call_args.args[0]) == (1, 7, frame, 116, 3)
    assert reader.deck(0) == reader.deck(1) == (0,) * 20


@pytest.mark.parametrize("reply", [(0, 7, 100, 1), (1, 8, 100, 1), (1, 7, 99, 1),
                                    (1, 7, 100, 0), (1, 7, 100, 10000)])
def test_reject_stale_or_incomplete_p2(reply):
    reader = make_reader()
    reader.pipe.recv_bytes.return_value = split._REPLY.pack(*reply)
    with pytest.raises(RuntimeError, match="paused frame"):
        reader._players(100, {"frame": 100, "weather": 0})


def test_timeout_and_worker_failure_propagate():
    reader = make_reader()
    reader.pipe.poll.return_value = False
    with pytest.raises(TimeoutError):
        reader._receive(1)
    reader.pipe.poll.return_value = True
    reader.pipe.recv_bytes.return_value = b"error:failed to read fighter"
    with pytest.raises(RuntimeError, match="failed to read fighter"):
        reader._receive(1)
