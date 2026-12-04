"""Read two seats concurrently inside the owner's paused-frame observation."""

import multiprocessing as mp
import pickle
import struct
import traceback

from .memory import ProcessMemory
from .native_reader import PrivilegedReader

# One outstanding request per game. Only the private child writes the payload.
_REQUEST = struct.Struct("<QIQIi")
_REPLY = struct.Struct("<QIQI")
_CAPACITY = 4 * 1024 * 1024


class SharedSeatReader(PrivilegedReader):
    """The shared policy schema redacts deck order in both processes."""

    def deck(self, seat):
        return (0,) * 20


def _serve(pid, pipe, storage):
    try:
        reader = SharedSeatReader(ProcessMemory(pid))
        try:
            buf = memoryview(storage).cast("B")
            pipe.send_bytes(b"ready")
            while True:
                request = pipe.recv_bytes()
                if not request:
                    return
                seq, segment, frame, address, weather = _REQUEST.unpack(request)
                reader.memory.begin_frame()
                if segment != reader.segment:
                    reader.previous[1] = None
                    reader.segment = segment
                player = reader.fighter(address, 1, weather)
                data = pickle.dumps(player, protocol=5)
                if len(data) > len(buf):
                    raise OverflowError("P2 observation exceeds shared buffer")
                buf[:len(data)] = data
                reader.previous[1] = player
                pipe.send_bytes(_REPLY.pack(seq, segment, frame, len(data)))
        finally:
            reader.close()
    except EOFError:
        return
    except BaseException:
        pipe.send_bytes(b"error:" + traceback.format_exc().encode())
        raise
    finally:
        pipe.close()


class SplitSeatReader(SharedSeatReader):
    """Own the P1 reader and a persistent P2 helper for a single game PID."""

    def __init__(self, pid, observation_type):
        ctx = mp.get_context("spawn")
        self.storage = ctx.RawArray("B", _CAPACITY)
        self.buf = memoryview(self.storage).cast("B")
        self.seq = 0
        self.pipe, child = ctx.Pipe()
        self.process = ctx.Process(target=_serve, args=(pid, child, self.storage),
                                   name=f"seat2-{pid}", daemon=True)
        try:
            self.process.start()
        finally:
            child.close()
        try:
            if self._receive(60) != b"ready":
                raise RuntimeError("P2 reader did not initialize")
            super().__init__(ProcessMemory(pid), observation_type)
        except BaseException:
            self._stop()
            raise

    def _receive(self, timeout):
        if not self.pipe.poll(timeout):
            raise TimeoutError("P2 observation timed out")
        packet = self.pipe.recv_bytes()
        if packet.startswith(b"error:"):
            raise RuntimeError(packet.decode())
        return packet

    def _players(self, battle, world):
        self.seq += 1
        key = self.seq, self.segment, world["frame"]
        weather = world["weather"]
        self.pipe.send_bytes(_REQUEST.pack(*key, self.value(battle + 0x10, "I"), weather))
        first = self.fighter(self.value(battle + 0xC, "I"), 0, weather)
        seq, segment, frame, size = _REPLY.unpack(self._receive(10))
        if (seq, segment, frame) != key or not 0 < size <= len(self.buf):
            raise RuntimeError("P2 observation does not match the paused frame")
        second = pickle.loads(self.buf[:size])
        return first, second

    def _stop(self):
        try:
            if self.process.is_alive():
                try:
                    self.pipe.send_bytes(b"")
                except (BrokenPipeError, EOFError, OSError):
                    pass
            self.process.join(5)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(5)
                raise RuntimeError("P2 reader did not stop cleanly")
        finally:
            self.pipe.close()

    def close(self):
        try:
            self._stop()
        finally:
            super().close()
