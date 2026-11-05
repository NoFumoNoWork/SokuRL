"""Versioned opt-in P1 input programs consumed by the running Bridge, not Step."""
import ctypes
import time
from .command_input import Keys, DIRECTIONS, BUTTONS

MAGIC, VERSION, CAPACITY = 0x51495452, 2, 256


class Stage(ctypes.LittleEndianStructure):
    _pack_ = 4
    _fields_ = [('keys', ctypes.c_int32 * 8), ('frames', ctypes.c_uint32)]


class Program(ctypes.LittleEndianStructure):
    _pack_ = 4
    _fields_ = [('id', ctypes.c_uint32), ('count', ctypes.c_uint32), ('stages', Stage * CAPACITY)]


class Mapping(ctypes.LittleEndianStructure):
    _pack_ = 4
    _fields_ = [(k, ctypes.c_uint32) for k in ('magic','version','size','request','ack','operation','result')]+[
        ('heartbeat',ctypes.c_uint64)]+[(k,ctypes.c_uint32) for k in
        ('statusSequence','enabled','pending','active','completed','remaining','stage')]+[
        ('frame',ctypes.c_uint64),('program',Program)]


assert ctypes.sizeof(Mapping) == 9296


def encode_program(stages, identity, facing):
    stages=tuple(stages)
    if type(identity) is not int or not 0<identity<2**32 or facing not in (-1,1):
        raise ValueError('positive program ID and valid facing required')
    if not 0<len(stages)<=CAPACITY:raise ValueError('bounded nonempty program required')
    result=Program();result.id=identity;result.count=len(stages)
    for target,source in zip(result.stages,stages):
        if not isinstance(source,Keys):raise ValueError('realtime queue accepts finite key programs, not inferred gates')
        if (source.direction not in DIRECTIONS or type(source.frames) is not int or
                not 1<=source.frames<=10000 or any(b not in BUTTONS for b in source.buttons)):
            raise ValueError('invalid realtime key stage')
        x,y=DIRECTIONS[source.direction];values=[x*facing,y,0,0,0,0,0,0]
        for button in source.buttons:values[BUTTONS[button]]=1
        target.keys[:]=values;target.frames=source.frames
    return result


class RealtimeInputClient:
    def __init__(self,pid):
        from .bridge_shared import _kernel32
        self.kernel=_kernel32;self.handle=self.view=None;self.block=None;self.serial=0
        self.kernel.GetTickCount64.restype=ctypes.c_uint64
        self.handle=self.kernel.OpenFileMappingW(6,False,rf'Local\SokuRLRealtime_{pid}')
        if not self.handle:raise RuntimeError('Realtime input queue unavailable; load the updated Bridge first')
        self.view=self.kernel.MapViewOfFile(self.handle,6,0,0,ctypes.sizeof(Mapping))
        if not self.view:
            self.close();raise OSError('Cannot map realtime input queue')
        self.block=Mapping.from_address(self.view)
        if (self.block.magic,self.block.version,self.block.size)!=(MAGIC,VERSION,ctypes.sizeof(Mapping)):
            self.close();raise RuntimeError('Realtime input ABI mismatch')

    def heartbeat(self):self.block.heartbeat=self.kernel.GetTickCount64()

    def request(self,operation,program=None):
        if self.block.request!=self.block.ack:raise RuntimeError('Previous realtime request still pending')
        self.heartbeat()
        if program is not None:self.block.program=program
        self.block.operation=operation
        sequence=(self.block.request+1)&0xffffffff or 1
        self.block.request=sequence
        end=time.monotonic()+2
        while self.block.ack!=sequence:
            if time.monotonic()>end:raise TimeoutError('Realtime request not acknowledged; no retry or fallback')
            time.sleep(.001)
        if self.block.result!=1:raise RuntimeError(f'Realtime request rejected ({self.block.result}): unsafe, disabled or queue full')

    def enable(self):self.request(1)
    def enqueue(self,stages,facing,*,replace_movement=False):
        identity=self.serial+1
        self.request(6 if replace_movement else 2,encode_program(stages,identity,facing));self.serial=identity
        return identity
    def clear_pending(self):self.request(3)
    def stop(self):self.request(4)
    def release_active(self):self.request(5)

    def snapshot(self):
        self.heartbeat()
        for _ in range(100):
            before=self.block.statusSequence
            if before&1:continue
            result={k:int(getattr(self.block,k)) for k in
                ('enabled','pending','active','completed','remaining','stage','frame')}
            if before==self.block.statusSequence:return result
        raise RuntimeError('Realtime status changed during read')

    def close(self):
        self.block=None
        if self.view:self.kernel.UnmapViewOfFile(self.view)
        if self.handle:self.kernel.CloseHandle(self.handle)
        self.view=self.handle=None
