"""One persistent native reader and opponent pair per sampler, for the local benchmark."""
from contextlib import contextmanager, ExitStack
from time import perf_counter as clock
import multiprocessing as mp
import traceback, os

def worker(pipe,policies):
    from game_runtime.privileged import SharedCurrentReader, ProcessMemory
    from sokurl_platform.bridge_shared import BridgeClient
    from dual_opponent import OpponentPair
    resources = ExitStack()
    try:
        pipe.send(('ready',))
        while True:
            request=pipe.recv()
            if request is None:
                return
            key,init=request
            if init is not None:
                resources.close()
                pid,seed,seat=init
                client=BridgeClient(pid)
                resources.callback(client.close)
                reader=SharedCurrentReader(ProcessMemory(pid))
                resources.callback(reader.close)
                pair=OpponentPair(seed,seat,policies)
            start=clock()
            snap=client.snapshot()
            if (snap.latest.segmentId,snap.game_frame)!=key or snap.run_state_name!='PAUSED':
                raise RuntimeError('helper received a stale frame')
            native=reader.observe(snap.latest,client)
            captured=clock()
            pipe.send(('native',key,native,captured-start))
            sent=clock()
            candidates=pair.commands(native)
            pipe.send(('ai',key,candidates,sent-captured,clock()-sent))
    except EOFError:
        return
    except BaseException:
        pipe.send(('error',traceback.format_exc()))
        raise
    finally:
        resources.close()
        pipe.close()

class Channel:
    def __init__(self,world,slot,trace,verify):
        self.world,self.slot,self.trace,self.verify=world,slot,trace,verify
        self.pending=None
        ctx=mp.get_context('spawn')
        self.pipe,child=ctx.Pipe()
        opponent=world.opponents['MarisaGodToPassive']
        policies=(opponent.god.policy,opponent.passive.policy)
        self.p=ctx.Process(target=worker,args=(child,policies),daemon=True,name='dual-reader-'+str(slot))
        os.environ['SOKURL_DUAL_HELPER']='1'
        try:
            self.p.start()
        finally:
            os.environ.pop('SOKURL_DUAL_HELPER')
            child.close()
    def stat(self,key,value):
        stats=self.trace.stats
        stats[key]=stats.get(key,0)+value
    def recv(self,kind,key=None):
        if not self.pipe.poll(90):
            raise TimeoutError((kind,key,self.p.pid))
        packet=self.pipe.recv()
        if packet[0]=='error': raise RuntimeError(packet[1])
        if packet[0]!=kind or (key is not None and packet[1]!=key):
            raise RuntimeError(('out of order',kind,key,packet[:2]))
        return packet[2:]
    def commands(self,frame):
        if self.pending is None or self.pending[1]!=frame:
            raise RuntimeError(('unexpected opponent frame',frame,self.pending))
        if self.verify and self.trace.n>=256:
            self.inbox.reference=None
        start=clock()
        commands,send,ai=self.recv('ai',self.pending)
        self.stat('wait_ai',clock()-start)
        self.stat('send_native',send)
        self.stat('ai',ai)
        self.stat('commands',1)
        self.pending=None
        return commands
    def read(self,reader,original,raw,bridge,known_dropped):
        from soku_rl.env.observation.shared_native import sanitize_native
        key=(int(raw.segmentId),int(raw.frameId))
        init=None
        if not key[1]:
            if self.pending is not None:
                self.recv('ai',self.pending)
                self.pending=None
            context=self.world.context[self.slot]
            init=(reader.pid,context['opponent_seed'],1-context['player'])
        if self.pending is not None:
            raise RuntimeError(('missing opponent input',self.pending))
        def check():
            s=bridge.snapshot()
            if (s.latest.segmentId,s.game_frame)!=key or s.run_state_name!='PAUSED':
                raise RuntimeError(('game moved during dual capture',key))
        check()
        start=clock()
        self.pipe.send((key,init))
        # The public animation and the one event stream stay on the sampler.
        # The enclosing checks retain the shared reader's paused-frame contract.
        reader.shared_teacher_context=False
        try:
            result=original(raw,bridge,known_dropped=known_dropped)
        finally:
            reader.shared_teacher_context=True
        mid=clock()
        native,duration=self.recv('native',key)
        got=clock()
        if self.verify and self.trace.n < 256:
            ref=reader.shared_reader.observe(raw,bridge)
            if any(x.world!=y.world or x.players!=y.players for x,y in zip(native,ref,strict=True)):
                raise RuntimeError(('native mismatch',key))
            self.stat('verified_native',1)
        check()
        result.diagnostics['shared_native_context']=tuple(sanitize_native(o) for o in native)
        self.pending=key
        self.stat('native',duration)
        self.stat('public_events',mid-start)
        self.stat('wait_native',got-mid)
        self.stat('reads',1)
        return result
    def close(self):
        try:
            if self.p.is_alive():
                if self.pending is not None:
                    self.recv('ai',self.pending)
                self.pipe.send(None)
        finally:
            self.pipe.close()
            self.p.join(12)
            if self.p.is_alive():
                self.p.terminate()
                self.p.join(5)
                raise RuntimeError('reader did not exit')
            if self.p.exitcode: raise RuntimeError(('reader failed',self.p.exitcode))

@contextmanager
def attach(world,slot,trace,verify):
    from dual_opponent import bind
    ch=Channel(world,slot,trace,verify)
    create=world.batch._create_reader
    reset=world.reset_slots
    def make(pid):
        r=create(pid)
        if not (r.mode=='animation' and r.shared_teacher_context and not r.compact and not r.split_seats
                and not r.compact_transport_only and r.native_combat is not None):
            r.close()
            raise ValueError('Unsupported dual probe observation setup')
        original=r.read
        def read(raw,bridge,*,known_dropped=None):
            return ch.read(r,original,raw,bridge,known_dropped)
        r.read=read
        return r
    def reset_lane(slots):
        reset(slots)
        ch.inbox=bind(world.actors[slot],ch.commands,verify and trace.n<256)
    try:
        ch.recv('ready')
        world.batch._create_reader=make
        world.reset_slots=reset_lane
        yield
    finally:
        world.batch._create_reader=create
        world.reset_slots=reset
        ch.close()
