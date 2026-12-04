"""Process-local benchmark adapters for the fixed six-lane b2PPO experiment."""
import io
import json
import os
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter as now

import numpy as np
import psutil
import torch

import parallel_bo3 as par
import b2ppo
from b2ppo import RNNStates, Decision, _lane
from soku_rl.rl.target_card_ppo import SharedTargetCardPPO

def pack(s):
    return np.stack([a.numpy() for pair in s for a in pair])

def state(s):
    h,c,v,w=torch.from_numpy(s).unbind(0)
    return RNNStates((h,c),(v,w))

class Pipe:
    def __init__(self, pipe):
        self.pipe=pipe
        receipt=json.loads(Path(os.environ['DUAL_INITIAL']).read_bytes())
        with torch.random.fork_rng(devices=[]):
            model=SharedTargetCardPPO.load(receipt['model'],device='cpu')
        self.actor=model.policy.eval().requires_grad_(False)
        del self.actor.optimizer
        self.active=False

    def poll(self, *a): return self.pipe.poll(*a)
    def recv(self):
        op,data=self.pipe.recv()
        if op=='weights':
            version,blob,seed=data
            self.actor.load_state_dict(torch.load(io.BytesIO(blob),map_location='cpu',weights_only=True))
            self.version=version
            self.rng=torch.Generator().manual_seed(seed).get_state()
            self.pipe.send(('loaded', version))
            return self.recv()
        if op in ('act','advance'):
            self.active=True
            self.begin=now()
            self.out=None
            if op=='act':
                if data is not None:
                    st,start,obs=data
                    self.memory=state(st)
                    self.start=torch.from_numpy(start)
                    assert np.array_equal(obs,self.obs)
                with torch.inference_mode(),torch.random.fork_rng(devices=[]):
                    torch.set_rng_state(self.rng)
                    a,v,lp,self.memory=self.actor(torch.from_numpy(self.obs),self.memory,self.start)
                    self.rng=torch.get_rng_state()
                    self.out=(self.version,a.numpy(),v.numpy(),lp.numpy(),pack(self.memory))
                    data=a.numpy()
                op='advance'
            self.game=now()
        return op,data

    def send(self,msg):
        kind,payload=msg
        if kind=='result':
            obs,_,done,_=payload[0]
            self.obs=obs
            self.trace.result(payload[0])
            if done is not None:
                self.start=torch.as_tensor(done,dtype=torch.float32)
            if self.active:
                msg=(kind,(*payload,(self.out,self.begin,self.game,now())))
                self.active=False
        self.pipe.send(msg)

orig=par.serve
def serve(pipe,*a,**kw):
    from dual_lane import instrument
    with instrument(a[0]) as trace:
        proxy=Pipe(pipe)
        proxy.trace=trace
        return orig(proxy,*a,**kw)


def stamp(procs):
    def cpu(p):
        t=p.cpu_times()
        return t.user+t.system
    return np.array([cpu(p) for p in procs])

class Probe(b2ppo.ReadySampler):
    @contextmanager
    def collecting(self):
        with super().collecting():
            assert self.carried==0 and len(self.workers)==6
            self.checks={}
            self.verified=0
            self.count=[0]*6
            self.intervals=[[] for w in self.workers]
            self.broadcast=0.
            procs=[psutil.Process(),*[psutil.Process(w.process.pid) for w in self.workers]]
            games=[p for p in procs[0].children(recursive=True) if p.name().lower()=='th123.exe']
            assert len(games)==6
            procs.extend(games)
            helpers=[c for w in procs[1:7] for c in w.children() if c.name().lower()=='python.exe']
            assert len(helpers)==(0 if os.environ['DUAL_MODE']=='solo' else 6)
            procs.extend(helpers)
            before=stamp(procs)
            start=now()
            blob=io.BytesIO()
            torch.save(self.model.policy.state_dict(),blob)
            blob=blob.getvalue()
            for w in self.workers:
                w.pipe.send(('weights',(self.version,blob,2026120404+self.version*16+w.slots[0])))
            for w in self.workers:
                if par._receive(w.pipe,'loaded') != self.version:
                    raise RuntimeError('Failed to publish actor weights')
            self.broadcast=now()-start
            yield
            wall=now()-start
            consumed=stamp(procs)-before
            self.measured=dict(mode=os.environ['DUAL_MODE'],seconds=wall,
                cores=(consumed/wall).tolist(),worker_pids=[p.pid for p in procs],
                broadcast=self.broadcast,verified=self.verified,workers=[])
            for lines in self.intervals:
                a,b,c=np.asarray(lines).T
                self.measured['workers'].append(dict(n=len(lines),infer=float((b-a).sum()),
                    game=float((c-b).sum()),gap=float((a[1:]-c[:-1]).sum()),
                    gap_p95_ms=float(np.percentile(a[1:]-c[:-1],95)*1000)))
            assert self.remaining==0 and self.count==[256]*6 and not any(self.rows)
            assert self.verified==12

    def metrics(self):
        return dict(super().metrics(),cpu_probe=self.measured)

    def _dispatch(self,indices,obs,states,starts):
        for i in indices:
            q=self.rows[i]
            init=None
            if self.count[i]==0:
                init=(pack(_lane(states,i)),starts[i:i+1].numpy(),obs[i:i+1].numpy())
            if self.count[i] in (0,255):
                if q:
                    x,_,d,_=q[-1].packet[0]
                    self.checks[i]=(torch.from_numpy(x),q[-1].state,torch.as_tensor(d,dtype=torch.float32))
                else:
                    self.checks[i]=(obs[i:i+1],_lane(states,i),starts[i:i+1])
            self.workers[i].pipe.send(('act',init))
            q.append(Decision((),None))
            self.batches[1]+=1
            self.peak=max(self.peak,len(q))

    def _receive_ready(self):
        super()._receive_ready()
        for i,q in enumerate(self.rows):
            if not q or not q[-1].packet or len(q[-1].packet)==5:continue
            d=q[-1]
            out,a,b,c=d.packet[-1]
            d.packet=d.packet[:-1]
            self.intervals[i].append((a,b,c))
            self.count[i]+=1
            version,act,v,lp,memory=out
            if version != self.version:
                raise RuntimeError("Unexpected actor policy version")
            d.outputs=tuple(map(torch.from_numpy,(act,v,lp)))
            d.state=state(memory)
            if i in self.checks:
                x,prev,reset=self.checks.pop(i)
                vv,dist=self.model.policy.evaluate_actor_critic(x,prev,reset)
                torch.testing.assert_close(vv,d.outputs[1],rtol=1e-5,atol=1e-5)
                torch.testing.assert_close(dist.log_prob(d.outputs[0]),d.outputs[2],rtol=1e-5,atol=1e-5)
                self.verified+=1
