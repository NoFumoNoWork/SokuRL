"""Isolated dual-reader benchmark. Hash actual step inputs and rollout outputs by lane."""
import hashlib, json, os, struct
from pathlib import Path
from contextlib import contextmanager

class Trace:
    def __init__(self, slot):
        self.slot=slot
        self.n=0
        self.frames=0
        self.hashes={k:hashlib.sha256() for k in ('actions','obs','rewards','frames')}
        self.rows=[]
        self.stats={}
    def result(self,result):
        obs,reward,done,info=result
        self.hashes['obs'].update(obs.tobytes())
        if done is None: return
        self.n+=1
        self.hashes['rewards'].update(reward.tobytes()+done.tobytes())
        for item,r in zip(info[0]['decision_frame_infos'],info[0]['decision_frame_rewards'],strict=True):
            self.hashes['frames'].update(struct.pack('<Id',item['frame'],r))
        if self.n%256==0:
            self.rows.append(dict(decisions=self.n,submitted=self.frames,**{k:v.hexdigest() for k,v in self.hashes.items()},stats=self.stats.copy()))
            self.stats.clear()
            if os.environ['DUAL_MODE']=='verify':
                ref=Path(os.environ['DUAL_BASELINE'])/f'lane-{self.slot}.json'
                base=json.loads(ref.read_text())[len(self.rows)-1]
                diff=[k for k in base if k!='stats' and base[k]!=self.rows[-1][k]]
                if diff: raise RuntimeError(('trajectory mismatch',self.slot,self.n,diff))
    def write(self):
        (Path(os.environ['DUAL_PATH'])/f'lane-{self.slot}.json').write_text(json.dumps(self.rows,indent=2))

@contextmanager
def instrument(view):
    raw=view.venv.venv
    slot,=raw.slots
    trace=Trace(slot)
    world=raw.world
    episode=world.episodes[slot]
    submit=episode.submit
    def record(commands):
        trace.hashes['actions'].update(struct.pack('<qq',*map(int,commands.values())))
        trace.frames+=1
        return submit(commands)
    episode.submit=record
    try:
        if os.environ['DUAL_MODE']=='solo':
            yield trace
        else:
            from dual_reader import attach
            with attach(world,slot,trace,os.environ['DUAL_MODE']=='verify'):
                yield trace
    finally:
        trace.write()
