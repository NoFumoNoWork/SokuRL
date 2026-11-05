"""Frozen, causal decision retrieval. No teacher execution or PPO updates."""
import numpy as np
import torch
from soku_rl.rl.danger_contract import NUMERIC, FIGHTER_WIDTH

OFFSETS = (-9, -6, -3, 0)
WEIGHTS = np.sqrt([.15, .20, .25, .40]).astype(np.float32)


def state_keys(observations):
    """Current public geometry and factual hints, not future outcome/legality."""
    x = np.asarray(observations, np.float32)
    if x.ndim != 2 or x.shape[1] != 1481 or not np.isfinite(x).all():
        raise ValueError('Finite1481 observation rows required')
    own, enemy = x[:, 8:8+FIGHTER_WIDTH], x[:, 8+FIGHTER_WIDTH:8+2*FIGHTER_WIDTH]
    def v(p, name): return p[:, NUMERIC.index(name)]
    face = x[:, 0]
    physical = np.stack(((v(enemy,'x')-v(own,'x'))*face/1280,
        (v(enemy,'y')-v(own,'y'))/1280, v(own,'xspeed')*face/20,
        v(own,'yspeed')/20, v(enemy,'xspeed')*face/20, v(enemy,'yspeed')/20,
        v(own,'y')/1280, v(enemy,'y')/1280, v(own,'hp')/10000,
        v(enemy,'hp')/10000, v(own,'rei')/5000, v(enemy,'rei')/5000,
        own[:,len(NUMERIC)+3]/60, enemy[:,len(NUMERIC)+3]/60,
        v(own,'hitstop')/60, v(enemy,'hitstop')/60), axis=1)
    flags = x[:, 307:329]
    if not np.isin(flags, (0,1)).all(): raise ValueError('Explicit combat flags required')
    # Exact current own action plus observed air/reaction/guard/hitstop hints.
    # This conditions retrieval only; it is not an engine legal-action mask.
    gate = np.column_stack((own[:,len(NUMERIC)+1], flags[:,[4,14,0,1,10,11,5]]))
    if not np.equal(gate,np.rint(gate)).all(): raise ValueError('Integral action/context required')
    return physical.astype(np.float32), gate.astype(np.int32)


def causal_keys(embeddings, observations, frames):
    """Only t-9,t-6,t-3,t; missing episode prefix has explicit presence bits."""
    z = np.asarray(embeddings,np.float32); frames = np.asarray(frames,np.int64)
    if z.shape != (len(observations),128): raise ValueError('Frozen128 embeddings required')
    if np.any(frames<0) or np.any(frames>=len(z)): raise ValueError('Out-of-episode frame')
    indices = frames[:,None]+np.array(OFFSETS)[None]
    present = indices>=0
    parts = z[np.maximum(indices,0)].copy()
    parts /= np.maximum(np.linalg.norm(parts,axis=2,keepdims=True),1e-8)
    parts *= present[:,:,None]*WEIGHTS[None,:,None]
    physical, gate = state_keys(observations[frames])
    keys = np.column_stack((parts.reshape(len(frames),512), .5*physical, .15*present))
    if not np.isfinite(keys).all(): raise ValueError('Nonfinite retrieval keys')
    return keys.astype(np.float32), gate


class DecisionIndex:
    def __init__(self, bank, device='cuda'):
        self.bank=bank; self.device=device
        self.keys=torch.as_tensor(bank['keys'],device=device)
        self.norm=(self.keys*self.keys).sum(1)
        self.gates=torch.as_tensor(bank['gates'],device=device)

    def query(self, keys, gates, *, excluded_games=None, k=8, candidates=64, recorded_groups=None):
        """Default search has no target/group/outcome input.

        Recorded-node replay may restrict its offline supervision stratum before
        diversity limits; this is not an online decision signal.
        """
        q=torch.as_tensor(keys,device=self.device); g=torch.as_tensor(gates,device=self.device)
        d=(q*q).sum(1,keepdim=True)+self.norm[None]-2*q@self.keys.T
        d=d.clamp_min(0)
        compatible=(g[:,None,:]==self.gates[None,:,:]).all(2)
        d.masked_fill_(~compatible,torch.inf)
        if recorded_groups is not None:
            groups=np.asarray(recorded_groups)
            if groups.shape!=(len(q),):raise ValueError('Aligned offline groups required')
            match=torch.as_tensor(self.bank['group'][None,:]==groups[:,None],device=self.device)
            d.masked_fill_(~match,torch.inf)
        if excluded_games is not None:
            ex=torch.as_tensor(excluded_games,device=self.device)
            games=torch.as_tensor(self.bank['game'],device=self.device)
            d.masked_fill_(ex[:,None]==games[None,:],torch.inf)
        val,idx=torch.topk(d,min(candidates,len(self.keys)),dim=1,largest=False)
        val,idx=val.sqrt().cpu().numpy(),idx.cpu().numpy()
        ids=np.full((len(q),k),-1,np.int64); dist=np.full((len(q),k),np.inf,np.float32)
        for row in range(len(q)):
            seen=set();games={};at=0
            for j,v in zip(idx[row],val[row]):
                if not np.isfinite(v): break
                game=int(self.bank['game'][j]); chain=(game,int(self.bank['seat'][j]),str(self.bank['chain'][j]))
                if chain in seen or games.get(game,0)>=2: continue
                seen.add(chain);games[game]=games.get(game,0)+1
                ids[row,at]=j;dist[row,at]=v;at+=1
                if at==k: break
        return ids,dist


def neighbor_distribution(bank, ids, distances):
    good=ids>=0; rows=np.maximum(ids,0)
    target=bank['targets'][rows].astype(np.float64)
    target/=np.maximum(target.sum(2,keepdims=True),1)
    weights=np.where(good,1/(.05+np.where(good,distances,0)),0.)
    mass=(weights[:,:,None]*target).sum(1)
    total=mass.sum(1,keepdims=True)
    return np.divide(mass,total,out=np.zeros_like(mass),where=total>0),good.any(1)
