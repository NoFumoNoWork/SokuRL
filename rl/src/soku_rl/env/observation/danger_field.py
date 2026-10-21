"""Past-only rectangular attack-coverage features, not a damage probability.

Inspired by LunAI's PCCM separation of current and projected coverage. This is
an independent rectangle implementation, with no STG wall/upper-field costs.
Inputs are already decoded world-coordinate boxes from Platform's public API.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DangerConfig:
    rows: int = 16
    columns: int = 24
    horizons: tuple = (0, 4, 8)
    x_extent: tuple = (-640., 640.)
    y_extent: tuple = (-240., 720.)
    halo: float = 24.
    swept: bool = True

    def __post_init__(self):
        for name in ('horizons','x_extent','y_extent'):
            object.__setattr__(self,name,tuple(getattr(self,name)))
        if (type(self.rows) is not int or type(self.columns) is not int
                or min(self.rows,self.columns)<1 or not self.horizons or self.horizons[0]!=0
                or any(type(t) is not int or t<0 for t in self.horizons)
                or tuple(sorted(set(self.horizons)))!=self.horizons
                or not np.isfinite((*self.x_extent,*self.y_extent,self.halo)).all()
                or self.x_extent[0]>=self.x_extent[1] or self.y_extent[0]>=self.y_extent[1]
                or self.halo<=0 or type(self.swept) is not bool):
            raise ValueError('bounded ordered danger-field configuration required')


def attack_coverage(boxes, velocities, *, origin, facing, config=DangerConfig()):
    """World AABBs and world-units/native-frame velocities -> fixed cost maps.

    Each positive-horizon channel covers the intervening swept AABB when enabled.
    Diagonal sweeps overestimate the corridor. Max aggregation is a risk score,
    not independent event probabilities. Boxes smaller than a cell are retained.
    """
    boxes=np.asarray(boxes,dtype=np.float64).reshape(-1,4)
    velocities=np.asarray(velocities,dtype=np.float64).reshape(-1,2)
    if len(boxes)!=len(velocities) or facing not in (-1,1):raise ValueError('aligned boxes/velocities required')
    if not np.isfinite(boxes).all() or not np.isfinite(velocities).all() or not np.isfinite(origin).all():
        raise ValueError('non-finite coverage geometry')
    x0=np.minimum(boxes[:,0],boxes[:,2])-origin[0];x1=np.maximum(boxes[:,0],boxes[:,2])-origin[0]
    y0=np.minimum(boxes[:,1],boxes[:,3])-origin[1];y1=np.maximum(boxes[:,1],boxes[:,3])-origin[1]
    if facing==-1:x0,x1=-x1,-x0
    vx=velocities[:,0]*facing;vy=velocities[:,1]
    xe=np.linspace(*config.x_extent,config.columns+1);ye=np.linspace(*config.y_extent,config.rows+1)
    xx,yy=np.meshgrid((xe[:-1]+xe[1:])/2,(ye[:-1]+ye[1:])/2)
    halfx=(xe[1]-xe[0])/2;halfy=(ye[1]-ye[0])/2
    maps=np.zeros((len(config.horizons),config.rows,config.columns),np.float32)
    for c,t in enumerate(config.horizons):
        previous=config.horizons[max(0,c-1)] if config.swept else t
        for start in range(0,len(boxes),128):
            sl=slice(start,start+128)
            left=np.minimum(x0[sl]+vx[sl]*t,x0[sl]+vx[sl]*previous)
            right=np.maximum(x1[sl]+vx[sl]*t,x1[sl]+vx[sl]*previous)
            bottom=np.minimum(y0[sl]+vy[sl]*t,y0[sl]+vy[sl]*previous)
            top=np.maximum(y1[sl]+vy[sl]*t,y1[sl]+vy[sl]*previous)
            dx=np.maximum(np.maximum(left[:,None,None]-(xx+halfx),(xx-halfx)-right[:,None,None]),0.)
            dy=np.maximum(np.maximum(bottom[:,None,None]-(yy+halfy),(yy-halfy)-top[:,None,None]),0.)
            risk=np.maximum(0.,1.-np.hypot(dx,dy)/config.halo)
            maps[c]=np.maximum(maps[c],risk.max(axis=0))
    return maps


class ObservedMotion:
    """Per-lane past position differences; never equate native speedX to world vx.

    Existing native dictionaries expose addresses but not generation IDs. Address,
    action and nondecreasing age are a checked association heuristic, not proof
    against every possible allocator reuse. Unknown motion is reported explicitly.
    """
    def __init__(self):self.reset()

    def reset(self):self.previous={};self.frame=None;self.segment=None

    def update(self, players, frame, segment):
        if type(frame) is not int or frame<0:raise ValueError('native frame required')
        if segment!=self.segment or self.frame is None or frame<=self.frame:self.reset()
        dt=frame-self.frame if self.frame is not None else None
        result=[];following={}
        for seat,p in enumerate(players):
            rows=[]
            for obj in p['objects']:
                key=(seat,int(obj['address']));old=self.previous.get(key)
                position=np.asarray((obj['x'],obj['y']),np.float64)
                if not np.isfinite(position).all():raise ValueError('non-finite object position')
                known=bool(dt and old is not None and obj['act']==old['act'] and obj['frame']>=old['frame'])
                velocity=(position-old['position'])/dt if known else np.zeros(2)
                rows.append((velocity,known))
                if key in following:raise ValueError('duplicate object identity in current owner list')
                following[key]=dict(position=position,act=obj['act'],frame=obj['frame'])
            result.append(rows)
        self.previous=following;self.frame=frame;self.segment=segment
        return result
