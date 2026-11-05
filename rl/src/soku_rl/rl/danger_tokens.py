"""Versioned compact student tensor and 24 spatial danger tokens for SB3.

No native reading, input scheduling or teacher-only hidden state is introduced.
Old 39702 checkpoints are intentionally not accepted as this new schema.
"""
from dataclasses import dataclass,field

import numpy as np
import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from soku_rl.env.observation.danger_field import DangerConfig,ObservedMotion,attack_coverage
from soku_rl.env.observation.animation import frame_width,HISTORY_OFFSETS
from soku_rl.env.observation.shared_native import PUBLIC_FEATURES, _validate_alignment
from soku_rl.rl.combat_context import STATE_NAMES, combat_state_features
from soku_rl.rl.danger_contract import (SCHEMA, NUMERIC, CATEGORIES, ARRAYS,
                                        FIGHTER_WIDTH, SPECIAL_WIDTH, HISTORY_WIDTH)


@dataclass(frozen=True)
class DangerLayout:
    special_slots: int = 16
    config: DangerConfig = field(default_factory=DangerConfig)
    combat_state: bool = False
    current_only: bool = False

    def __post_init__(self):
        if type(self.combat_state) is not bool:raise ValueError('explicit combat-state opt-in required')
        if type(self.current_only) is not bool:raise ValueError('explicit current-only opt-in required')
        if self.current_only and (self.special_slots!=0 or not self.combat_state):
            raise ValueError('current-only requires zero object slots and explicit combat state')
        if type(self.special_slots) is not int or not (0 if self.current_only else 1)<=self.special_slots<=1024:raise ValueError('explicit special-object capacity')
        if self.config.rows%4 or self.config.columns%4:raise ValueError('4x4 spatial patches required')

    @property
    def map_width(self):return len(self.config.horizons)*self.config.rows*self.config.columns
    @property
    def context_width(self):return (8 if self.current_only else HISTORY_WIDTH)+2*FIGHTER_WIDTH+7+4+4+(len(STATE_NAMES) if self.combat_state else 0)
    @property
    def width(self):return self.context_width+2*self.special_slots*SPECIAL_WIDTH+self.map_width


def finite_float32(values):
    raw=np.asarray(values,dtype=np.float64)
    if not np.isfinite(raw).all():raise ValueError('non-finite compact value')
    encoded=raw.astype(np.float32)
    if not np.array_equal(encoded.astype(np.float64),raw):
        raise ValueError('compact scalar loses precision; flags require explicit bit encoding')
    return encoded


def fighter_vector(player):
    flags=[]
    for name in ('fflags','aflags'):
        value=player[name]
        if not float(value).is_integer() or not 0<=value<2**32:raise ValueError('uint32 flags required')
        flags.extend((int(value)>>bit)&1 for bit in range(32))
    arrays=[]
    for name,n in ARRAYS:
        if len(player[name])!=n:raise ValueError('resource array contract mismatch')
        arrays.extend(player[name])
    return finite_float32([*(player[n] for n in NUMERIC),*(player[n] for n in CATEGORIES),*flags,*arrays])


class DangerBuilder:
    """Same builder for student and demonstration. Ordinary keys are explicit.

    All unclassified objects retain a separate summary token, never silently
    discarded. Capacity overflow traps. Missing velocity uses a zero-motion
    projection with an explicit unknown counter/known flag, NOT known-static.
    """
    def __init__(self,layout=DangerLayout(),ordinary_keys=()):
        self.layout=layout;self.ordinary=set(tuple(k) for k in ordinary_keys);self.motion=ObservedMotion()

    def reset(self):self.motion.reset()

    def build(self,public,native,*,segment,control):
        public=np.asarray(public)
        if public.shape!=(PUBLIC_FEATURES,) or public.dtype!=np.float32 or not np.isfinite(public).all():
            raise ValueError('unchanged1832 public history source required')
        if len(native.players)!=2 or len(control)!=4:raise ValueError('two players and executor context required')
        _validate_alignment(public,native)
        frame=int(native.world['frame'])
        if native.world['frame']!=frame:raise ValueError('integer frame required')
        motion=self.motion.update(native.players,frame,segment)
        old=public[:8*frame_width(16,True)].reshape(8,-1)
        history=(finite_float32([p['dir'] for p in native.players]+old[-1,7:10].tolist()+old[-1,17:20].tolist())
                 if self.layout.current_only else
                 np.concatenate([np.concatenate((r[:20],r[180:185],r[185:189])) for r in old]+[public[-64:]]))
        own=native.players[0];boxes=[];velocities=[];special=[];unknown=0;total=0
        for seat,p in enumerate(native.players):
            if p['obj_n']!=len(p['objects']):raise ValueError('incomplete native object view')
            retained=[]
            for obj,(velocity,known) in zip(p['objects'],motion[seat]):
                geometry=obj['attackarea']
                if obj['attackarea_n']!=len(geometry):raise ValueError('truncated attack geometry')
                if seat==1:
                    total+=len(geometry);unknown+=int(bool(geometry) and not known)
                    boxes.extend(geometry);velocities.extend([velocity]*len(geometry))
                if not self.layout.current_only and (int(p['char']),int(obj['act'])) not in self.ordinary:
                    retained.append(finite_float32((1,seat,obj['x'],obj['y'],*velocity.astype(np.float32),int(known),
                        obj['act'],obj['act_block'],obj['frame'],obj['hitstop'],len(geometry),
                        max((abs(b[2]-b[0]) for b in geometry),default=0),
                        max((abs(b[3]-b[1]) for b in geometry),default=0))))
            if len(retained)>self.layout.special_slots:raise RuntimeError('unclassified/special object capacity exceeded')
            special.extend(retained);special.extend([np.zeros(SPECIAL_WIDTH,np.float32)]*(self.layout.special_slots-len(retained)))
        coverage=getattr(native,'coverage',None)
        use_native=(coverage is not None and self.layout.config==DangerConfig()
                    and coverage['frame']==frame and coverage['segment']==segment)
        if use_native:
            risk=np.asarray(coverage['values'],np.float32)
            if risk.shape!=(3,16,24) or not np.isfinite(risk).all() or (risk<0).any() or (risk>1).any():
                raise ValueError('invalid native danger-map metadata')
            import os
            if os.environ.get('SOKURL_COMPACT_VERIFY')=='1':
                reference=attack_coverage(boxes,velocities,origin=(own['x'],own['y']),facing=int(own['dir']),config=self.layout.config)
                if not np.allclose(risk,reference,atol=2e-6,rtol=0):
                    raise RuntimeError('native/reference danger map mismatch')
        else:
            risk=attack_coverage(boxes,velocities,origin=(own['x'],own['y']),facing=int(own['dir']),config=self.layout.config)
        world=finite_float32([native.world[n] for n in ('frame','battle_time','weather','weather2','weather_time','stage_number','bgm_number')])
        status=finite_float32((total,unknown,len(native.players[0]['objects']),len(native.players[1]['objects'])))
        control=np.asarray(control,np.float32)
        if not np.isfinite(control).all():raise ValueError('non-finite executor context')
        context=np.concatenate((history,*[fighter_vector(p) for p in native.players],world,control,status))
        if self.layout.combat_state:
            context=np.concatenate((context,combat_state_features(native.players,control)))
        out=np.concatenate((context,np.asarray(special).reshape(-1),risk.reshape(-1))).astype(np.float32)
        if out.shape!=(self.layout.width,) or not np.isfinite(out).all():raise ValueError('compact schema assembly error')
        return out


class DangerTokenFeatures(BaseFeaturesExtractor):
    """4x4 patches span all time channels; no map CNN or single map summary."""
    def __init__(self,observation_space,special_slots=16,width=64,heads=4,features_dim=128,danger=None,combat_state=False,current_only=False):
        self.layout=DangerLayout(special_slots,DangerConfig(**danger) if danger is not None else DangerConfig(),combat_state,current_only)
        if observation_space.shape!=(self.layout.width,) or width%heads:raise ValueError('explicit danger-token checkpoint contract')
        super().__init__(observation_space,features_dim)
        self.context=nn.Sequential(nn.Linear(self.layout.context_width,width),nn.LayerNorm(width),nn.GELU())
        self.fighter=nn.Linear(FIGHTER_WIDTH,width)
        self.special=nn.Linear(SPECIAL_WIDTH,width)
        channels=len(self.layout.config.horizons)
        self.patch_count=(self.layout.config.rows//4)*(self.layout.config.columns//4)
        self.patch=nn.Linear(channels*4*4,width)
        self.positions=nn.Parameter(torch.zeros(self.patch_count,width));nn.init.normal_(self.positions,std=.02)
        self.roles=nn.Embedding(5,width)
        layer=nn.TransformerEncoderLayer(width,heads,width*2,dropout=0.,activation='gelu',batch_first=True,norm_first=True)
        self.spatial=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.output=nn.Sequential(nn.Linear(width,features_dim),nn.Tanh())
        scale=np.ones(self.layout.context_width,np.float32)
        start=8 if current_only else HISTORY_WIDTH
        for seat in (0,1):
            at=start+seat*FIGHTER_WIDTH
            scale[at:at+len(NUMERIC)]=np.asarray([1280,1280,20,20,10000,5000,5000,120,60,60,100,20,10000,100,1,1,1,1,2,64])
            scale[at+len(NUMERIC):at+len(NUMERIC)+len(CATEGORIES)]=[19,2048,256,7200]
        if current_only:
            scale[:8]=[1,1,256,256,7200,256,256,7200]
            world=start+2*FIGHTER_WIDTH
            scale[world:world+7]=[7200,7200,20,20,1000,20,20]
            scale[world+11:world+15]=[1024,128,128,128]
        self.register_buffer('context_scale',torch.from_numpy(scale),persistent=False)
        self.register_buffer('special_scale',torch.tensor([1,1,1280,1280,20,20,1,2048,256,7200,60,16,1280,1280]),persistent=False)

    def forward(self,observations):
        if observations.shape[-1]!=self.layout.width:raise ValueError('danger-token input width mismatch')
        n=len(observations);a=self.layout.context_width;b=a+2*self.layout.special_slots*SPECIAL_WIDTH
        context=self.context(observations[:,:a]/self.context_scale)[:,None]+self.roles.weight[0]
        start=8 if self.layout.current_only else HISTORY_WIDTH
        fighter=observations[:,start:start+2*FIGHTER_WIDTH].reshape(n,2,FIGHTER_WIDTH)
        fighter_scale=self.context_scale[start:start+2*FIGHTER_WIDTH].reshape(2,FIGHTER_WIDTH)
        fighter=self.fighter(fighter/fighter_scale)+self.roles.weight[3:5]
        special=observations[:,a:b].reshape(n,2*self.layout.special_slots,SPECIAL_WIDTH)
        config=self.layout.config
        risk=observations[:,b:].reshape(n,len(config.horizons),config.rows,config.columns)
        patches=risk.unfold(2,4,4).unfold(3,4,4).permute(0,2,3,1,4,5).reshape(n,self.patch_count,-1)
        tokens=torch.cat((context,fighter,self.special(special/self.special_scale)+self.roles.weight[1],
                          self.patch(patches)+self.positions+self.roles.weight[2]),dim=1)
        mask=torch.cat((torch.zeros(n,3,device=observations.device,dtype=torch.bool),special[:,:,0]==0,
                        torch.zeros(n,self.patch_count,device=observations.device,dtype=torch.bool)),dim=1)
        return self.output(self.spatial(tokens,src_key_padding_mask=mask)[:,0])
