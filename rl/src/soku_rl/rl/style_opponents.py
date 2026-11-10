"""Five opt-in Marisa strategies using the existing full-source Lua controller."""
from collections import Counter
from functools import lru_cache
from pathlib import Path

from soku_rl.policy.god.package import ScriptPackage
from soku_rl.rl.cross_teaching import OriginalGodPolicy,OriginalGodActor


PROFILES={
    'counter_guard':'Patient guard with counters after observed attacks or guard recovery',
    'spacing_shooter':'Maintain a spacing band, initiate projectiles and reposition',
    'feint':'Approach, stop/backstep, punish a response or commit after finite feints',
    'pressure':'Initiate close combat, branch on observed hit/guard motions, then reset',
    'air_ground':'Ground setup, air approach/attack and deliberate landing',
}


@lru_cache(maxsize=4)
def style_package(directory=None,api_source=None):
    root=Path(__file__).resolve().parents[4]
    folder=Path(directory) if directory else root/'rl/config/opponents/styles'
    api=Path(api_source) if api_source else root/'third_party/th123_ai/source/th123_ai/api.ai'
    return ScriptPackage(folder,api)


class StyleOpponent(OriginalGodPolicy):
    character=1
    def __init__(self,profile,*,package=None):
        if profile not in PROFILES:raise ValueError('Unknown style profile: '+str(profile))
        self.profile=profile
        super().__init__(style_package() if package is None else package,profile+'.ai')
        self.name='style:'+profile

    def spawn(self,seed):
        return StyleActor(self.policy,seed,self.profile)

    def identity(self):
        return dict(name=self.name,profile=self.profile,character=self.character,
                    script=self.profile+'.ai',fingerprint=self.fingerprint,
                    package_fingerprint=self.policy.package.fingerprint,
                    decision_frames=1,key_delay=0,data_delay=0,
                    role='opponent_control_only_not_teacher_labels')


class StyleActor(OriginalGodActor):
    def __init__(self,policy,seed,profile):
        super().__init__(policy,seed)
        self.profile,self.seed=profile,seed
        self.phase_frames=Counter();self.transitions=[];self.frames=0
        self.attack_key_frames=self.d_key_frames=0

    def act(self,observation):
        command=super().act(observation)
        from soku_rl.env.encoding import decode_action
        keys=decode_action(command.command).inputs
        values=self.actor.lua.globals()
        phase=values[b'style_phase'].decode('ascii')
        reason=values[b'style_reason'].decode('ascii')
        self.phase_frames[phase]+=1;self.frames+=1
        self.attack_key_frames+=int(any(keys[2:5]));self.d_key_frames+=int(bool(keys[5]))
        if not self.transitions or self.transitions[-1]['phase']!=phase:
            self.transitions.append(dict(frame=self.actor.last_frame,phase=phase,reason=reason))
        return command

    def report(self):
        return dict(profile=self.profile,seed=self.seed,frames=self.frames,
                    phase_frames=dict(self.phase_frames),transitions=list(self.transitions),
                    attack_key_frames=self.attack_key_frames,d_key_frames=self.d_key_frames,
                    key_delay=self.actor.api.delays[b'key_delay'],data_delay=self.actor.api.delays[b'data_delay'])
