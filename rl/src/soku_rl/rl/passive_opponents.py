"""Attack-poor retreat opponents with source-backed God-AI guard/graze helpers."""
from collections import Counter
from functools import lru_cache
import hashlib
from pathlib import Path

from soku_rl.policy.god.package import ScriptPackage
from soku_rl.rl.cross_teaching import OriginalGodPolicy
from soku_rl.rl.style_opponents import StyleActor


PASSIVE_PROFILES = {
    'evasive_keepaway': 'Retreat, source-backed guard/graze, zero attack keys',
    'evasive_peck': 'Same defense with isolated rare B inputs, no follow-up',
    'responsive_keepaway': 'Retreat until hit; defend until hit or crushed; guard incoming shots and probe idle opponents',
}
SOURCES = {
    '01_marisa_main.ai':'10f53fa1d1c53fc731d4d4862117617d0162c15d6986442dc7f13bea8bad27ae',
    'def_clc.lua':'732029a309f5b348ef04228f3f19f48c8dac4b47e2f4b5a6c7cbfd9b2ad3fc76',
    'function_command.txt':'e4f0ed14af9a3b49c78a02a2a1b65852590503336835f9c6d20afee18a87dd8b',
}
LEGACY_FILES = frozenset(('evasive_keepaway.ai','evasive_peck.ai','passive_common.lua'))
RESPONSIVE_FILES = frozenset(('responsive_keepaway.ai','responsive_common.lua'))


@lru_cache(maxsize=2)
def passive_package(responsive=False):
    root = Path(__file__).resolve().parents[4]
    original = root/'third_party/th123_ai/package/th123ai/script'
    assets = {name:(original/name).read_bytes() for name in SOURCES}
    for name, expected in SOURCES.items():
        if hashlib.sha256(assets[name]).hexdigest()!=expected:
            raise ValueError('Reviewed defensive source identity changed: '+name)
    package = ScriptPackage(root/'rl/config/opponents/passive',
                            root/'third_party/th123_ai/source/th123_ai/api.ai')
    # Additional profiles cannot change the archived package identity.
    selected = RESPONSIVE_FILES if responsive else LEGACY_FILES
    package.files = {name:data for name,data in package.files.items() if name in selected}
    if set(package.files) != selected:
        raise ValueError('Passive package is missing selected profile files')
    package.aliases = {alias:name for alias,name in package.aliases.items() if name in selected}
    # Reviewed defensive helpers are composed in memory only.
    injected = {name:assets[name] for name in ('def_clc.lua','function_command.txt')}
    body = b'\n'.join(assets['01_marisa_main.ai'].splitlines()[1439:1515])
    if not body.startswith(b'\telseif dis<=500') or not body.rstrip().endswith(b'key_on(back);'):
        raise ValueError('Original defensive-branch boundary mismatch')
    body = body.replace(b'\telseif',b'\tif',1)
    injected['god_guard_fragment.lua'] = (b'function passive_source_guard()\n'+body+
        b'\n else return false end\n return true\nend\n')
    for name, data in injected.items():
        if name in package.files: raise ValueError('Passive package shadows original helper')
        package.files[name] = data
        package.aliases[name.encode()] = name
    digest = hashlib.sha256(package.api)
    for name,data in sorted(package.files.items()):
        digest.update(name.encode()+b'\0'+data)
    package.original_fingerprint = package.fingerprint = digest.hexdigest()
    package.defensive_sources = dict(SOURCES)
    package.guard_lines = [1440,1515]
    return package


class PassiveOpponent(OriginalGodPolicy):
    character = 1

    def __init__(self,profile):
        if profile not in PASSIVE_PROFILES: raise ValueError('Unknown passive profile: '+str(profile))
        self.profile = profile
        super().__init__(passive_package(profile=='responsive_keepaway'),profile+'.ai')
        self.name = 'passive:'+profile

    def spawn(self,seed):
        return PassiveActor(self.policy,seed,self.profile)

    def identity(self):
        return dict(name=self.name,profile=self.profile,character=1,
            script=self.profile+'.ai',fingerprint=self.fingerprint,
            package_fingerprint=self.policy.package.fingerprint,
            sources=SOURCES,guard_source_lines=[1440,1515],decision_frames=1,
            key_delay=0,data_delay=0,attack={'evasive_keepaway':'disabled',
                'evasive_peck':'rare isolated B',
                'responsive_keepaway':'HP-gated ranged B and close A probes'}[self.profile],
            role='opponent control only; no student training or BC labels')


class PassiveActor(StyleActor):
    def __init__(self,policy,seed,profile):
        super().__init__(policy,seed,profile)
        self.distances = Counter()
        self.distance_sum = 0.
        self.native_actions = Counter()
        self.native_graze_frames = 0
        self.attack_presses = 0
        self.previous_attack = False

    def act(self,observation):
        command = super().act(observation)
        native = self.actor.api.observation
        own,enemy = native.players
        distance = abs(own['x']-enemy['x'])
        self.distance_sum += distance
        self.distances['close' if distance<180 else 'mid' if distance<500 else 'far'] += 1
        self.native_actions[str(own['act'])] += 1
        self.native_graze_frames += int(bool(int(own['fflags']) & 1024))
        from soku_rl.env.encoding import decode_action
        attacking = any(decode_action(command.command).inputs[2:5])
        self.attack_presses += int(attacking and not self.previous_attack)
        self.previous_attack = attacking
        return command

    def report(self):
        result = super().report()
        g = self.actor.lua.globals()
        result.update(mode=g[b'passive_mode'].decode(),
            mean_distance=self.distance_sum/self.frames if self.frames else None,
            distance_bands=dict(self.distances),native_actions=dict(self.native_actions),
            native_graze_frames=self.native_graze_frames,attack_presses=self.attack_presses)
        for key in ('escape_attempts','escape_failures','escape_successes','guard_failures',
                    'mode_switches','source_guards','graze_requests'):
            result[key] = int(g[('passive_'+key).encode()])
        for key in ('shot_attempts','melee_attempts','low_hp_guard_choices','quiet_resets',
                    'crush_entries','crush_escape_attempts'):
            result[key] = int(g[('passive_'+key).encode()] or 0)
        return result
