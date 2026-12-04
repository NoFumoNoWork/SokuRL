"""4F high-level choices, 1F public command execution, separate checkpoint head."""
import copy
import numpy as np
import torch
from torch import nn
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from sokurl_platform.command_input import Keys

from soku_rl.env.encoding import encode_action
from soku_rl.env.observation.shared_native import decode_shared, SCHEMA
from soku_rl.env.v3c import CommandExecution
from soku_rl.policy.god.command_intents import intent_catalog, SourceCommandCompiler
from soku_rl.policy.god.source_adapter import SOURCES
from soku_rl.policy.god.scoped_state import API_SHA256
from soku_rl.rl.compact_shared import CompactLayout, CompactSharedFeatures
from soku_rl.rl.frame_decisions import FrameDecisionView, DurationRolloutBuffer


CONTRACT = 'source_command_intent_4f_v3'
CONTROL_WIDTH = 4


def command_contract(slots=64):
    return dict(schema=CONTRACT,decision_frames=4,slots=slots,catalog=list(intent_catalog()),
        helper_sha256=SOURCES['function_command.txt'],api_sha256=API_SHA256,
        nil_globals={'enemy_cahr':'original unassigned Lua nil; never enemy_char alias'},
        control_fields=['active_choice','remaining_frames','elapsed_frames','initial_facing'])


def control_state(observation, segment=0):
    current = decode_shared(observation, schema=SCHEMA)
    player = current.players[0]
    return dict(frame=int(current.world['frame']), facing=int(player['dir']),
        action=int(player['act']), hitstop=int(player['hitstop']),
        frame_flags=int(player['fflags']),airborne=bool(player['air']),segment=segment)


class IntentController:
    def __init__(self, compiler):
        self.compiler = compiler
        self.catalog = intent_catalog()
        self.reset()

    def reset(self):
        self.execution = None
        self.active = None
        self.facing = None
        self.elapsed = 0
        self.attempts = []
        self.teacher_plan_trusted = False

    def select(self, index, state):
        if type(index) is not int or not 0 <= index < len(self.catalog):
            raise ValueError('explicit high-level command index required')
        entry = self.catalog[index]
        if entry['kind'] == 'continue':
            return
        self.teacher_plan_trusted = False
        if self.execution:
            self.attempts[-1]['closed_by'] = 'RELEASE' if entry['kind']=='release' else 'REPLACED'
        self.execution = None
        self.active = None
        self.elapsed = 0
        if entry['kind'] == 'release':
            return
        program = ((Keys(entry['direction'],entry['buttons'],4 if entry['kind']=='movement' else 10000,1),)
                   if entry['kind'] in ('movement','hold') else self.compiler.program(entry))
        self.execution = CommandExecution(program, state, intent=entry['name'])
        self.active, self.facing = index, state['facing']
        self.attempts.append(dict(choice=index,command=entry['name'],frame=state['frame'],
                                  submitted_frames=0,accepted=False,closed_by=None))
        self.attempts[-1].update(native_action_accepted=False,acceptance=[])

    def tick(self, state):
        if not self.execution:
            return encode_action((0,)*8)
        if state['facing'] != self.facing:
            self.attempts[-1]['closed_by'] = 'FACING_CHANGED'
            self.execution = None; self.active = None
            return encode_action((0,)*8)
        action = self.execution.action(state['frame'], state)
        self.elapsed += 1
        self.attempts[-1]['submitted_frames'] += 1
        return action

    def observe(self, events, seat, state):
        if not self.execution:
            return
        self.execution.observe(events, seat, state)
        self.attempts[-1]['accepted'] = self.execution.accepted
        self.attempts[-1]['native_action_accepted']=self.execution.native_action_accepted
        self.attempts[-1]['acceptance']=list(self.execution.acceptance)
        if self.execution.done:
            self.attempts[-1]['closed_by'] = 'INTERRUPTED' if self.execution.interrupted else 'PROGRAM_END'
            self.execution = None; self.active = None

    def context(self):
        if not self.execution:
            return (0., 0., 0., 0.)
        player = self.execution.player
        remaining = player.remaining + sum(s.frames for s in player.queue if isinstance(s, Keys))
        return ((self.active+1)/len(self.catalog), remaining/64., self.elapsed/64., float(self.facing))


class CommandDecisionView(FrameDecisionView):
    """Only real 4F policy decisions enter PPO; executor ticks are not actions.

    CONTINUE and RELEASE are genuine selectable commands. Selecting a new move
    explicitly replaces an unfinished input program; completion is never assumed.
    A per-frame observer can collect teacher evidence without controlling inputs.
    """
    def __init__(self, venv, interface, package, slots=64, frames=4):
        super().__init__(venv, frames=frames, compact_slots=slots)
        self.interface = interface
        self.controllers = [IntentController(SourceCommandCompiler(package)) for _ in range(self.num_envs)]
        self.catalog = intent_catalog()
        self.action_space = spaces.Discrete(len(self.catalog))
        self.observation_space = spaces.Box(-np.inf, np.inf, (self.layout.width+CONTROL_WIDTH,), np.float32)
        self.current = None
        self.frame_observer = None
        self.terminal_context = {}
        self.last_raw_infos = None

    def reset(self):
        for controller in self.controllers:
            controller.reset()
        self.terminal_context = {}
        return super().reset()

    def _encode(self, observations):
        self.current = observations
        compact = self.layout.pack(observations)
        context = np.asarray([c.context() for c in self.controllers], np.float32)
        return np.concatenate((compact, context), axis=-1)

    def _terminal_observation(self, observation, lane):
        return np.concatenate((self.layout.pack(observation), self.terminal_context[lane]))

    def _start_decision(self, actions):
        for lane, action in enumerate(actions):
            segment = self.venv.reset_infos[lane].get('segment', 0)
            self.controllers[lane].select(int(action), control_state(self.current[lane], segment))

    def _native_actions(self, actions):
        self.last_primitive_actions = np.zeros(self.num_envs, dtype=np.int64)
        for lane in self.active_lanes:
            state = control_state(self.current[lane], self.venv.reset_infos[lane].get('segment', 0))
            self.last_primitive_actions[lane] = self.interface.action(self.controllers[lane].tick(state))
        return self.last_primitive_actions

    def _observe_native(self, observations, rewards, dones, infos):
        previous = self.current
        for lane in self.active_lanes:
            controller = self.controllers[lane]
            following = infos[lane]['terminal_observation'] if dones[lane] else observations[lane]
            state = control_state(following, infos[lane].get('segment',0))
            events = infos[lane].get('native_combat_events', ())
            controller.observe(events, infos[lane].get('learner_seat',0), state)
            if self.frame_observer:
                if hasattr(self, 'subframe'):
                    self.supervision_boundary = self.subframe >= self.frames or bool(dones[lane])
                self.frame_observer(lane, previous[lane], following, bool(dones[lane]), infos[lane])
            if dones[lane]:
                self.terminal_context[lane] = np.asarray(controller.context(), np.float32)
                controller.reset()
        self.current = observations
        self.last_raw_infos = infos


class IntentFeatures(CompactSharedFeatures):
    def __init__(self, observation_space, slots=64, **kwargs):
        layout = CompactLayout(slots)
        if observation_space.shape != (layout.width+CONTROL_WIDTH,):
            raise ValueError('explicit command-executor context required')
        super().__init__(spaces.Box(-np.inf,np.inf,(layout.width,),np.float32), slots=slots, **kwargs)
        self._observation_space = observation_space
        self.control = nn.Linear(CONTROL_WIDTH, self.features_dim)
        nn.init.zeros_(self.control.weight); nn.init.zeros_(self.control.bias)

    def forward(self, observations):
        return super().forward(observations[:, :-CONTROL_WIDTH]) + self.control(observations[:, -CONTROL_WIDTH:])


def migrate_intent_student(source, env, device='cpu'):
    """Preserve encoder/MLP/Critic, explicitly initialize a NEW command Actor head."""
    kwargs = copy.deepcopy(source.policy_kwargs)
    kwargs.pop('masked_actions', None)
    kwargs['features_extractor_class'] = IntentFeatures
    kwargs['features_extractor_kwargs'] = dict(kwargs['features_extractor_kwargs'], slots=env.layout.slots)
    target = PPO(ActorCriticPolicy, env, device=device, policy_kwargs=kwargs,
        learning_rate=source.learning_rate,n_steps=source.n_steps,batch_size=source.batch_size,
        n_epochs=source.n_epochs,gamma=source.gamma,gae_lambda=source.gae_lambda,
        clip_range=source.clip_range,clip_range_vf=source.clip_range_vf,
        normalize_advantage=source.normalize_advantage,ent_coef=source.ent_coef,
        vf_coef=source.vf_coef,max_grad_norm=source.max_grad_norm,target_kl=source.target_kl,
        seed=source.seed,rollout_buffer_class=DurationRolloutBuffer)
    if source.gamma!=1 or env.action_space.n!=len(intent_catalog()):
        raise ValueError('explicit gamma1/high-level command migration required')
    old=source.policy.state_dict();new=target.policy.state_dict()
    for name,value in old.items():
        if name.startswith('action_net.'):
            continue
        if name not in new or new[name].shape!=value.shape:
            raise ValueError('unmapped non-Actor parameter: '+name)
        new[name]=value.clone()
    target.policy.load_state_dict(new,strict=True)
    target.command_contract=command_contract(env.layout.slots)
    return target


def load_command_student(path,env=None,device='cpu'):
    model=PPO.load(path,env=env,device=device)
    layout=getattr(model.policy.features_extractor,'layout',None)
    if (not isinstance(model.policy.features_extractor,IntentFeatures) or layout is None
            or model.action_space.n!=len(intent_catalog())
            or getattr(model,'command_contract',None)!=command_contract(layout.slots)):
        raise ValueError('command vocabulary/timing/encoder/source contract mismatch')
    if env is not None and command_contract(env.layout.slots)!=model.command_contract:
        raise ValueError('command environment contract mismatch')
    return model


def teacher_choice(advice, teacher, controller):
    """Only source-backed selection starts are BC labels, not executor ticks."""
    from soku_rl.env.encoding import decode_action
    names={entry['name']:i for i,entry in enumerate(controller.catalog)}
    if controller.execution and controller.catalog[controller.active]['kind']=='source':
        return names['CONTINUE'],bool(controller.teacher_plan_trusted and advice.get('training_label') is not None),'VERIFIED_PLAN_CONTINUATION_NOT_NEW_SOURCE_CHOICE'
    valid=[entry for entry in advice.get('command_intents',()) if entry['valid']]
    unique={entry['choice'] for entry in valid}
    if len(unique)==1:
        return unique.pop(),True,'SOURCE_ENTRY_INTENT'
    if len(unique)>1:
        return names['RELEASE'],False,'AMBIGUOUS_SOURCE_CHOICES'
    if any(entry['helper'].startswith('lvr') or entry['helper'] in ('command','key_event2')
           for entry in advice.get('command_intents',())):
        return names['RELEASE'],False,'UNSUPPORTED_COMPOUND_INTENT'
    candidate=advice.get('training_label')
    if candidate is not None:
        keys=decode_action(teacher.interface.command(candidate)).inputs
        if not any(keys[2:5]) and not any(keys[6:]):
            facing=teacher.api.observation.players[0]['dir']
            from sokurl_platform.command_input import DIRECTIONS
            direction=next(d for d,pair in DIRECTIONS.items() if pair==(keys[0]*facing,keys[1]))
            return names[f'{direction}'+('D' if keys[5] else 'move')],True,'CURRENT_DIRECTION_INTENT_4F_DURATION_POLICY'
        if controller.execution and controller.catalog[controller.active]['kind'] in ('hold','source_hold'):
            entry=controller.catalog[controller.active]
            if entry['kind']=='source_hold':
                expected=controller.compiler.canonical_frames(entry,controller.facing)[-1]
                matched=controller.teacher_plan_trusted and keys==expected
                return names['CONTINUE'],bool(matched),'VERIFIED_SOURCE_HOLD_CONTINUATION'
            from sokurl_platform.command_input import DIRECTIONS
            x,y=DIRECTIONS[entry['direction']]
            expected=(x*controller.facing,y,*[int(b in entry['buttons']) for b in 'ABCDEF'])
            matched=keys==expected and controller.teacher_plan_trusted
            return names['CONTINUE'],bool(matched),'VERIFIED_HOLD_CONTINUATION' if matched else 'HOLD_INTENT_MISMATCH'
    return names['RELEASE'],False,'NO_TRUSTED_COMMAND_INTENT'
