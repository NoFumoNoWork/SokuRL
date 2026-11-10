"""Frozen current-1547 inference on the same causal clock as student PPO.

Every real frame reaches the factual ring and command executor. Actor LSTM
advances exactly once per four frames, including forced input continuation.
"""
import numpy as np

from soku_rl.rl.factual_history_ppo import FactualHistoryPPO, FactualHistoryRing
from soku_rl.rl.action63 import Action63Controller
from soku_rl.rl.danger_tokens import DangerBuilder, DangerLayout
from soku_rl.rl.intent_commands import control_state
from soku_rl.policy.god.command_intents import SourceCommandCompiler
from soku_rl.env.observation.shared_native import PUBLIC_FEATURES, decode_shared, SCHEMA
from soku_rl.env.encoding import decode_action


class FactualLiveActor:
    def __init__(self, model, package, *, deterministic=True):
        if (not isinstance(model,FactualHistoryPPO) or model.observation_space.shape!=(1547,)
                or model.action_space.n!=63):
            raise ValueError('Explicit current1547/63 recurrent PPO checkpoint required')
        self.model,self.deterministic=model,deterministic
        self.builder=DangerBuilder(DangerLayout(0,combat_state=True,current_only=True))
        self.controller=Action63Controller(SourceCommandCompiler(package))
        self.ring=FactualHistoryRing()
        self.segment=None
        self.reset()

    def reset(self):
        self.controller.reset();self.builder.reset();self.ring.clear()
        self.lstm=None;self.frame=None;self.last_observation=None
        self.decisions=0;self.first=True

    def advance(self,shared,*,segment,events=(),seat=0):
        native=decode_shared(shared,schema=SCHEMA)
        frame=int(native.world['frame'])
        if segment!=self.segment:
            if frame!=0:raise RuntimeError('New match must begin at real frame zero')
            self.reset();self.segment=segment
        if self.frame is not None and frame!=self.frame+1:
            raise RuntimeError('Frozen policy cannot skip or repeat a native frame')
        self.frame=frame
        state=control_state(shared,segment)
        state['character']=int(native.players[0]['char'])
        if state['character']!=1:raise ValueError('This player controls Marisa')
        if frame:self.controller.observe(events,seat,state)
        self.ring.add(frame,[p[k] for p in native.players for k in ('x','y','act','act_block','frame')])
        decision=frame%4==0
        action=None
        if decision:
            base=self.builder.build(shared[:PUBLIC_FEATURES],native,segment=segment,
                                    control=self.controller.context())
            self.last_observation=np.concatenate((base,self.ring.vector()))
            choice,self.lstm=self.model.predict(self.last_observation[None,:],state=self.lstm,
                episode_start=np.asarray([self.first]),deterministic=self.deterministic)
            self.first=False;action=int(choice[0]);self.decisions+=1
            self.controller.select(action,state)
        keys=decode_action(self.controller.tick(state)).inputs
        return dict(keys=list(map(int,keys)),decision=decision,action=action,
                    frame=frame,segment=segment)


class PausedFactualSession:
    def __init__(self,model,package,episode,learning,*,deterministic=True):
        from soku_rl.env.observation_history import ObservationHistory
        from soku_rl.env.wrappers.learning import LearningEpisode
        self.actor=FactualLiveActor(model,package,deterministic=deterministic)
        self.history=ObservationHistory(episode,('player_0','player_1'))
        self.learning=LearningEpisode(learning)
        self.episode=episode;self.reader=None;self.bridge=None
        self.segment=None;self.previous_command=None
        self.audit=[]

    def attach(self,pid,seat):
        if self.reader is not None or seat not in (0,1):raise ValueError('One explicit local seat per session')
        from game_runtime.observation import ObservationReader
        from sokurl_platform.bridge_shared import BridgeClient
        self.seat=seat;self.bridge=BridgeClient(pid)
        self.reader=ObservationReader(pid,self.episode.observation_mode,self.episode.visibility,
            self.episode.animation_object_slots,self.episode.max_frames,shared_teacher_context=True)

    def frame(self,frame,segment):
        from soku_rl.env.encoding import AGENTS,encode_action
        from soku_rl.env.observation.shared_native import SharedFrame
        state=self.bridge.snapshot()
        if (state.run_state_name!='PAUSED' or state.game_frame!=frame or state.latest.segmentId!=segment):
            raise RuntimeError('Worker/host frame boundary mismatch')
        step=self.reader.read(state.latest,self.bridge,known_dropped=0)
        changed=segment!=self.segment
        if changed:
            if frame!=0:raise RuntimeError('Refusing cold memory in the middle of a game')
            self.history.reset(frame,step.observations)
            for a in AGENTS:self.learning.reset_agent(a,self.history.observations()[a])
            self.segment=segment
        else:
            self.history.append(frame,step.observations)
            self.learning.record_command(AGENTS[self.seat],self.previous_command)
        agent=AGENTS[self.seat]
        public=self.learning.observation(agent,self.history.observations()[agent],frame)
        shared=SharedFrame(public,step.diagnostics['shared_native_context'][self.seat])
        reply=self.actor.advance(shared,segment=segment,
            events=step.diagnostics['native_combat_events'],seat=self.seat)
        if reply['decision'] and len(self.audit)<512:
            self.audit.append((segment,frame,reply['action'],self.actor.last_observation.copy()))
        self.previous_command=encode_action(tuple(reply['keys']))
        return reply

    def close(self):
        if self.reader:self.reader.close()
        if self.bridge:self.bridge.close()

    def settle(self,frame,segment):
        state=self.bridge.snapshot()
        if state.game_frame!=frame or state.latest.segmentId!=segment or state.run_state_name!='PAUSED':
            raise RuntimeError('Settle requires the last executed paused frame')
        if frame:
            if self.actor.frame!=frame-1:raise RuntimeError('Settle frame was already consumed or skipped')
            self.reader.read(state.latest,self.bridge,known_dropped=0)
        elif self.actor.frame is None:
            self.reader.read(state.latest,self.bridge,known_dropped=0)
        return dict(settled=True)
