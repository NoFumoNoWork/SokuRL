"""Frozen packed target-card policy on the existing MATCH causal frame clock."""

import numpy as np
import torch

from soku_rl.env.encoding import AGENTS, decode_action, encode_action
from soku_rl.env.observation.shared_native import PUBLIC_FEATURES, SCHEMA, SharedFrame, decode_shared
from soku_rl.rl.card_hand_residual import confirmed_card_history
from soku_rl.rl.card_use_accounting import CardUseAccounting
from soku_rl.rl.danger_tokens import DangerBuilder, DangerLayout
from soku_rl.rl.factual_history_ppo import FactualHistoryRing
from soku_rl.rl.factual65_policy import Action65Controller
from soku_rl.rl.intent_commands import control_state
from soku_rl.rl.target_card_ppo import ACTION_COUNT, OBSERVATION_WIDTH, TargetCardPPO
from soku_rl.rl.target_card_view import (CardPreparation, ORDINARY_ACTIONS,
                                         PREPARE_CHOICES, _hand, cast_rejection)
from soku_rl.policy.action65 import INDEX
from soku_rl.policy.god.command_intents import SourceCommandCompiler
from soku_rl.play.factual_live import PausedFactualSession


class TargetCardLiveActor:
    def __init__(self, model, package, *, deterministic=True):
        if (not isinstance(model, TargetCardPPO) or model.observation_space.shape != (OBSERVATION_WIDTH,)
                or model.action_space.n != ACTION_COUNT or model.policy.oge is not None):
            raise ValueError('Exact OGE-free packed target-card checkpoint required')
        self.model, self.deterministic = model, deterministic
        self.builder = DangerBuilder(DangerLayout(0, combat_state=True, current_only=True))
        self.controller = Action65Controller(SourceCommandCompiler(package))
        self.ring = FactualHistoryRing()
        self.preparation = CardPreparation()
        self.segment = None
        self.reset()

    def reset(self):
        self.controller.reset(); self.builder.reset(); self.ring.clear()
        self.preparation = CardPreparation()
        shape = self.model.policy.lstm_hidden_state_shape
        self.lstm = tuple(torch.zeros(shape) for _ in range(2))
        self.frame = None; self.last_observation = None
        self.decisions = 0; self.first = True

    def advance(self, shared, *, segment, card_history, events=(), seat=0):
        native = decode_shared(shared, schema=SCHEMA)
        frame = int(native.world['frame'])
        if segment != self.segment:
            if frame != 0:
                raise RuntimeError('New match must begin at native frame zero')
            self.reset(); self.segment = segment
        if self.frame is not None and frame != self.frame + 1:
            raise RuntimeError('Frozen target-card policy cannot skip or repeat a native frame')
        self.frame = frame
        state = control_state(shared, segment)
        state['character'] = int(native.players[0]['char'])
        if state['character'] != 1:
            raise ValueError('This player controls Marisa')
        if frame:
            self.controller.observe(events, seat, state)
            self.preparation.observe(_hand(native.players[0]))
        self.ring.add(frame, [p[k] for p in native.players for k in ('x', 'y', 'act', 'act_block', 'frame')])
        decision = frame % 4 == 0
        action = None
        if decision:
            base = self.builder.build(shared[:PUBLIC_FEATURES], native, segment=segment,
                                      control=self.controller.context())
            self.last_observation = np.concatenate((base, self.ring.vector(), card_history))
            if self.last_observation.shape != (OBSERVATION_WIDTH,):
                raise RuntimeError('Packed target-card observation width mismatch')
            with torch.inference_mode():
                dist, self.lstm = self.model.policy.get_distribution(
                    torch.from_numpy(self.last_observation[None, :]).float(), self.lstm,
                    torch.tensor([float(self.first)]))
                action = int(dist.get_actions(deterministic=self.deterministic).item())
            self.first = False; self.decisions += 1
            choice, prepare = divmod(action, PREPARE_CHOICES)
            hand = _hand(native.players[0])
            if prepare:
                self.preparation.request(hand, prepare - 1)
            if choice >= ORDINARY_ACTIONS:
                slot = choice - ORDINARY_ACTIONS
                reason = cast_rejection(hand, slot)
                if reason is None and self.controller.attack_busy:
                    reason = 'executor_busy'
                choice = INDEX['use_card'] if reason is None else INDEX['5move']
            self.controller.select(choice, state)
        command = self.controller.tick(state)
        protected = self.controller.execution is not None and self.controller.active != INDEX['5move']
        if not protected and self.preparation.remaining:
            command = self.preparation.insert(command, frame=frame, decision_frame=decision,
                                              hitstop=int(native.players[0]['hitstop']))
        keys = decode_action(command).inputs
        return dict(keys=list(map(int, keys)), decision=decision, action=action,
                    frame=frame, segment=segment)


class PausedTargetCardSession(PausedFactualSession):
    def __init__(self, model, package, episode, learning, *, deterministic=True):
        from soku_rl.env.observation_history import ObservationHistory
        from soku_rl.env.wrappers.learning import LearningEpisode
        self.actor = TargetCardLiveActor(model, package, deterministic=deterministic)
        self.history = ObservationHistory(episode, ('player_0', 'player_1'))
        self.learning = LearningEpisode(learning)
        self.episode = episode; self.reader = None; self.bridge = None
        self.segment = None; self.previous_command = None
        self.audit = []
        self.cards = None

    def frame(self, frame, segment):
        state = self.bridge.snapshot()
        if state.run_state_name != 'PAUSED' or state.game_frame != frame or state.latest.segmentId != segment:
            raise RuntimeError('Worker/host frame boundary mismatch')
        step = self.reader.read(state.latest, self.bridge, known_dropped=0)
        changed = segment != self.segment
        if changed:
            if frame != 0:
                raise RuntimeError('Refusing cold memory in the middle of a game')
            self.history.reset(frame, step.observations)
            for agent in AGENTS:
                self.learning.reset_agent(agent, self.history.observations()[agent])
            # MATCH starts its first segment at zero; the training ledger uses
            # positive match-local IDs. This translation is internal to the
            # ledger, never sent back to the native controller or Bridge.
            self.cards = CardUseAccounting(self.seat, segment + 1)
            self.segment = segment
        else:
            self.history.append(frame, step.observations)
            self.learning.record_command(AGENTS[self.seat], self.previous_command)
        agent = AGENTS[self.seat]
        public = self.learning.observation(agent, self.history.observations()[agent], frame)
        sources = step.diagnostics['shared_native_context']
        # The reader already returns a sanitized, global-seat observation for
        # slot zero. SharedFrame decoding is only for the seat-relative actor.
        native_global = sources[0]
        events = step.diagnostics['native_combat_events']
        accounting_events = [dict(event, segment=segment + 1) for event in events]
        self.cards.observe(frame, native_global.players, accounting_events, complete=True)
        if not self.cards.available[self.seat]:
            raise RuntimeError('Confirmed card history is incomplete')
        used = confirmed_card_history(self.cards.records, seat=self.seat, frames=[frame])[0]
        shared = SharedFrame(public, sources[self.seat])
        reply = self.actor.advance(shared, segment=segment, card_history=used,
                                   events=events, seat=self.seat)
        if reply['decision'] and len(self.audit) < 512:
            self.audit.append((segment, frame, reply['action'], self.actor.last_observation.copy()))
        self.previous_command = encode_action(tuple(reply['keys']))
        return reply
