"""BO3 learning integration over existing Platform capture and scheduling.

No native readers or score synthesis. One policy episode is one complete match;
native rounds preserve observations, LSTM history, hands and world continuity.
"""
from dataclasses import asdict, replace
import time

import numpy as np
from stable_baselines3.common.vec_env import VecEnv

from soku_rl.env.encoding import AGENTS, decode_action
from soku_rl.env.hisouten_env import Episode
from soku_rl.env.wrappers.learning import LearningEpisode
from soku_rl.pomg import Outcome
from .bo3_contract import BO3Config
from .bo3_native_adapter import NativeBO3Adapter
from .corner_break_task import CornerBreakTask
from .passive_corner_credit import PassiveCornerCredit, block_chip_hp
from .pressure_chain import PressureChain
from .bo3_result_reward import BO3ResultReward, BO3ResultRewardConfig
from .pressure_curriculum import spirit_potential
from .pressure_signed import signed_spirit
from .guard_spirit_credit import GuardSpiritCredit, GuardContactCredit, GuardCreditConfig, ThresholdGuardCredit

RESULT_REWARD = BO3ResultRewardConfig(-10000., 10000., -10000., 10000.)
LANES = (("MarisaGod", 0), ("MarisaGod", 1),
         ("MarisaPassive", 0), ("MarisaPassive", 1))


def _start_patch_overwritten(observed, *, frame, patched_frame, edge, expected_x, expected_facing):
    """Detect the native intro refill without treating ordinary HP gains as a reset."""
    return (int(observed.hp) == 10000 or
            (frame <= patched_frame+2 and edge and
             (float(observed.x) != expected_x or float(observed.y) != 0.
              or int(observed.facing) != expected_facing)))


def bo3_seeds(master, slot, ordinal, phase=0, *, paired=False):
    """Same world and opponent RNG for adjacent seats of a six-lane pair."""
    entropy = [master, slot // 2 if paired else slot, ordinal]
    if phase:
        entropy.append(phase)
    world, actor = np.random.SeedSequence(entropy).generate_state(2)
    return int(world % 0xFFFFFFFF), int(actor % 0xFFFFFFFF)


def match_inventory(players):
    """Existing public frame-zero inventory, absolute seat order."""
    if len(players) != 2:
        raise ValueError('Two cold-match player inventories required')
    result = []
    for player in players:
        cards, skills = tuple(player['cards']), tuple(player['skills'])
        if len(cards) != 10 or len(skills) != 16:
            raise ValueError('Native cards10/skills16 required')
        result.append(dict(character=int(player['char']), cards=cards, skills=skills))
    return result


def validate_new_match_inventory(players, cold):
    actual = match_inventory(players)
    if actual != cold:
        raise RuntimeError('New-match native hand/skill state differs from same-lane cold frame zero')
    return actual


class BO3FrameAccounting:
    def __init__(self, seat, round_limit=7200, *, allow_terminal_double_ko=False,
                 damage_goal_hp=None, spirit_cap_recovery_loss=False, wins_required=2,
                 opponent_spirit_coefficient=0., guard_spirit_credit=False,
                 guard_contact_credit=False, passive_corner_break_credit=False,
                 passive_no_chip_visible_hp=False, pressure_chain_credit=None):
        spirit_potential(800, opponent_spirit_coefficient, 800)
        self.seat = seat
        self.adapter = NativeBO3Adapter(seat, BO3Config(round_limit_frames=round_limit,
                                                        wins_required=wins_required,
                                                        allow_terminal_double_ko=allow_terminal_double_ko,
                                                        damage_goal_hp=damage_goal_hp,
                                                        spirit_cap_recovery_loss=spirit_cap_recovery_loss))
        self.results = BO3ResultReward(seat, RESULT_REWARD, wins_required=wins_required)
        self.net_hp = 0.
        self.total = 0.
        self.damage_dealt = self.damage_taken = 0
        self.round_reward = 0.
        self.round_net_hp = 0.
        self.round_rewards = []
        self.opponent_spirit_coefficient = opponent_spirit_coefficient
        self.opponent_spirit_potential = None
        self.opponent_spirit_initial = None
        self.opponent_spirit_total = 0.
        self.round_opponent_spirit_total = 0.
        local_credit = passive_corner_break_credit or passive_no_chip_visible_hp
        if sum(map(bool, (guard_spirit_credit, guard_contact_credit, local_credit or pressure_chain_credit))) > 1:
            raise ValueError('Choose one guard credit settlement rule')
        if pressure_chain_credit not in (None, 'passive', 'all'):
            raise ValueError('Unknown pressure chain scope')
        self.pressure_chain_credit = pressure_chain_credit
        self.passive_corner = (PressureChain(seat) if pressure_chain_credit else
                               PassiveCornerCredit(seat) if local_credit else None)
        self.passive_no_chip_visible_hp = passive_no_chip_visible_hp
        self.round_chip_hp = 0
        self.guard_credit = (ThresholdGuardCredit() if guard_contact_credit == 'threshold'
                             else GuardContactCredit(GuardCreditConfig()) if guard_contact_credit
                             else GuardSpiritCredit(GuardCreditConfig()) if guard_spirit_credit
                             else None)
        self.guard_credit_total = self.round_guard_credit_total = 0.

    def observe(self, status, raw, *, synthetic=False, spirit_cap_recovered=False,
                opponent_spirit_ready=False, combat_events=None, passive_control=False):
        book = self.adapter.accounting
        previous = book.last
        active = previous is not None and book.phase == 'battle' and book.pending is None
        step = self.adapter.observe(status, raw, synthetic_hp_zero=synthetic,
                                    spirit_cap_recovered=spirit_cap_recovered)
        hp = (int(raw.p1.hp), int(raw.p2.hp))
        # Signed HP includes genuine healing. Exclude the intervention, native
        # refill and the whole settled-round interval, not just negative deltas.
        net = 0.
        if active and not synthetic and 'round_started' not in step.events:
            delta = tuple(max(0, hp[i])-max(0, previous.hp[i]) for i in (0, 1))
            net = float(delta[self.seat]-delta[1-self.seat])
        result = self.results.step(step)
        pressure = 0.
        if self.opponent_spirit_coefficient and 'round_finished' in step.events:
            if self.opponent_spirit_potential is not None:
                pressure = -self.opponent_spirit_potential
            self.opponent_spirit_potential = None
        elif self.opponent_spirit_coefficient and opponent_spirit_ready and not synthetic:
            opponent = raw.p2 if self.seat == 0 else raw.p1
            current = spirit_potential(max(0, signed_spirit(opponent.spirit)),
                                       self.opponent_spirit_coefficient,
                                       int(opponent.maxSpirit))
            if self.opponent_spirit_potential is None and active:
                self.opponent_spirit_initial = current
                self.opponent_spirit_potential = current
            elif active and 'round_started' not in step.events:
                pressure = current - self.opponent_spirit_potential
                self.opponent_spirit_potential = current
        guard_credit = 0.
        guard_summary = None
        if self.guard_credit is not None and not synthetic and opponent_spirit_ready:
            if combat_events is None:
                raise RuntimeError('Guard credit requires the existing native combat event stream')
            opponent = raw.p2 if self.seat == 0 else raw.p1
            learner = raw.p1 if self.seat == 0 else raw.p2
            guard_args = dict(frame=int(raw.frameId)) if isinstance(self.guard_credit, GuardContactCredit) else {}
            guard_credit, guard_summary = self.guard_credit.step(
                spirit=max(0, signed_spirit(opponent.spirit)),
                maximum=int(opponent.maxSpirit), action=int(learner.actionId),
                opponent_action=int(opponent.actionId),
                events=combat_events, learner_seat=self.seat,
                terminal='round_finished' in step.events, **guard_args)
        corner = 0.
        chain_trace = None
        chip_hp = 0
        if (self.passive_corner is not None and active and not synthetic
                and 'round_started' not in step.events):
            enabled = passive_control or self.pressure_chain_credit == 'all'
            corner = self.passive_corner.observe(raw, combat_events, enabled)
            if self.pressure_chain_credit and enabled:
                chain_trace = self.passive_corner.trace
            if self.passive_no_chip_visible_hp and passive_control:
                chip_hp = block_chip_hp(combat_events, self.seat)
                self.round_chip_hp += chip_hp
        reward = (net - chip_hp)/RESULT_REWARD.scale_hp + result.reward + pressure + guard_credit + corner
        self.guard_credit_total += guard_credit
        self.round_guard_credit_total += guard_credit
        self.opponent_spirit_total += pressure
        self.round_opponent_spirit_total += pressure
        self.net_hp += net
        self.total += reward
        self.damage_dealt += step.damage_dealt
        self.damage_taken += step.damage_taken
        self.round_reward += reward
        self.round_net_hp += net
        if 'round_finished' in step.events:
            settled = self.adapter.accounting.rounds[-1]
            settled.update(reward=self.round_reward, signed_net_hp=self.round_net_hp,
                           match_terminal_reward=result.match_terminal_hp/RESULT_REWARD.scale_hp,
                           opponent_spirit_shaping=self.round_opponent_spirit_total,
                           guard_spirit_credit=self.round_guard_credit_total,
                           guard_spirit_audit=guard_summary)
            if self.passive_corner is not None:
                settled['passive_corner_credit'] = self.passive_corner.summary()
                self.passive_corner = type(self.passive_corner)(self.seat)
            if self.passive_no_chip_visible_hp:
                settled['passive_block_chip_hp'] = self.round_chip_hp
                settled['passive_block_chip_adjustment'] = -self.round_chip_hp / RESULT_REWARD.scale_hp
                self.round_chip_hp = 0
            self.round_rewards.append(self.round_reward)
            self.round_reward = self.round_net_hp = 0.
            self.round_opponent_spirit_total = 0.
            self.round_guard_credit_total = 0.
        if self.passive_corner is not None and 'round_started' in step.events:
            self.passive_corner.prime(raw)
        if step.terminated and not np.isclose(sum(self.round_rewards), self.total, rtol=0, atol=1e-9):
            raise RuntimeError('Settled round rewards do not sum to match reward')
        return step, reward, dict(signed_net_hp=net, opponent_spirit_shaping=pressure,
                                  opponent_spirit_shaping_total=self.opponent_spirit_total,
                                  guard_spirit_credit=guard_credit,
                                  guard_spirit_credit_total=self.guard_credit_total,
                                  opponent_spirit_initial=self.opponent_spirit_initial,
                                  **({'passive_corner_credit': corner} if self.passive_corner is not None else {}),
                                  **({'pressure_chain': chain_trace} if self.pressure_chain_credit else {}),
                                  **(dict(passive_block_chip_hp=chip_hp,
                                          passive_block_chip_adjustment=-chip_hp / RESULT_REWARD.scale_hp)
                                     if self.passive_no_chip_visible_hp else {}),
                                  **asdict(result))


def native_batch(round_limit, *, timeout=45., frame_hook=None, lanes=LANES, compact_observations=False,
                 allow_terminal_double_ko=False, damage_goal_hp=None, opponent_start_hp=10000,
                 opponent_start_edge=False, corner_opening_distance=0, wins_required=2,
                 opponent_start_spirit_cap=None, spirit_cap_recovery_loss=False,
                 opponent_spirit_coefficient=0., guard_spirit_credit=False,
                 guard_contact_credit=False, corner_break_task=False, passive_corner_break_credit=False,
                 passive_no_chip_visible_hp=False, pressure_chain_credit=None):
    """Construct an unlaunched local batch, reusing original native APIs.

    frame_hook(slot, raw, timestep, bo3step) receives observed frames only.
    It must not control inputs or provide PPO targets implicitly.
    """
    from game_runtime.batch import SokuGameBatch
    from sokurl_platform.human_session import HumanMatchClient
    from sokurl_platform.bridge_shared import calculate_state_hash
    from sokurl_platform.stepping import copy_state

    if type(opponent_start_hp) is not int or not 1 <= opponent_start_hp <= 10000:
        raise ValueError('Opponent start HP must be an integer in 1..10000')
    if corner_break_task:
        if (round_limit is not None or wins_required != 1 or opponent_start_hp != 10000
                or not opponent_start_edge or corner_opening_distance != 600
                or opponent_start_spirit_cap is not None or spirit_cap_recovery_loss
                or damage_goal_hp is not None or opponent_spirit_coefficient
                or guard_spirit_credit or guard_contact_credit or passive_corner_break_credit
                or passive_no_chip_visible_hp or pressure_chain_credit):
            raise ValueError('Corner break task requires its full-health opening and exclusive accounting')
    elif opponent_start_spirit_cap not in (None, 800):
        raise ValueError('This opt-in curriculum supports only the verified 800 spirit cap')
    if type(spirit_cap_recovery_loss) is not bool or (spirit_cap_recovery_loss and
                                                     opponent_start_spirit_cap != 800):
        raise ValueError('Cap recovery loss requires the 800-cap opening')
    spirit_potential(800, opponent_spirit_coefficient, 800)
    if opponent_spirit_coefficient and not spirit_cap_recovery_loss:
        raise ValueError('Opponent spirit shaping requires the bounded 800-cap opening')
    if type(opponent_start_edge) is not bool or (
            opponent_start_edge and opponent_start_hp == 10000 and not corner_break_task):
        raise ValueError('Edge placement requires explicitly reduced opponent HP')
    if (type(corner_opening_distance) is not int
            or corner_opening_distance not in (0, 600)
            or (corner_opening_distance and not opponent_start_edge)):
        raise ValueError('Corner opening distance requires a 600-unit edge scene')

    class Batch(SokuGameBatch):
        def __init__(self):
            super().__init__(timeout)
            self.compact_card_transport = compact_observations
            self.lifecycle = {}
            self.books = {}
            self.forfeits = []
            self.hp_patches = []
            self.hp_patched_round = {}
            self.hp_patch_receipts = {}
            self.passive_control = {}
            self.corner_break_task = corner_break_task
            self.corner_tasks = {}

        def _observe(self, slot, raw, dropped, *, snapshot_validated=False):
            pid = self.processes[slot].pid
            patched_at_start = False
            learner_repositioned = False
            if slot not in self.lifecycle:
                self.lifecycle[slot] = HumanMatchClient(pid)
            status = self.lifecycle[slot].snapshot()
            if status.cards_disabled:
                raise RuntimeError('BO3 card training requires native cards enabled')
            if int(raw.frameId) == 0:
                self.hp_patched_round.pop(slot, None)
                self.hp_patch_receipts.pop(slot, None)
                self.passive_control.pop(slot, None)
            if (opponent_start_hp != 10000 or corner_break_task) and status.phase == 'battle':
                round_id = int(raw.roundId)
                if self.hp_patched_round.get(slot) != round_id:
                    hp = (int(raw.p1.hp), int(raw.p2.hp))
                    if hp == (10000, 10000):
                        client = self.clients[slot]
                        before = client.snapshot()
                        if (before.run_state_name != 'PAUSED' or before.game_frame != int(raw.frameId)
                                or before.latest.stateHash != raw.stateHash):
                            raise RuntimeError('Start-HP patch requires the exact paused native frame')
                        seat = lanes[slot][1]
                        patched = copy_state(raw)
                        target = patched.p2 if seat == 0 else patched.p1
                        source = raw.p2 if seat == 0 else raw.p1
                        learner = patched.p1 if seat == 0 else patched.p2
                        learner_before_x = float(learner.x)
                        target.hp = opponent_start_hp
                        if opponent_start_spirit_cap is not None:
                            target.spirit = target.maxSpirit = opponent_start_spirit_cap
                        if opponent_start_edge:
                            target.x = 1240. if seat == 0 else 40.
                            target.y = target.speedX = target.speedY = 0.
                            target.facing = -1 if seat == 0 else 1
                        place_learner = bool(corner_opening_distance and
                                             (int(raw.frameId) != 0 or corner_break_task))
                        if place_learner:
                            learner.x = 640.
                            learner.y = learner.speedX = learner.speedY = 0.
                            learner.facing = 1 if seat == 0 else -1
                        sequence = client.apply_simple_state(patched)
                        ack = client.wait_for_ack(sequence, timeout=3.)
                        updated = ack.latest
                        if (ack.ack_seq != sequence or ack.result_name != 'COMPLETE'
                                or ack.game_frame != int(raw.frameId)
                                or updated.segmentId != raw.segmentId or updated.roundId != raw.roundId
                                or updated.stateHash != calculate_state_hash(updated)
                                or (int(updated.p1.hp), int(updated.p2.hp))
                                != ((10000, opponent_start_hp) if seat == 0 else (opponent_start_hp, 10000))
                                or (opponent_start_spirit_cap is not None and
                                    (int((updated.p2 if seat == 0 else updated.p1).spirit),
                                     int((updated.p2 if seat == 0 else updated.p1).maxSpirit))
                                    != (opponent_start_spirit_cap, opponent_start_spirit_cap))):
                            observed_target = updated.p2 if seat == 0 else updated.p1
                            raise RuntimeError(
                                'Native opponent start-HP patch failed verification: '
                                f'slot={slot} seat={seat} ack={ack.ack_seq}/{sequence} '
                                f'result={ack.result_name} frame={ack.game_frame}/{int(raw.frameId)} '
                                f'segment={updated.segmentId}/{raw.segmentId} '
                                f'round={updated.roundId}/{raw.roundId} '
                                f'hash_valid={updated.stateHash == calculate_state_hash(updated)} '
                                f'hp={(int(updated.p1.hp), int(updated.p2.hp))} '
                                f'expected_hp={((10000, opponent_start_hp) if seat == 0 else (opponent_start_hp, 10000))} '
                                f'spirit_cap={(int(observed_target.spirit), int(observed_target.maxSpirit))}')
                        placed = updated.p2 if seat == 0 else updated.p1
                        placed_learner = updated.p1 if seat == 0 else updated.p2
                        if opponent_start_edge and (float(placed.x) != float(target.x)
                                or float(placed.y) != 0. or float(placed.speedX) != 0.
                                or float(placed.speedY) != 0. or int(placed.facing) != int(target.facing)):
                            raise RuntimeError('Native board-edge placement failed verification')
                        if place_learner and (
                                float(placed_learner.x) != 640. or float(placed_learner.y) != 0.
                                or int(placed_learner.facing) != int(learner.facing)
                                or abs(float(placed_learner.x)-float(placed.x)) != 600.):
                            raise RuntimeError('Native opening separation failed verification')
                        self.hp_patched_round[slot] = round_id
                        patched_at_start = True
                        learner_repositioned = place_learner
                        receipt = dict(slot=slot, pid=pid, segment=int(raw.segmentId),
                                       round=round_id, frame=int(raw.frameId),
                                       seat=1-seat, before=10000, after=opponent_start_hp,
                                       before_x=float(source.x), after_x=float(placed.x),
                                       after_y=float(placed.y), facing=int(placed.facing),
                                       learner_before_x=learner_before_x,
                                       learner_after_x=float(placed_learner.x),
                                       opening_placed_frame=(int(raw.frameId) if place_learner
                                                             and not corner_break_task else None),
                                       opening_placement_frames=[int(raw.frameId)] if place_learner else [],
                                       opening_distance=corner_opening_distance,
                                       start_spirit_cap=1000 if corner_break_task else opponent_start_spirit_cap)
                        self.hp_patches.append(receipt)
                        self.hp_patch_receipts[slot] = receipt
                        raw = updated
                    elif min(hp) > 0:
                        raise RuntimeError('New round became active before opponent start HP was patched')
                else:
                    receipt = self.hp_patch_receipts[slot]
                    frame = int(raw.frameId)
                    if receipt['frame'] < frame:
                        seat = lanes[slot][1]
                        observed = raw.p2 if seat == 0 else raw.p1
                        own = raw.p1 if seat == 0 else raw.p2
                        expected_x = 1240. if seat == 0 else 40.
                        expected_facing = -1 if seat == 0 else 1
                        if (corner_opening_distance and receipt['opening_placed_frame'] is None
                                and frame >= receipt['frame']+61 and int(observed.hp) != 10000):
                            raise RuntimeError('Native intro did not reset before opening placement')
                        if corner_break_task:
                            # A full-health opener cannot use the reduced-HP refill sentinel.
                            # Place both fighters again on the established post-intro frame.
                            unstable = frame == receipt['frame'] + 61
                        else:
                            unstable = _start_patch_overwritten(
                                observed, frame=frame, patched_frame=receipt['frame'],
                                edge=opponent_start_edge, expected_x=expected_x,
                                expected_facing=expected_facing)
                        if unstable:
                            if (frame > receipt['frame']+120 or int(own.hp) != 10000
                                    or int(observed.hp) not in (opponent_start_hp, 10000)):
                                raise RuntimeError(
                                    'Opponent start state changed after native patch: '
                                    f'slot={slot} segment={int(raw.segmentId)} round={round_id} '
                                    f'frame={frame} patched_frame={receipt["frame"]} '
                                    f'own_hp={int(own.hp)} opponent_hp={int(observed.hp)} '
                                    f'opponent_x={float(observed.x)} opponent_y={float(observed.y)} '
                                    f'opponent_facing={int(observed.facing)}')
                            client = self.clients[slot]
                            before = client.snapshot()
                            if (before.run_state_name != 'PAUSED' or before.game_frame != frame
                                    or before.latest.stateHash != raw.stateHash):
                                raise RuntimeError('Start-state stabilization requires exact paused native frame')
                            patched = copy_state(raw)
                            target = patched.p2 if seat == 0 else patched.p1
                            learner = patched.p1 if seat == 0 else patched.p2
                            target.hp = opponent_start_hp
                            if opponent_start_spirit_cap is not None:
                                target.spirit = target.maxSpirit = opponent_start_spirit_cap
                            if opponent_start_edge:
                                target.x = expected_x
                                target.y = target.speedX = target.speedY = 0.
                                target.facing = expected_facing
                            # Reposition the learner only when the native round intro
                            # resets both fighters, never while it moves naturally.
                            place_learner = bool(corner_opening_distance and
                                                 int(observed.hp) == 10000)
                            if place_learner:
                                learner.x = 640.
                                learner.y = learner.speedX = learner.speedY = 0.
                                learner.facing = 1 if seat == 0 else -1
                            sequence = client.apply_simple_state(patched)
                            ack = client.wait_for_ack(sequence, timeout=3.)
                            updated = ack.latest
                            placed = updated.p2 if seat == 0 else updated.p1
                            placed_learner = updated.p1 if seat == 0 else updated.p2
                            if (ack.ack_seq != sequence or ack.result_name != 'COMPLETE'
                                    or ack.game_frame != frame
                                    or updated.segmentId != raw.segmentId or updated.roundId != raw.roundId
                                    or updated.stateHash != calculate_state_hash(updated)
                                    or int(placed.hp) != opponent_start_hp
                                    or (opponent_start_spirit_cap is not None and
                                        (int(placed.spirit), int(placed.maxSpirit)) !=
                                        (opponent_start_spirit_cap, opponent_start_spirit_cap))
                                    or (opponent_start_edge and
                                        (float(placed.x) != expected_x or float(placed.y) != 0.
                                         or int(placed.facing) != expected_facing))
                                    or (place_learner and
                                        (float(placed_learner.x) != 640.
                                         or abs(float(placed_learner.x)-float(placed.x)) != 600.))):
                                raise RuntimeError('Native start-state stabilization failed verification')
                            receipt.setdefault('reapplied_frames', []).append(frame)
                            if place_learner:
                                receipt['opening_placed_frame'] = frame
                                receipt['learner_after_x'] = float(placed_learner.x)
                                receipt['opening_placement_frames'].append(frame)
                                if corner_break_task:
                                    if (int(placed.spirit), int(placed.maxSpirit)) != (1000, 1000):
                                        raise RuntimeError('Corner task requires a full 1000/1000 spirit opener')
                                    receipt.update(ready_hp=int(placed.hp), ready_spirit=int(placed.spirit),
                                                   ready_max_spirit=int(placed.maxSpirit), ready_x=float(placed.x))
                                learner_repositioned = True
                            raw = updated
                            patched_at_start = True
                        if frame == receipt['frame']+2:
                            receipt['confirmed_frame'] = frame
                            receipt['confirmed_hp'] = int(
                                (raw.p2 if seat == 0 else raw.p1).hp)
                            receipt['confirmed_x'] = float(
                                (raw.p2 if seat == 0 else raw.p1).x)
                            receipt['confirmed_facing'] = int(
                                (raw.p2 if seat == 0 else raw.p1).facing)
                            if opponent_start_spirit_cap is not None:
                                receipt['confirmed_spirit_cap'] = int(
                                    (raw.p2 if seat == 0 else raw.p1).maxSpirit)
            result = super()._observe(slot, raw, dropped, snapshot_validated=snapshot_validated)
            if patched_at_start and opponent_start_edge:
                # ApplySimpleState publishes a new native snapshot at this paused
                # frame; the already captured render metadata still has the old
                # player position. Reproject only that public fighter from the
                # existing render and patched native position, then let the
                # ordinary public/native alignment gate verify the pair.
                from soku_rl.env.observation.animation import observe_animation
                reader = self.readers[slot]
                render = reader.image.read_state(int(raw.frameId), 10.)
                entities = list(render.players)
                indexes = (0, 1) if learner_repositioned else (1-lanes[slot][1],)
                for player_index in indexes:
                    actual = raw.p1 if player_index == 0 else raw.p2
                    entities[player_index] = replace(entities[player_index],
                        x=float(actual.x), y=float(actual.y), facing=int(actual.facing))
                render = replace(render, players=tuple(entities))
                result = replace(result, observations=observe_animation(
                    raw, render, reader.visibility, reader.animation_slots,
                    reader.horizon, include_objects=not reader.animation_players_only))
                reader.last_time_step = result
            if corner_break_task:
                return self._corner_task_step(slot, status, raw, result, frame_hook)
            if int(raw.frameId) == 0:
                self.books[slot] = BO3FrameAccounting(lanes[slot][1], round_limit,
                                                       wins_required=wins_required,
                                                       allow_terminal_double_ko=allow_terminal_double_ko,
                                                       damage_goal_hp=damage_goal_hp,
                                                       spirit_cap_recovery_loss=spirit_cap_recovery_loss,
                                                       opponent_spirit_coefficient=opponent_spirit_coefficient,
                                                       guard_spirit_credit=guard_spirit_credit,
                                                       guard_contact_credit=guard_contact_credit,
                                                       passive_corner_break_credit=passive_corner_break_credit,
                                                       passive_no_chip_visible_hp=passive_no_chip_visible_hp,
                                                       pressure_chain_credit=pressure_chain_credit)
            book = self.books[slot]
            receipt = self.hp_patch_receipts.get(slot)
            recovered = bool(spirit_cap_recovery_loss and receipt is not None and
                             int(raw.frameId) > receipt['frame']+120 and
                             int((raw.p2 if lanes[slot][1] == 0 else raw.p1).maxSpirit) >= 1000)
            pressure_ready = bool((opponent_spirit_coefficient or guard_spirit_credit or guard_contact_credit)
                                  and receipt is not None and
                                  receipt['opening_placed_frame'] is not None and
                                  int(raw.frameId) >= receipt['opening_placed_frame'])
            step, reward, parts = book.observe(status, raw, spirit_cap_recovered=recovered,
                                               opponent_spirit_ready=pressure_ready,
                                               passive_control=self.passive_control.get(
                                                   slot, lanes[slot][0] == 'MarisaPassive'),
                                               combat_events=result.diagnostics.get('native_combat_events'))
            if recovered and step.request_forfeit:
                receipt['spirit_cap_recovered_frame'] = int(raw.frameId)
            if step.truncated:
                raise RuntimeError('Native BO3 interrupted; no match loss may be inferred')
            # A dead fighter is not a terminal match. Only native two-win score
            # acknowledged by accounting produces the PPO terminal.
            outcome = (Outcome.P1_WIN if step.match_winner == 0 else Outcome.P2_WIN
                       ) if step.terminated else Outcome.ONGOING
            rewards = (reward, -reward) if book.seat == 0 else (-reward, reward)
            diagnostics = dict(result.diagnostics, bo3=asdict(step), bo3_reward=parts,
                bo3_rounds=list(book.adapter.accounting.rounds),
                signed_net_hp_total=book.net_hp, bo3_return=book.total,
                bo3_damage=dict(damage_dealt=book.damage_dealt, damage_taken=book.damage_taken))
            result = replace(result, outcome=outcome, rewards=rewards, diagnostics=diagnostics)
            if frame_hook:
                frame_hook(slot, raw, result, step)
            if step.request_forfeit:
                client = self.clients[slot]
                reason = book.adapter.accounting.pending['reason']
                loser = book.seat if reason in ('timeout', 'spirit_cap_recovered') else 1-book.seat
                ack = client.wait_for_ack(client.forfeit_round(loser), timeout=5.)
                if ack.result_name != 'COMPLETE' or ack.game_frame != int(raw.frameId):
                    raise RuntimeError('Native forfeit rejected or advanced unexpectedly')
                changed = client.snapshot().latest
                synthetic_step, synthetic_reward, _ = book.observe(
                    self.lifecycle[slot].snapshot(), changed, synthetic=True)
                if synthetic_reward != 0 or synthetic_step.terminated:
                    raise RuntimeError('Forfeit command fabricated reward/result before native settlement')
                self.forfeits.append(dict(slot=slot, match=int(raw.segmentId),
                    frame=int(raw.frameId), seat=loser, reason=reason, damage_reward=0.))
            return result

        def _corner_task_step(self, slot, status, raw, result, hook):
            seat = lanes[slot][1]
            frame = int(raw.frameId)
            if frame == 0:
                self.corner_tasks[slot] = CornerBreakTask(seat)
                self.books[slot] = NativeBO3Adapter(seat, BO3Config(round_limit_frames=None))
            adapter = self.books[slot]
            native_step = adapter.observe(status, raw)
            if native_step.truncated:
                raise RuntimeError('Native match interrupted during corner task')
            learner, opponent = (raw.p1, raw.p2) if seat == 0 else (raw.p2, raw.p1)
            task = self.corner_tasks[slot]
            receipt = self.hp_patch_receipts.get(slot)
            ready = receipt is not None and receipt['opening_placed_frame'] is not None
            if frame >= 61 and not ready:
                raise RuntimeError('Corner task opener not ready on post-intro frame')
            reward = task.observe(frame=frame, ready=ready, learner_hp=max(0, int(learner.hp)),
                                  opponent_hp=max(0, int(opponent.hp)),
                                  spirit=max(0, signed_spirit(opponent.spirit)),
                                  maximum=int(opponent.maxSpirit), opponent_action=int(opponent.actionId),
                                  events=result.diagnostics['native_combat_events'])
            summary = task.summary()
            # The native bout is reset directly at the task boundary; preserve real
            # HP and scores without forcing anyone to lose a round.
            step = replace(native_step, terminated=task.done, reason=task.reason,
                           events=native_step.events + (('corner_task_finished',) if task.done else ()))
            accounting = adapter.accounting
            diagnostics = dict(result.diagnostics, bo3=asdict(step), bo3_rounds=list(accounting.rounds),
                               bo3_return=summary['total_reward'], bo3_reward={'task_reward': reward},
                               signed_net_hp_total=accounting.round_damage_dealt-accounting.round_damage_taken,
                               bo3_damage=dict(damage_dealt=accounting.round_damage_dealt,
                                               damage_taken=accounting.round_damage_taken),
                               corner_break_task=summary)
            result = replace(result, outcome=Outcome.TASK_COMPLETE if task.done else Outcome.ONGOING,
                             rewards=(reward, -reward) if seat == 0 else (-reward, reward),
                             diagnostics=diagnostics)
            if hook:
                hook(slot, raw, result, step)
            return result

        def _close_slots(self, slots):
            for slot in slots:
                life = self.lifecycle.pop(slot, None)
                if life is not None:
                    life.close()
                self.hp_patched_round.pop(slot, None)
                self.hp_patch_receipts.pop(slot, None)
                self.corner_tasks.pop(slot, None)
            return super()._close_slots(slots)

    return Batch()


class BO3Episode(Episode):
    def _infos(self, time_step, outcome):
        result = super()._infos(time_step, outcome)
        for info in result.values():
            info.update({key: time_step.diagnostics[key] for key in (
                'bo3', 'bo3_reward', 'bo3_rounds', 'signed_net_hp_total', 'bo3_return', 'bo3_damage')})
            if 'corner_break_task' in time_step.diagnostics:
                info['corner_break_task'] = time_step.diagnostics['corner_break_task']
        return result


class BO3World:
    """Fixed slot identities and live games survive VecEnv lane retirement."""
    def __init__(self, batch, episode_config, interface, opponents, seed, quota,
                 *, on_frame=None, lanes=LANES, phase=0, game_offset=0, defer_animation_history=False,
                 matchups=None, world_seed_overrides=None, paired_seeds=False):
        lane_count = len(lanes)
        quotas = [quota]*lane_count if quota is None or type(quota) is int else list(quota)
        if lane_count not in (4, 6) or len(quotas) != lane_count or any(
                q is not None and (type(q) is not int or not 1 <= q <= 400) for q in quotas):
            raise ValueError('Four or six explicit per-lane quotas1..400 required')
        if any(role not in ('MarisaGod', 'MarisaPassive', 'MarisaGodToPassive', 'YoumuGod', 'CirnoGod')
                                  or seat not in (0,1) for role,seat in lanes):
            raise ValueError('Known role/seat bindings required')
        if paired_seeds and (lane_count != 6 or any(
                lanes[i][0] != lanes[i+1][0] or (lanes[i][1], lanes[i+1][1]) != (0, 1)
                for i in (0, 2, 4))):
            raise ValueError('Paired seeds require three adjacent two-seat role pairs')
        if episode_config.combat_reward is not None or interface.config.health_potential_scale:
            raise ValueError('BO3 accounting owns HP/result reward; duplicate shaping forbidden')
        self.batch, self.interface, self.seed, self.quota = batch, interface, seed, quota
        self.quotas, self.lanes = quotas, tuple(lanes)
        self.phase, self.game_offset = phase, game_offset
        self.episodes = {slot: BO3Episode(episode_config, defer_animation_history=defer_animation_history)
                         for slot in range(lane_count)}
        self.transforms = {slot: LearningEpisode(interface) for slot in range(lane_count)}
        self.opponents = opponents
        self.matchups = matchups
        self.world_seed_overrides = world_seed_overrides or {}
        self.paired_seeds = paired_seeds
        self.on_frame = on_frame
        self.actors, self.observations, self.infos, self.context = {}, {}, {}, {}
        self.counts = [0]*lane_count
        self.games, self.resets = [], []
        self.decisions = [0]*lane_count
        self.card_counts = {}
        self.cold_inventory = {}
        self.terminal_passive_control = {}

    def passive_controls_observation(self, slot, terminal=False):
        role = self.lanes[slot][0]
        if role != 'MarisaGodToPassive':
            return role == 'MarisaPassive'
        if terminal:
            return self.terminal_passive_control[slot]
        accounting = self.batch.books[slot].adapter.accounting
        return (accounting.phase == 'battle' and accounting.pending is None
                and accounting.round_damage_dealt > self.actors[slot].threshold)

    def reset_slots(self, slots):
        seeds = {}
        for slot in slots:
            quota = self.quotas[slot]
            if quota is not None and self.counts[slot] >= quota:
                raise RuntimeError('Refusing reset beyond completed match quota')
            world_seed, actor_seed = bo3_seeds(self.seed, slot, self.counts[slot],
                                               self.phase, paired=self.paired_seeds)
            original_world_seed = world_seed
            world_seed = self.world_seed_overrides.get((slot, self.counts[slot]), world_seed)
            role, seat = self.lanes[slot]
            self.context[slot] = dict(lane_id=slot, role=role, player=seat,
                match_ordinal=self.counts[slot], world_seed=world_seed, opponent_seed=actor_seed)
            if getattr(self, 'damage_goal_hp', None) is not None:
                self.context[slot]['damage_goal_hp'] = self.damage_goal_hp
            if getattr(self, 'opponent_start_hp', 10000) != 10000 or getattr(self.batch, 'corner_break_task', False):
                self.context[slot]['opponent_start_hp'] = self.opponent_start_hp
                if getattr(self, 'opponent_start_edge', False):
                    self.context[slot]['opponent_start_edge'] = True
                    self.context[slot]['corner_opening_distance'] = getattr(
                        self, 'corner_opening_distance', 0)
            self.context[slot]['phase'] = self.phase
            if world_seed != original_world_seed:
                self.context[slot]['original_world_seed'] = original_world_seed
            opponent = self.opponents[role]
            self.actors[slot] = (opponent.spawn_for_world(actor_seed, world_seed)
                                 if role == 'MarisaGodToPassive' else opponent.spawn(actor_seed))
            self.decisions[slot] = 0
            seeds[slot] = world_seed
        before = {s: self.batch.processes[s].pid for s in slots if s in self.batch.processes}
        start = time.perf_counter()
        states = (self.batch.reset_slots(seeds) if self.matchups is None else
                  self.batch.reset_matchups(seeds, {slot: self.matchups[slot] for slot in seeds}))
        elapsed = time.perf_counter()-start
        for slot in slots:
            players = states[slot].diagnostics['shared_native_context'][0].players
            if getattr(self, 'opponent_start_hp', 10000) != 10000 or getattr(self.batch, 'corner_break_task', False):
                self.context[slot]['native_pid'] = self.batch.processes[slot].pid
                self.context[slot]['native_segment'] = int(
                    self.batch.clients[slot].snapshot().latest.segmentId)
            if self.matchups is not None:
                expected = [self.matchups[slot][f'player_{seat}']['character'] for seat in range(2)]
                if [int(player['char']) for player in players] != expected:
                    raise RuntimeError(f"Actual characters differ from lane {slot}'s matchup")
                self.context[slot]['opponent_character'] = expected[1 - self.lanes[slot][1]]
            if slot not in self.cold_inventory:
                self.cold_inventory[slot] = match_inventory(players)
            inventory = validate_new_match_inventory(players, self.cold_inventory[slot])
            obs, infos = self.episodes[slot].reset(states[slot], seeds[slot])
            obs, infos = self.transforms[slot].reset(obs, infos)
            self.observations[slot], self.infos[slot] = obs, infos
            self.resets.append(dict(slot=slot, match_ordinal=self.counts[slot], seconds=elapsed,
                pid_before=before.get(slot), pid_after=self.batch.processes[slot].pid,
                same_pid=before.get(slot) == self.batch.processes[slot].pid if slot in before else None,
                inventory=inventory, inventory_matches_cold=True))

    def step(self, slots, actions):
        commands = {}
        previous = {}
        for index, slot in enumerate(slots):
            role, seat = getattr(self, 'lanes', LANES)[slot]
            previous[slot] = self.observations[slot]
            student = self.interface.command(int(actions[index]))
            actor = self.actors[slot]
            opponent_view = previous[slot][AGENTS[1-seat]]
            if role == 'MarisaGodToPassive':
                accounting = self.batch.books[slot].adapter.accounting
                if hasattr(self.batch, 'passive_control'):
                    self.batch.passive_control[slot] = self.passive_controls_observation(slot)
                teacher = actor.act_frame(opponent_view, len(accounting.rounds) + 1,
                                          accounting.phase == 'battle' and accounting.pending is None,
                                          accounting.round_damage_dealt).command
            else:
                teacher = actor.act(opponent_view).command
            commands[slot] = {AGENTS[seat]: student, AGENTS[1-seat]: teacher}
            self.episodes[slot].submit(commands[slot])
        # Consume the existing per-frame control queue exactly once; bypassing
        # inputs() leaves next_frame stale and rejects the second submit.
        states = self.batch.step({s: self.episodes[s].inputs() for s in slots})
        output = {}
        for slot in slots:
            result = self.episodes[slot].step(states[slot])
            result = self.transforms[slot].step(commands[slot], result)
            self.observations[slot], self.infos[slot] = result[0], result[4]
            if self.on_frame:
                self.on_frame(slot, previous[slot], result[0], commands[slot], states[slot])
            output[slot] = result
        return output


class RoleMatchGoal:
    """Count settled matches for one role and reserve its last in-flight matches."""

    def __init__(self, lanes, role, target):
        self.counted_slots = {slot for slot, (name, _) in enumerate(lanes) if name == role}
        if not self.counted_slots or type(target) is not int or target < 1:
            raise ValueError('A match goal requires a scheduled role and a positive target')
        self.target = target

    def reached(self, counts):
        return sum(counts[slot] for slot in self.counted_slots) >= self.target

    def admit(self, counts, in_flight, candidates):
        remaining = (self.target - sum(counts[slot] for slot in self.counted_slots)
                     - sum(slot in self.counted_slots for slot in in_flight))
        admitted = []
        for slot in candidates:
            if slot in self.counted_slots:
                if remaining <= 0:
                    continue
                remaining -= 1
            admitted.append(slot)
        return admitted


class BO3Vec(VecEnv):
    """Primitive1F learner view. Student macro decisions remain above this view."""
    def __init__(self, world, slots=(0, 1, 2, 3), *, restart_budget=None, role_goal=None,
                 coordinate_decision=None):
        self.world, self.slots = world, list(slots)
        self.restart_budget = restart_budget
        self.role_goal = role_goal
        self.coordinate_decision = coordinate_decision
        self._finished = set()
        self.render_mode = None
        self.pending = None
        self.retire = set()
        super().__init__(len(slots), world.interface.observation_space, world.interface.action_space)

    def stack(self):
        values = [self.world.observations[s][AGENTS[self.world.lanes[s][1]]] for s in self.slots]
        from soku_rl.env.observation.shared_native import SharedFrame
        return values if isinstance(values[0], SharedFrame) else np.stack(values)

    def update_reset_infos(self):
        self.reset_infos = [self.world.infos[s][AGENTS[self.world.lanes[s][1]]] for s in self.slots]

    def reset(self):
        self.world.reset_slots(self.slots)
        self.update_reset_infos()
        return self.stack()

    def step_async(self, actions):
        if self.pending is not None or self.retire:
            raise RuntimeError('Pending step or retired lanes require caller handling')
        if np.asarray(actions).shape != (self.num_envs,):
            raise ValueError('One primitive action per live lane required')
        self.pending = np.asarray(actions).copy()

    def step_wait(self):
        if self.pending is None:
            raise RuntimeError('step_async required')
        actions, self.pending = self.pending, None
        return self.step_active(actions, tuple(range(self.num_envs)), last=True)

    def step_active(self, actions, active, *, last):
        """Advance only unfinished slots. Restart once the decision batch is ready."""
        coordinator = self.coordinate_decision
        if coordinator is not None and (self.role_goal is not None or self.restart_budget is not None):
            raise ValueError('Decision coordinator owns restart decisions exclusively')
        if self.pending is not None or self.retire or not active or active != tuple(
                i for i, slot in enumerate(self.slots) if slot not in self._finished):
            raise RuntimeError('Expected all unfinished lanes in slot order')
        slots = [self.slots[i] for i in active]
        rows = self.world.step(slots, [actions[i] for i in active])
        rewards = np.zeros(self.num_envs, np.float32)
        dones = np.zeros(self.num_envs, bool)
        infos = [{} for _ in self.slots]
        for lane, slot in zip(active, slots, strict=True):
            obs, reward, term, trunc, details = rows[slot]
            seat = self.world.lanes[slot][1]
            info = dict(details[AGENTS[seat]], learner_seat=seat,
                        source_truncated=False, **{'TimeLimit.truncated': False})
            if trunc[AGENTS[seat]]:
                raise RuntimeError(
                    f"BO3 safety horizon reached without native match terminal: "
                    f"frame={info['frame']} context={self.world.context[slot]} settlement={info['bo3']}")
            done = bool(term[AGENTS[seat]])
            info['episode_id'] = info.pop('episode')
            if done:
                info['terminal_observation'] = obs[AGENTS[seat]].copy()
                info['episode'] = dict(r=info['bo3_return'], l=info['frame'])
                info['training_context'] = dict(self.world.context[slot])
                record = dict(index=self.world.game_offset+len(self.world.games)+1, lane_id=slot,
                    learner_seat=seat, role=self.world.lanes[slot][0], context=info['training_context'],
                    phase=self.world.phase,
                    frame=info['frame'], hp=info['hp'], outcome=info['outcome'],
                    scores=info['bo3']['scores'], rounds=info['bo3_rounds'],
                    episode=info['episode'], signed_net_hp=info['signed_net_hp_total'],
                    reward_parts=dict(info['bo3_damage']),
                    teacher_card_uses=None, student_card_uses=None,
                    card_use_status='pending_verified_counter', source_truncated=False)
                if 'corner_break_task' in info:
                    record['corner_break_task'] = info['corner_break_task']
                actor = self.world.actors[slot]
                if self.world.lanes[slot][0] == 'MarisaGodToPassive':
                    record['god_to_passive'] = actor.switch_audit()
                    self.world.terminal_passive_control[slot] = actor.rounds[-1].switch_frame is not None
                if hasattr(actor, 'audit'):
                    record['opponent_punish_audit'] = actor.audit()
                record.update(self.world.card_counts.get(slot, {}))
                if record['student_card_uses'] is None:
                    record['card_use_status'] = 'incomplete_evidence'
                elif record['teacher_card_uses'] is None:
                    record['card_use_status'] = 'student_confirmed_opponent_unavailable'
                else:
                    record['card_use_status'] = 'confirmed_lower_bound'
                self.world.games.append(record)
                self.world.counts[slot] += 1
                self._finished.add(slot)
            rewards[lane] = reward[AGENTS[seat]]
            dones[lane] = done
            infos[lane] = info
        if last or len(self._finished) == self.num_envs:
            self._finish_decision(coordinator)
        self.update_reset_infos()
        return self.stack(), rewards, dones, infos

    def _finish_decision(self, coordinator):
        finished = tuple(slot for slot in self.slots if slot in self._finished)
        self._finished.clear()
        reset = [s for s in finished if self.world.counts[s] != self.world.quotas[s]]
        self.retire.update(set(finished) - set(reset))
        if coordinator is not None:
            allowed = coordinator(finished, tuple(reset))
            if type(allowed) is not int or not 0 <= allowed <= len(reset):
                raise ValueError('Invalid coordinated restart count')
            self.retire.update(reset[allowed:])
            reset = reset[:allowed]
        if self.role_goal is not None and reset:
            if self.role_goal.reached(self.world.counts):
                # Close the run at the goal, including any God AI games still in progress.
                self.retire.update(self.slots)
                reset = []
            else:
                in_flight = [slot for slot in self.slots if slot not in finished]
                allowed = self.role_goal.admit(self.world.counts, in_flight, reset)
                self.retire.update(set(reset) - set(allowed))
                reset = allowed
        if reset and self.restart_budget is not None:
            completed = self.world.game_offset + len(self.world.games)
            in_flight = len(self.slots) - len(finished)
            allowed = self.restart_budget(completed, in_flight, len(reset))
            self.retire.update(reset[allowed:])
            reset = reset[:allowed]
        if reset:
            self.world.reset_slots(reset)

    def close(self):
        pass  # Runner owns batch lifetime, including retirement/failure cleanup.

    def get_attr(self, name, indices=None):
        return [getattr(self, name) for _ in self._get_indices(indices)]

    def set_attr(self, *args, **kwargs):
        raise NotImplementedError('Fixed BO3 lane bindings')

    def env_method(self, *args, **kwargs):
        raise NotImplementedError('Use the explicitly owned world')

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False for _ in self._get_indices(indices)]


def retire_view(view):
    """Close retired games and compact the remaining environment state in slot order."""
    base, raw = view.venv, view.venv.venv
    keep = [i for i, slot in enumerate(raw.slots) if slot not in raw.retire]
    retired = set(raw.retire)
    raw.world.batch._close_slots(retired)
    if not keep:
        return []
    previous_size = len(raw.slots)
    raw.slots = [raw.slots[i] for i in keep]
    raw.retire.clear()
    for obj in (raw, base, view):
        obj.num_envs = len(keep)
        obj._seeds = [None]*len(keep)
        obj._options = [{} for _ in keep]
        obj.reset_infos = [obj.reset_infos[i] for i in keep]
    for name in ('controllers', 'builders'):
        setattr(base, name, [getattr(base, name)[i] for i in keep])
    if getattr(base, 'attack_entry_ledgers', None):
        base.attack_entry_ledgers = [base.attack_entry_ledgers[i] for i in keep]
    # Earlier evaluation callers already compacted the card state before retirement.
    if hasattr(base, 'preparations') and len(base.preparations) == previous_size:
        base.preparations = [base.preparations[i] for i in keep]
        base.episode_costs = base.episode_costs[keep]
    base.current = [base.current[i] for i in keep]
    base.policy_observations = base.policy_observations[keep]
    base.last_durations = base.last_durations[keep]
    base.native_frames = base.native_frames[keep]
    base.terminal_context.clear()
    view.rings = [view.rings[i] for i in keep]
    view.terminals.clear()
    return keep


def retire_lanes(view, history, model, new_obs, dones):
    """Keep learner histories aligned with the surviving native matches."""
    keep = retire_view(view)
    if not keep:
        return None
    history.histories = [history.histories[i] for i in keep]
    return np.asarray(new_obs)[keep].copy(), np.asarray(dones)[keep].copy()
