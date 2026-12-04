"""Slot-addressed card preparation over the existing 4F command executor."""

from dataclasses import dataclass
import math

from gymnasium import spaces
import numpy as np

from soku_rl.env.encoding import decode_action, encode_action
from soku_rl.env.observation.shared_native import SCHEMA, decode_shared
from soku_rl.policy.action65 import INDEX
from .danger_contract import FIGHTER_WIDTH, NUMERIC
from .factual65_policy import Action65View


HAND_SIZE = 5
ORDINARY_ACTIONS = INDEX["change_card"]
PREPARE_CHOICES = 1 + HAND_SIZE
PRIMARY_CHOICES = ORDINARY_ACTIONS + HAND_SIZE
REJECTIONS = ("absent", "insufficient_cost", "not_selected")
OPPONENT_HP_INDEX = 8 + FIGHTER_WIDTH + NUMERIC.index("hp")
MASKED_OPPONENT_HP = 10000


def cast_rejection(hand, slot):
    if slot >= len(hand):
        return "absent"
    _, cost = hand[slot]
    if not 0 < cost <= len(hand):
        return "insufficient_cost"
    if slot:
        return "not_selected"
    return None


@dataclass
class CardPreparation:
    """Track the requested slot through confirmed, single-position rotations."""

    remaining: int = 0
    hand: tuple = ()
    last_pulse: int = -2
    pending_ack: bool = False

    def observe(self, hand):
        if not self.remaining:
            return
        rotated = self.hand[1:] + self.hand[:1]
        if self.pending_ack and hand == rotated and hand != self.hand:
            self.remaining -= 1
            self.hand = hand
        elif hand != self.hand:
            # The original slot cannot be tracked across a draw or expenditure.
            self.remaining = 0
        self.pending_ack = False

    def request(self, hand, slot):
        if not 0 <= slot < len(hand):
            return
        self.hand = hand
        self.remaining = slot if any(card != hand[0] for card in hand) else 0

    def insert(self, command, *, frame, decision_frame, hitstop):
        if (not self.remaining or decision_frame or frame % 4 == 0 or hitstop
                or frame - self.last_pulse < 2):
            return command
        keys = decode_action(command).inputs
        if any(keys):
            return command
        self.last_pulse = frame
        self.pending_ack = True
        return encode_action(keys[:6] + (1, 0))


def _hand(player):
    fields = player["cards"]
    slots = tuple((int(card), int(cost)) for card, cost in zip(fields[::2], fields[1::2], strict=True))
    count = sum(card >= 0 for card, _ in slots)
    if len(slots) != HAND_SIZE or any(card < 0 for card, _ in slots[:count]):
        raise ValueError("Expected selected-first visible hand slots without gaps")
    return slots[:count]


class TargetCardView(Action65View):
    """Pack a primary choice and a separate prepare slot into a scalar action."""

    def __init__(self, *args, cast_penalties, mask_opponent_hp=False, passive_corner_mask=None, **kwargs):
        super().__init__(*args, **kwargs)
        if self.frames != 4 or INDEX["use_card"] != 64:
            raise ValueError("Target-card execution requires the existing 4F Action65 executor")
        if set(cast_penalties) != set(REJECTIONS) or not all(
                math.isfinite(cost) and cost >= 0 for cost in cast_penalties.values()):
            raise ValueError("Provide finite nonnegative penalties for all three cast rejection reasons")
        self.cast_penalties = dict(cast_penalties)
        self.mask_opponent_hp = mask_opponent_hp
        self.passive_corner_mask = passive_corner_mask
        self.corner_mask_rows = 0
        self.action_space = spaces.Discrete(PRIMARY_CHOICES * PREPARE_CHOICES)
        self.preparations = [CardPreparation() for _ in range(self.num_envs)]
        self.episode_costs = np.zeros(self.num_envs, dtype=np.float64)

    def reset(self):
        self.preparations = [CardPreparation() for _ in range(self.num_envs)]
        self.episode_costs.fill(0)
        return super().reset()

    def _encode(self, observations):
        rows = super()._encode(observations)
        if self.mask_opponent_hp:
            rows[:, OPPONENT_HP_INDEX] = MASKED_OPPONENT_HP
            self.policy_observations[:, OPPONENT_HP_INDEX] = MASKED_OPPONENT_HP
        elif self.passive_corner_mask is not None:
            for lane, row in enumerate(rows):
                if self._mask_corner(lane, row):
                    row[OPPONENT_HP_INDEX] = MASKED_OPPONENT_HP
                    self.policy_observations[lane, OPPONENT_HP_INDEX] = MASKED_OPPONENT_HP
                    self.corner_mask_rows += 1
        return rows

    def _mask_corner(self, lane, row, terminal=False):
        from .passive_corner_credit import in_corner_range
        return (self.passive_corner_mask(self.venv.slots[lane], terminal)
                and in_corner_range(row[8 + NUMERIC.index("x")], row[8 + FIGHTER_WIDTH + NUMERIC.index("x")]))

    def _terminal_observation(self, observation, lane):
        row = super()._terminal_observation(observation, lane)
        if self.mask_opponent_hp or (self.passive_corner_mask is not None and self._mask_corner(lane, row, True)):
            row[OPPONENT_HP_INDEX] = MASKED_OPPONENT_HP
        return row

    def _start_decision(self, actions):
        primary = []
        self.cast_attempts = []
        for lane, action in enumerate(actions):
            if not self.action_space.contains(action):
                raise ValueError("Invalid target-card action")
            choice, prepare = divmod(int(action), PREPARE_CHOICES)
            player = decode_shared(self.current[lane], schema=SCHEMA).players[0]
            hand = _hand(player)
            preparation = self.preparations[lane]
            if prepare:
                preparation.request(hand, prepare - 1)
            attempt = None
            if choice >= ORDINARY_ACTIONS:
                slot = choice - ORDINARY_ACTIONS
                reason = cast_rejection(hand, slot)
                if reason is None and self.controllers[lane].attack_busy:
                    reason = "executor_busy"
                attempt = dict(slot=slot, card_id=hand[slot][0] if slot < len(hand) else None,
                               rejection=reason)
                choice = INDEX["use_card"] if reason is None else INDEX["5move"]
            self.cast_attempts.append(attempt)
            primary.append(choice)
        super()._start_decision(np.asarray(primary))

    def _native_actions(self, actions):
        ordinary = super()._native_actions(actions)
        for lane in self.active_lanes:
            preparation = self.preparations[lane]
            controller = self.controllers[lane]
            protected = controller.execution is not None and controller.active != INDEX["5move"]
            if not preparation.remaining or protected:
                continue
            current = decode_shared(self.current[lane], schema=SCHEMA)
            original = self.interface.command(ordinary[lane])
            combined = preparation.insert(original, frame=int(current.world["frame"]),
                                          decision_frame=self.subframe == 1,
                                          hitstop=int(current.players[0]["hitstop"]))
            if combined != original:
                ordinary[lane] = self.interface.action(combined)
        return ordinary

    def _observe_native(self, observations, rewards, dones, infos):
        super()._observe_native(observations, rewards, dones, infos)
        for lane in self.active_lanes:
            info = infos[lane]
            attempt = self.cast_attempts[lane]
            cost = (self.cast_penalties.get(attempt["rejection"], 0.)
                    if attempt is not None and self.subframe == 1 else 0.)
            rewards[lane] -= cost
            self.episode_costs[lane] += cost
            info.update(target_cast_attempt=attempt, target_cast_penalty=cost)
            if dones[lane]:
                if "episode" in info:
                    info["episode"] = dict(info["episode"], r=info["episode"]["r"] - self.episode_costs[lane])
                info["target_cast_episode_penalty"] = self.episode_costs[lane]
                self.episode_costs[lane] = 0.
                self.preparations[lane] = CardPreparation()
            elif self.preparations[lane].remaining:
                current = decode_shared(observations[lane], schema=SCHEMA)
                self.preparations[lane].observe(_hand(current.players[0]))

    def observation_contract(self):
        contract = dict(super().observation_contract(), target_card_actions=dict(
            pack="primary * 6 + prepare", primary_count=PRIMARY_CHOICES,
            prepare_count=PREPARE_CHOICES, ordinary_count=ORDINARY_ACTIONS,
            slots="visible selected-first hand, zero based", prepare_zero="keep pending target",
        ))
        if self.mask_opponent_hp:
            contract["opponent_hp"] = dict(index=OPPONENT_HP_INDEX, constant=MASKED_OPPONENT_HP)
        elif self.passive_corner_mask is not None:
            contract["opponent_hp"] = dict(index=OPPONENT_HP_INDEX, constant=MASKED_OPPONENT_HP,
                                           when="passive opponent within 100 of either wall and 160 of learner")
        return contract
