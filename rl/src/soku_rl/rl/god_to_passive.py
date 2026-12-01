"""Switch Marisa's input source after a seeded amount of HP loss in each round."""
import random
from dataclasses import asdict, dataclass, field

from soku_rl.env.encoding import decode_action
from soku_rl.env.observation.shared_native import SCHEMA, decode_shared


class GodToPassivePolicy:
    def __init__(self, god, passive):
        self.god = god
        self.passive = passive

    def spawn_for_world(self, actor_seed, world_seed):
        threshold = random.Random(world_seed).randint(4000, 6000)
        return GodToPassiveActor(self.god.spawn(actor_seed), self.passive.spawn(actor_seed),
                                 world_seed, threshold)


@dataclass
class PhaseInputs:
    frames: int = 0
    attack_button_frames: int = 0
    min_opponent_hp: int | None = None

    def record(self, opponent_hp, command):
        self.frames += 1
        self.attack_button_frames += int(any(decode_action(command.command).inputs[2:5]))
        if self.min_opponent_hp is None or opponent_hp < self.min_opponent_hp:
            self.min_opponent_hp = opponent_hp


@dataclass
class RoundInputs:
    round_index: int
    start_frame: int
    god: PhaseInputs = field(default_factory=PhaseInputs)
    passive: PhaseInputs = field(default_factory=PhaseInputs)
    switch_frame: int | None = None
    previous_opponent_hp: int | None = None
    previous_damage_dealt: int | None = None
    switch_damage_dealt: int | None = None
    switch_opponent_hp: int | None = None
    switch_learner_hp: int | None = None


class GodToPassiveActor:
    def __init__(self, god, passive, world_seed, threshold):
        self.god = god
        self.passive = passive
        self.world_seed = world_seed
        self.threshold = threshold
        self.rounds = []
        self.last_active_hp = None
        self.last_damage_dealt = None

    def act_frame(self, observation, round_index, active, damage_dealt):
        # Both Lua coroutines require consecutive world frames across the entire BO3.
        # Only the selected command is returned to the game's input queue.
        god_command = self.god.act(observation)
        passive_command = self.passive.act(observation)
        current = decode_shared(observation, schema=SCHEMA)
        opponent_hp, learner_hp = (int(player['hp']) for player in current.players)
        row = self.rounds[-1] if self.rounds else None
        if active and min(opponent_hp, learner_hp) > 0:
            frame = int(current.world['frame'])
            if row is None or row.round_index != round_index:
                row = RoundInputs(round_index=round_index, start_frame=frame)
                self.rounds.append(row)
                self.last_active_hp = None
                self.last_damage_dealt = None
            if row.switch_frame is None and damage_dealt > self.threshold:
                row.switch_frame = frame
                row.previous_opponent_hp = self.last_active_hp
                row.previous_damage_dealt = self.last_damage_dealt
                row.switch_damage_dealt = damage_dealt
                row.switch_opponent_hp = opponent_hp
                row.switch_learner_hp = learner_hp
            self.last_active_hp = opponent_hp
            self.last_damage_dealt = damage_dealt
            if row.switch_frame is None:
                row.god.record(opponent_hp, god_command)
            else:
                row.passive.record(opponent_hp, passive_command)
        if row is not None and row.round_index == round_index and row.switch_frame is not None:
            return passive_command
        return god_command

    def switch_audit(self):
        return dict(world_seed=self.world_seed, damage_threshold=self.threshold,
                    rounds=[asdict(row) for row in self.rounds])
