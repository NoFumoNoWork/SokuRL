import random
from pathlib import Path

from soku_rl.env.encoding import decode_action
from soku_rl.policy.god.package import ScriptPackage
from soku_rl.rl.cross_teaching import OriginalGodPolicy
from soku_rl.rl.god_to_passive import GodToPassivePolicy
from soku_rl.rl.passive_opponents import PassiveOpponent
from test_passive_opponents import sample


def test_world_seed_selects_threshold_and_active_round_selects_exact_source_input():
    source = Path(__file__).resolve().parents[2] / 'third_party/th123_ai'
    package = ScriptPackage(source / 'package/th123ai/script', source / 'source/th123_ai/api.ai')
    god = OriginalGodPolicy(package, '01_marisa_main.ai')
    passive = PassiveOpponent('responsive_keepaway')
    policy = GodToPassivePolicy(god, passive)
    worker = policy.spawn_for_world(9, 101)
    threshold = random.Random(101).randint(4000, 6000)
    assert worker.threshold == policy.spawn_for_world(77, 101).threshold == threshold
    assert worker.threshold != policy.spawn_for_world(9, 102).threshold

    # Separate instances verify the actual original scripts remain on their native clocks.
    original_god, original_passive = god.spawn(9), passive.spawn(9)
    selected_inputs = {1: {'god': [], 'passive': []}, 2: {'god': [], 'passive': []}}
    different_commands = set()
    for frame in range(150):
        round_index = 1 if frame < 90 else 2
        active = frame < 88 or frame > 94
        hp, damage = 10000, 0
        if 15 <= frame < 21:
            hp, damage = 10000 - threshold, threshold
        elif 21 <= frame < 88:
            # Healing makes gross damage cross before net damage does.
            hp, damage = 10000 - threshold + 100, threshold + 1
        elif 88 <= frame < 95:
            hp, damage = 0, 10000
        elif 96 <= frame:
            hp, damage = 10000 - threshold, threshold
        obs = sample(frame, distance=150, hp=hp)
        reference = {'god': original_god.act(obs), 'passive': original_passive.act(obs)}
        selected = 'passive' if 21 <= frame < 90 else 'god'
        actual = worker.act_frame(obs, round_index, active, damage)
        assert actual == reference[selected]
        if active:
            selected_inputs[round_index][selected].append(decode_action(actual.command).inputs)
            if reference['god'] != reference['passive']:
                different_commands.add(selected)

    assert different_commands == {'god', 'passive'}
    rounds = worker.switch_audit()['rounds']
    assert len(rounds) == 2
    first, second = rounds
    assert (first['switch_frame'], second['switch_frame']) == (21, None)
    assert first['previous_damage_dealt'] == threshold
    assert first['switch_damage_dealt'] == threshold + 1
    assert first['switch_opponent_hp'] == 10000 - threshold + 100
    assert first['switch_learner_hp'] == 10000
    assert second['start_frame'] == 95
    for row in rounds:
        for phase, inputs in selected_inputs[row['round_index']].items():
            assert row[phase]['frames'] == len(inputs)
            assert row[phase]['attack_button_frames'] == sum(any(keys[2:5]) for keys in inputs)


def test_terminal_hp_cannot_trigger_switch():
    passive = PassiveOpponent('responsive_keepaway')
    worker = GodToPassivePolicy(passive, passive).spawn_for_world(9, 101)
    worker.act_frame(sample(0), 1, True, 0)
    worker.act_frame(sample(1, hp=0), 1, True, 10000)
    row, = worker.switch_audit()['rounds']
    assert row['switch_frame'] is None
    assert row['god']['frames'] == 1 and row['passive']['frames'] == 0
