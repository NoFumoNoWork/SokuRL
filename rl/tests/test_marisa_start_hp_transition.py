"""The opponent-HP change starts after the completed eighth passive block."""
from types import SimpleNamespace

from run_marisa_damage_curriculum import start_hp_for
from train_target_card_bo3 import completed_start_hp_patches


def test_new_hp_starts_with_ninth_passive_block_and_never_changes_god():
    args = SimpleNamespace(opponent_start_hp=500, opponent_start_hp_after_block=8)
    assert start_hp_for(args, 'cycle1-passive08', 'MarisaPassive') == 10000
    assert start_hp_for(args, 'cycle1-passive08-frozen', 'MarisaPassive') == 10000
    assert start_hp_for(args, 'cycle1-passive09', 'MarisaPassive') == 500
    assert start_hp_for(args, 'cycle2-passive01', 'MarisaPassive') == 500
    assert start_hp_for(args, 'cycle1-god', 'MarisaGod') == 10000


def test_only_completed_match_hp_patches_survive_checkpoint_resume():
    games = [dict(lane_id=0, context=dict(opponent_start_hp=500,
                                           native_pid=10, native_segment=7))]
    patches = [dict(slot=0, pid=10, segment=7, round=round_id)
               for round_id in (0, 1)]
    patches.append(dict(slot=0, pid=10, segment=8, round=0))
    assert completed_start_hp_patches(games, patches) == patches[:2]
