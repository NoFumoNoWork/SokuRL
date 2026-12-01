from train_corner_break import parse_args
from train_target_card_bo3 import summarize_corner_break


def test_entry_builds_balanced_full_health_scene():
    args = parse_args(['model', 'bridge', 'dest', '--bridge-sha', 'hash', '--matches', '12'])
    assert args.corner_break_task and args.opponent_start_edge
    assert (args.matches, args.lane_count, args.corner_opening_distance) == (12, 6, 600)
    assert (args.opponent_start_hp, args.opponent_start_spirit_cap) == (10000, None)
    assert args.passive_profile == 'corner_reactive_guard'
    assert args.round_limit is None and args.fixed_weather == 'clear'


def test_summary_damage_is_conditional_on_break_including_zero_conversions():
    rows = [
        dict(crush_frame=None, reason='break_timeout'),
        dict(crush_frame=650, reason='damage_timeout', break_elapsed_frames=589,
             first_combo_hp=0, damage_hp=900, additional_crushes=1),
        dict(crush_frame=361, reason='damage_timeout', break_elapsed_frames=300,
             first_combo_hp=300, damage_hp=400, additional_crushes=0),
    ]
    summary = summarize_corner_break([{'corner_break_task': row} for row in rows])
    assert summary['first_break_rate'] == 2/3
    assert summary['mean_first_combo_hp_per_break'] == 150
    assert summary['mean_damage_hp_per_break'] == 650
    assert summary['episodes_with_second_break'] == 1
    assert summarize_corner_break([{'corner_break_task': rows[0]}])['mean_damage_hp_per_break'] is None
