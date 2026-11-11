import importlib.util
import json
import os
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('training_dashboard',Path(__file__).parents[1]/'tools/training_dashboard.py')
dashboard=importlib.util.module_from_spec(spec);spec.loader.exec_module(dashboard)


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))


def game(damage=100):
    return dict(reward_parts=dict(damage_dealt=damage,damage_taken=200,hits=2),
                episode=dict(r=-.1),outcome='p2_win',learner_seat=0)


def test_resume_history_latest_progress_and_exact_ten_game_scalar_mapping(tmp_path):
    parent=tmp_path/'handoff';run=tmp_path/'train'
    write(parent/'report.json',dict(status='VERIFIED_CHECKPOINT_HANDOFF',training_games=[game() for _ in range(8)],cycles=[]))
    write(run/'report.json',dict(status='TRAINING',pid=123,parent=str(parent),parent_games=8,
        additional_games=[game(321),game(654)],cumulative_budget=5000,cumulative_completed=10,
        summary_games=10,cycles=[dict(games=9,transitions=104,full_rollout=True),dict(games=10,transitions=108,full_rollout=True)]))
    scalar=run/'phase-0/scalars/progress.csv';scalar.parent.mkdir(parents=True)
    scalar.write_text('train/approx_kl,train/explained_variance\n0.001,-0.4\n')
    write(run/'progress.json',dict(status='TRAINING',cumulative_completed=11,transitions=112))
    stamp=(run/'report.json').stat().st_mtime+1;os.utime(run/'progress.json',(stamp,stamp))
    value=dashboard.snapshot(run,None)
    assert len(value['games'])==10 and value['completed']==11 and value['target']==5000
    assert value['games'][8]['dealt']==321 and value['games'][8]['net']==121
    assert value['scalars']==[dict(step=108,approx_kl=.001,explained_variance=-.4)]
    assert value['steps']==112 and value['resume_at']==8


def test_wrong_parent_count_is_not_silently_accepted(tmp_path):
    write(tmp_path/'parent/report.json',dict(training_games=[],cycles=[]))
    write(tmp_path/'run/report.json',dict(parent=str(tmp_path/'parent'),parent_games=2,additional_games=[],cumulative_budget=5000))
    with pytest.raises(ValueError):dashboard.read_report(tmp_path/'run')


def test_legacy_scalar_timestamps_still_supported(tmp_path):
    write(tmp_path/'report.json',dict(cycles=[]))
    path=tmp_path/'phase-0/scalars/progress.csv';path.parent.mkdir(parents=True)
    path.write_text('time/total_timesteps,train/approx_kl\n100,\n,0.002\n')
    assert dashboard.scalars(tmp_path)==[dict(step=100,approx_kl=.002)]


def test_bo3_cycle_scalars_follow_full_updates_across_lane_retirement(tmp_path):
    def cycle(step, full, kl):
        return dict(transitions=step, full_rollout=full, scalars={
            'train/approx_kl': kl, 'train/explained_variance': -.4,
            'train/value_loss': 2., 'train/clip_fraction': 0.})
    report = dict(schema='bo3_cards_ppo_v1', status='TRAINING', training_games=[],
                  student_games_target=100, lanes=[], cycles=[cycle(1024, True, .001)])
    write(tmp_path/'report.json', report)
    first = dict(step=1024, approx_kl=.001, explained_variance=-.4,
                 value_loss=2., clip_fraction=0.)
    assert dashboard.snapshot(tmp_path, None)['scalars'] == [first]
    # Retirement's partial buffer carries stale logger metrics but no PPO update.
    report['cycles'] += [cycle(1100, False, .001), cycle(1868, True, .002)]
    write(tmp_path/'report.json', report)
    # Force a distinct timestamp on filesystems with coarse timestamp resolution.
    stamp = (tmp_path/'report.json').stat().st_mtime + 2
    os.utime(tmp_path/'report.json', (stamp, stamp))
    assert dashboard.snapshot(tmp_path, None)['scalars'] == [
        first, dict(first, step=1868, approx_kl=.002)]


def test_bo3_cycle_scalars_missing_and_nonfinite_are_not_fabricated(tmp_path):
    write(tmp_path/'report.json', dict(schema='bo3_cards_ppo_v1', cycles=[
        dict(transitions=1, full_rollout=True),
        dict(transitions=2, full_rollout=True, scalars={}),
        dict(transitions=3, full_rollout=True, scalars={
            'train/approx_kl': float('nan'), 'train/value_loss': float('inf'),
            'train/explained_variance': None, 'train/clip_fraction': 0.}),
        dict(transitions=True, full_rollout=True, scalars={'train/approx_kl': .1}),
    ]))
    assert dashboard.scalars(tmp_path) == [dict(step=3, clip_fraction=0.)]


def test_bo3_card_curves_preserve_missing_zero_role_and_kinds(tmp_path):
    kinds = dict(system=0, skill=2, battle_spell=0)
    rows = [dict(game(), role='MarisaGod', teacher_card_uses=2,
                 teacher_card_uses_by_kind=kinds, student_card_uses=0,
                 student_card_uses_by_kind=dict.fromkeys(kinds, 0)),
            dict(game(), role='MarisaPassive')]
    write(tmp_path/'report.json', dict(schema='bo3_cards_ppo_v1', status='TRAINING',
        training_games=rows, cycles=[], student_games_target=100,
        lanes=[dict(slot=0, role='MarisaGod'), dict(slot=1, role='MarisaPassive')]))
    value = dashboard.snapshot(tmp_path, None)
    assert value['match_format'] == 'bo3'
    assert value['games'][0]['teacher_card_uses'] == 2
    assert value['games'][0]['student_card_uses'] == 0
    assert value['games'][0]['teacher_card_uses_by_kind']['skill'] == 2
    assert value['games'][1]['teacher_card_uses'] is None
    assert value['games'][1]['opponent'] == 'passive_marisa'
    assert value['lanes'][1]['current'] == 'passive_marisa'


@pytest.mark.parametrize('value', [True, -1, 1.5, '2', None])
def test_invalid_card_count_is_missing(value):
    assert dashboard.card_metrics(dict(teacher_card_uses=value))['teacher_card_uses'] is None


def test_card_breakdown_mismatch_not_silently_normalized():
    row = dict(student_card_uses=2, student_card_uses_by_kind=dict(system=0, skill=3, battle_spell=0))
    assert dashboard.card_metrics(row)['student_card_uses_by_kind'] is None


@pytest.mark.parametrize('seat', [0, 1])
@pytest.mark.parametrize('scores', [(2, 0), (2, 1), (0, 2), (1, 2)])
def test_bo3_win_is_native_score_not_damage_outcome_or_duration(seat, scores):
    row = dict(game(30000), learner_seat=seat, scores=scores,
               outcome='incorrect_stale_outcome', frame=23000,
               rounds=[dict(reason='ko') for _ in range(sum(scores))])
    result = dashboard.bo3_result_metrics(row)
    assert result == dict(win=int(scores[seat] == 2), timeout=False, timeout_margin=None)


@pytest.mark.parametrize('scores', [None, [], [1, 0], [2, 2], [3, 0], [2., 0], [True, 2]])
def test_bo3_missing_invalid_score_does_not_fabricate_win(scores):
    assert dashboard.bo3_result_metrics(dict(game(30000), scores=scores))['win'] is None


def test_bo3_any_round_timeout_even_in_won_short_match_and_missing_is_unknown():
    row = dict(learner_seat=0, scores=[2, 1], frame=1600,
               rounds=[dict(reason='timeout'), dict(reason='ko'), dict(reason='ko')], hp=[10000, 0])
    assert dashboard.bo3_result_metrics(row) == dict(win=1, timeout=True, timeout_margin=None)
    row['rounds'] = [dict(reason='ko')]
    assert dashboard.bo3_result_metrics(row)['timeout'] is None
    row['rounds'] = None
    assert dashboard.bo3_result_metrics(row)['timeout'] is None


def test_bo3_snapshot_score_and_round_rules_do_not_change_legacy(tmp_path):
    row = dict(game(27000), role='MarisaGod', learner_seat=0, scores=[0, 2],
               outcome='p1_win', frame=23000, rounds=[dict(reason='ko'), dict(reason='ko')])
    for schema, expected_win in [('bo3_cards_ppo_v1', 0), ('grounded_fixed_seat_course_v1', 1)]:
        run = tmp_path/schema
        write(run/'report.json', dict(schema=schema, status='TRAINING', training_games=[row],
            cycles=[], student_games_target=100, lanes=[]))
        result = dashboard.snapshot(run, None)['games'][0]
        assert result['win'] == expected_win and result['timeout'] is False
        assert result['dealt'] == 27000 and result['frames'] == 23000
