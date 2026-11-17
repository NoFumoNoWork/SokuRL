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


def test_slot_ppo_panel_tracks_bo3_and_only_matches_published_updates(tmp_path):
    row = dict(game(321), scores=[0, 2], role='MarisaPassive',
               rounds=[dict(winner=1, reason='timeout', frame=3000, scores=[0, 1]),
                       dict(winner=1, reason='ko', frame=5000, scores=[0, 2])])
    write(tmp_path/'report.json', dict(status='RUNNING', oge=False, quota=600, phase=2,
        role='MarisaPassive', games=[row], cycles=[
            dict(phase=1, transitions=100, updates=12, update_seconds=1),
            dict(phase=2, transitions=104, updates=16, update_seconds=1),
            dict(phase=2, transitions=106, updates=16, update_seconds=0)]))
    csv = tmp_path/'scalars-2/progress.csv'
    csv.parent.mkdir()
    csv.write_text('train/n_updates,train/approx_kl\n12,0.01\n16,0.002\n20,0.03\n')
    value = dashboard.snapshot(tmp_path, None)
    assert value['target'] == 600 and value['completed'] == 1
    assert value['match_format'] == 'bo3' and value['phase'] == 2 and value['role'] == 'MarisaPassive'
    assert value['games'][0]['timeout'] and value['games'][0]['bo3']['score'] == [0, 2]
    assert value['scalars'] == [dict(step=104, approx_kl=.002)]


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


def round_match(seat=0, role='MarisaPassive', winners=(0, 1, 0)):
    scores = [0, 0]; rounds = []
    for i, winner in enumerate(winners):
        scores[winner] += 1
        rounds.append(dict(winner=winner, reason='ko', frame=(i+1)*8000,
            scores=scores.copy(), duration_frames=1000*(i+1),
            hp_at_settlement=[10000, 0], damage_dealt=1000*(i+1),
            damage_taken=800, reward=float(i)-1))
    return dict(game(), role=role, learner_seat=seat, scores=scores,
                rounds=rounds, frame=25000, hp=[10000,0], signed_net_hp=1000)


@pytest.mark.parametrize('seat', [0, 1])
@pytest.mark.parametrize('role,hp,marker', [
    ('MarisaPassive', [5000,1], 'opponent_one_hp'),
    ('MarisaGod', [5000,1], 'opponent_one_hp'),
    ('MarisaPassive', [5000,2], 'lead'),
    ('MarisaPassive', [1,5000], 'deficit'),
    ('MarisaPassive', [1,1], 'tie'),
    ('MarisaPassive', None, 'unknown'),
])
def test_round_timeout_markers_use_preforfeit_hp_and_actual_student_seat(seat,role,hp,marker):
    row = round_match(seat,role)
    r = row['rounds'][0]; r['reason'] = 'timeout'
    r['hp_at_settlement'] = hp if seat == 0 or hp is None else hp[::-1]
    detail = dashboard.bo3_match_detail(row)
    result = detail['rounds'][0]
    assert result['timeout_marker'] == marker
    assert result['duration_frames'] == 1000 and result['match_frame'] == 8000
    assert result['reward'] == -1 and result['damage_dealt'] == 1000
    assert result['student_hp'] == (hp[0] if hp else None)
    assert result['opponent_hp'] == (hp[1] if hp else None)
    assert detail['score'] == [row['scores'][seat],row['scores'][1-seat]]


def test_old_bo3_fields_never_invent_round_duration_hp_damage_or_reward():
    row = round_match()
    for r in row['rounds']:
        for key in ('duration_frames','hp_at_settlement','damage_dealt','damage_taken','reward'):
            r.pop(key)
        r['reason'] = 'timeout'
    detail = dashboard.bo3_match_detail(row)
    assert len(detail['rounds']) == 3
    for r in detail['rounds']:
        assert all(r[k] is None for k in ('duration_frames','hp_at_settlement',
            'student_hp','opponent_hp','damage_dealt','damage_taken','reward','timeout_margin'))
        assert r['timeout_marker'] == 'unknown'


@pytest.mark.parametrize('field,value', [('duration_frames',True),('duration_frames',-1),
    ('hp_at_settlement',[True,1]),('damage_dealt',-1),('damage_taken','10'),('reward',float('nan'))])
def test_invalid_round_measurements_remain_missing(field,value):
    row=round_match(); row['rounds'][0][field]=value
    assert dashboard.bo3_match_detail(row)['rounds'][0][field] is None


def test_round_score_chain_invalid_does_not_make_round_marks():
    row=round_match();row['rounds'][1]['scores']=[2,0]
    assert dashboard.bo3_match_detail(row)['rounds'] is None
    row=round_match();row['rounds'][1]['frame']=row['rounds'][0]['frame']
    assert dashboard.bo3_match_detail(row)['rounds'] is None


def test_actual_frontend_grouped_rounds_means_markers_and_legacy(tmp_path):
    import shutil
    from copy import deepcopy
    api = pytest.importorskip('playwright.sync_api')
    executable = next((str(p) for p in [
        Path('C:/Program Files/Google/Chrome/Application/chrome.exe'),
        Path('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe')]
        if p.exists()), shutil.which('chromium') or shutil.which('google-chrome'))
    if not executable:
        pytest.skip('Installed Chromium browser required for frontend acceptance')
    first = round_match()
    first['rounds'][1].update(reason='timeout',hp_at_settlement=[9000,1])
    second = round_match(winners=(1,1))
    second['rounds'][0].update(reason='timeout',hp_at_settlement=[1,9000])
    second['rounds'][1].update(reason='timeout',hp_at_settlement=None)
    second['rounds'][0]['damage_dealt']=6000
    second['rounds'][1]['damage_dealt']=8000
    third=round_match(role='MarisaGod',winners=(1,0,0))
    third['rounds'][1].update(reason='timeout',hp_at_settlement=[9000,2])
    raw=dict(schema='bo3_cards_ppo_v1',status='TRAINING',training_games=[first,second,third],
             cycles=[],student_games_target=100,lanes=[],round_limit_frames=7200)
    write(tmp_path/'report.json',raw)
    payload=dashboard.snapshot(tmp_path,None)
    html=(Path(__file__).parents[1]/'tools/training_dashboard.html').read_text(encoding='utf-8')
    with api.sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=executable,headless=True)
        try:
            page=browser.new_page(viewport=dict(width=1440,height=1100))
            errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
            page.route('**/*',lambda route:route.fulfill(
                content_type='application/json' if route.request.url.endswith('/api/metrics') else 'text/html',
                body=json.dumps(payload) if route.request.url.endswith('/api/metrics') else html))
            page.goto('http://dashboard.test/')
            panel=page.locator('article').filter(has=page.get_by_role('heading',name='每回合造成伤害',exact=True))
            panel.wait_for()
            assert panel.locator('[data-round-range]').count()==3
            assert panel.locator('[data-round-mark]').count()==8
            assert panel.locator('circle[data-round-kind="win"]').count()==3
            assert panel.locator('circle[data-round-kind="loss"]').count()==0
            assert panel.locator('line[data-round-kind="loss"]').count()==1
            assert panel.locator('[data-round-kind="opponent_one_hp"]').count()==1
            assert panel.locator('[data-round-kind="lead"]').count()==1
            assert panel.locator('[data-round-kind="deficit"]').count()==1
            assert panel.locator('[data-round-kind="unknown"]').count()==1
            # Different y values lie exactly on the same vertical match line.
            match_x=float(panel.locator('[data-round-range="1"]').get_attribute('x1'))
            for circle in panel.locator('circle[data-match="1"]').all():
                assert float(circle.get_attribute('cx'))==match_x
            # Equal y values alone receive symmetric offsets, 5px apart.
            page.evaluate("data.games[0].bo3.rounds[2].damage_dealt=1000;render()")
            tied=[float(c.get_attribute('cx')) for c in panel.locator('circle[data-match="1"]').all()]
            assert sorted(tied)==[match_x-2.5,match_x+2.5]
            page.evaluate("data.games[0].bo3.rounds[2].damage_dealt=3000;render()")
            # Equal weighting: mean([mean(1000,2000,3000),mean(6000,8000)])=4500.
            mean=page.evaluate("roundPlot(data.games,'damage_dealt',2).lines[1].points[1][1]")
            assert mean==4500
            # Prize stays at one total per match, even with complete round rewards.
            prize=page.locator('article').filter(has=page.get_by_role('heading',name='整场累计奖励（Prize）',exact=True))
            assert prize.count()==1 and prize.locator('[data-round-mark]').count()==0
            changed=deepcopy(payload)
            for g in changed['games']:
                for r in g['bo3']['rounds']:r['reward']=None
            page.evaluate('(value)=>{data=value;render()}',changed)
            assert page.get_by_role('heading',name='整场累计奖励（Prize）',exact=True).count()==1
            assert prize.locator('[data-round-mark]').count()==0
            # Keep card selector across render and a language change.
            page.get_by_label('卡牌类型',exact=True).select_option('skill')
            page.evaluate("language='en';applyLanguage()")
            assert page.get_by_label('Card type',exact=True).input_value()=='skill'
            assert page.get_by_role('heading',name='Native round duration (frames)',exact=True).count()==1
            page.screenshot(path=str(tmp_path/'bo3-rounds.png'),full_page=True)
            # Explicit missing fields fall back to clearly labelled full-match data.
            for g in changed['games']:
                for r in g['bo3']['rounds']:
                    r['duration_frames']=None;r['damage_dealt']=None
            page.evaluate('(value)=>{data=value;render()}',changed)
            assert page.get_by_role('heading',name='Old BO3 data · full-match damage',exact=True).count()==1
            assert page.locator('[data-round-range]').count()==0
            changed['match_format']=None
            page.evaluate('(value)=>{data=value;render()}',changed)
            assert page.get_by_role('heading',name='Damage dealt',exact=True).count()==1
            assert page.get_by_role('heading',name='Game duration (frames)',exact=True).count()==1
            assert not errors,errors
        finally:
            browser.close()
