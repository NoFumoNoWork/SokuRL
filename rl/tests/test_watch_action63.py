import json

from watch_action63 import snapshot


def test_progress_view_does_not_write_or_control_anything(tmp_path):
    train=tmp_path/'session/train';train.mkdir(parents=True)
    (train/'progress.json').write_text(json.dumps(dict(status='RUNNING',student_game_target=1000,
        student_games_completed=1,bc_updates=11,cycles=[dict(update=dict(rows=330,sample_presentations=330))])))
    row=dict(outcome='p2_win',learner_seat=1,episode=dict(l=900),reward_parts=dict(damage_dealt=4100))
    (train/'student-episodes.jsonl').write_text(json.dumps(row)+'\n'+'{"incomplete":')
    before={p:p.read_bytes() for p in train.iterdir()}
    result=snapshot(tmp_path)
    assert result['completed_games']==1 and result['recent_wins']==1
    assert result['fresh_labels']==result['bc_presentations']==330
    assert result['recent_mean_damage']==4100 and result['read_only']
    assert before=={p:p.read_bytes() for p in train.iterdir()}


def test_final_failure_and_restoration_are_not_reported_as_running(tmp_path):
    train=tmp_path/'session/train';train.mkdir(parents=True)
    (train/'report.json').write_text(json.dumps(dict(status='BLOCKED',error='KL guard')))
    result=snapshot(tmp_path)
    assert result['status']=='BLOCKED' and result['error']=='KL guard'
    assert result['restoration'] is None


def test_attack10_other1_including_nonattack_reaction():
    from test_teacher_continuous import teacher
    from soku_rl.rl.action63_teacher import Action63DAgger
    from soku_rl.policy.action63 import INDEX
    t=teacher();g=Action63DAgger(t.package,dict(script=t.script),t.interface,seed=17,
        attack_bc_weight=10,reaction_bc_weight=1)
    rows=[dict(action=INDEX[n],context=dict(valid=True,teacher_action=INDEX[n],own_action=a))
          for n,a in [('5A',0),('623B',197),('5move',197),('4D',0)]]
    assert g.bc_sample_weights(rows)==[10,10,1,1]


def test_explicit_1000game_budget_and_invalid_limits():
    import pytest
    from train_action63 import validate_budget
    validate_budget(3000,1000)
    for cycles,games in [(3001,1000),(3000,1001),(0,10),(1,0)]:
        with pytest.raises(ValueError):validate_budget(cycles,games)


def test_latest_attempt_is_monitored_without_discarding_first_failure(tmp_path):
    (tmp_path/'background-launch.json').write_text(json.dumps(dict(output=str(tmp_path/'session'))))
    second=tmp_path/'session-02/train';second.mkdir(parents=True)
    (second/'progress.json').write_text(json.dumps(dict(status='RUNNING',student_games_completed=3)))
    (tmp_path/'background-launch-02.json').write_text(json.dumps(dict(output=str(tmp_path/'session-02'))))
    import os
    os.utime(tmp_path/'background-launch-02.json',(2000000000,2000000000))
    result=snapshot(tmp_path)
    assert result['completed_games']==3 and result['session']==str((tmp_path/'session-02').resolve())
