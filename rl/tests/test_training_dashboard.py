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
