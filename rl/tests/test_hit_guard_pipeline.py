"""Bounded handoff requires a completed parent and successful child phases."""
import json
from types import SimpleNamespace
import pytest
import psutil
import train_hit_guard as tool


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value))


def parent(tmp_path):
    p=tmp_path/'parent';p.mkdir();(p/'initial.zip').write_bytes(b'parent validated best')
    dump(p/'status.json',dict(status='AWAITING_EPOCH_REVIEW',pid=123))
    dump(p/'report.json',dict(config=dict(objective='native_decisions'),epoch=1,
        critic_exclusive_unchanged=True,best_checkpoint='initial.zip'))
    dump(p/'recovery/latest.json',dict(source_pid=123,source_process_started=1))
    out=tmp_path/'pipeline';out.mkdir()
    return SimpleNamespace(parent=p,seed=17),out


def test_pipeline_runs_only_after_parent_and_selects_child_validated_best(tmp_path,monkeypatch):
    args,out=parent(tmp_path);calls=[]
    monkeypatch.setattr(psutil,'pid_exists',lambda pid:False)
    def run(command,**kwargs):
        stage=command[command.index('--stage')+1]
        target=out/stage;target.mkdir();calls.append(stage)
        if stage=='bc':
            assert command[command.index('--checkpoint')+1]==str(args.parent/'initial.zip')
            (target/'epoch-001.zip').write_bytes(b'validated child best')
            dump(target/'report.json',dict(status='PASS_RECORDED_BRANCH_BC',best_checkpoint='epoch-001.zip'))
        else:
            assert command[command.index('--checkpoint')+1]==str(out/'bc/epoch-001.zip')
            dump(target/'report.json',dict(status='PASS_BOUNDED_GUARD_ANCHORED_PPO'))
    monkeypatch.setattr(tool.subprocess,'run',run)
    tool.queue(args,out)
    assert calls==['bc','ppo']
    assert json.loads((out/'status.json').read_text())['status']=='PASS_BOUNDED_HIT_GUARD_PIPELINE'


def test_failed_child_cannot_silently_start_ppo(tmp_path,monkeypatch):
    args,out=parent(tmp_path);calls=[]
    monkeypatch.setattr(psutil,'pid_exists',lambda pid:False)
    def run(command,**kwargs):
        stage=command[command.index('--stage')+1];calls.append(stage)
        dump(out/stage/'report.json',dict(status='FAIL',best_checkpoint='initial.zip'))
    monkeypatch.setattr(tool.subprocess,'run',run)
    with pytest.raises(RuntimeError,match='did not complete'):tool.queue(args,out)
    assert calls==['bc']


def test_interrupted_parent_never_uses_partial_latest(tmp_path,monkeypatch):
    args,out=parent(tmp_path)
    (args.parent/'report.json').unlink()
    dump(args.parent/'status.json',dict(status='TRAINING',pid=123))
    monkeypatch.setattr(psutil,'pid_exists',lambda pid:False)
    with pytest.raises(RuntimeError,match='interrupted'):tool.queue(args,out)
    assert not (out/'parent-selection.json').exists()
