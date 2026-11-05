import hashlib
import json
from pathlib import Path
import pytest
from soku_rl.rl.action63_resume import validate_bundle,publish_checkpoint,read_checkpoint


def bundle(root):
    folder=root/'rl/runs/checkpoint';folder.mkdir(parents=True)
    for name in ('student.zip','state.pt'):(folder/name).write_bytes(name.encode())
    manifest=folder/'manifest.json'
    manifest.write_text(json.dumps(dict(schema=1,files={name:hashlib.sha256((folder/name).read_bytes()).hexdigest()
        for name in ('student.zip','state.pt')})),encoding='utf-8')
    return manifest


def test_atomic_pointer_and_corrupt_checkpoint_fail_closed(tmp_path):
    manifest=bundle(tmp_path);pointer=manifest.parent/'resume.json'
    publish_checkpoint(pointer,manifest,tmp_path,next_cycle=7,episodes=12)
    assert read_checkpoint(pointer,tmp_path)['completed_student_games']==12
    assert not list(pointer.parent.glob('*.tmp'))
    (manifest.parent/'student.zip').write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='hash mismatch'):read_checkpoint(pointer,tmp_path)
    with pytest.raises(ValueError):publish_checkpoint(pointer,manifest,tmp_path,next_cycle=8,episodes=15)
    assert json.loads(pointer.read_text())['next_cycle']==7


def test_manifest_identity_and_project_boundary_are_checked(tmp_path):
    manifest=bundle(tmp_path);pointer=manifest.parent/'resume.json'
    publish_checkpoint(pointer,manifest,tmp_path,next_cycle=0,episodes=0)
    original=manifest.read_text();manifest.write_text(original+' ')
    with pytest.raises(ValueError,match='manifest hash mismatch'):read_checkpoint(pointer,tmp_path)
    with pytest.raises(ValueError,match='project-local'):validate_bundle(manifest,tmp_path/'other')


def test_monitor_retries_only_explicit_transient_failures():
    from monitor_action63 import restart_allowed
    assert restart_allowed(dict(status='FAIL',error="TimeoutError('worker timed out')"))
    assert not restart_allowed(dict(status='BLOCKED',error='TimeoutError'))
    assert not restart_allowed(dict(status='FAIL',error='non-finite teacher loss'))
    assert not restart_allowed(dict(status='FAIL',error='checkpoint identity mismatch'))
