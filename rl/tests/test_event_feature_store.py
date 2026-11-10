"""Complete chronology, exact target sets and explicit storage errors."""
import json
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pytest

from soku_rl.policy.action63 import INDEX
from soku_rl.rl.danger_contract import ACTION63_CHARACTER_INDEX, ACTION63_CONTROL_INDEX
from soku_rl.rl.event_feature_store import FeatureWriter, observations, phase_frames, target_plane, iter_feature_episodes
from soku_rl.rl.settlement_labels import SCHEMA as LABEL_SCHEMA, sha256


def external_metadata_fixture(tmp_path,monkeypatch):
    from soku_rl.rl import event_feature_store as store
    root=tmp_path/'project';root.mkdir()
    external=tmp_path/'external/run-data';external.mkdir(parents=True)
    monkeypatch.setattr(store,'SOURCE_STORAGE_ROOTS',(external,))
    source=external/'source.json';artifact=external/'artifact';artifact.mkdir()
    source.write_text(json.dumps(dict(status='PASS_NATIVE_KO',frames=2,
        initial=dict(projection=dict(players=[dict(char=1),dict(char=1)])))))
    index=artifact/'decisions.json.gz';index.write_bytes(b'fixture index; no execution')
    report=dict(game_id='game',frames=2,source_sha256=sha256(source),index_sha256=sha256(index))
    (artifact/'report.json').write_text(json.dumps(report))
    (artifact/'binding.json').write_text(json.dumps(dict(replay=report,
        source_game=dict(game_id='game',frames=2,world_seed=7))))
    entry=dict(game_id='game',game=dict(**report,status='PASS',source_manifest=str(source),artifact_root=str(artifact)))
    return store,root,source,entry


def test_verified_external_source_storage(tmp_path,monkeypatch):
    store,root,source,entry=external_metadata_fixture(tmp_path,monkeypatch)
    result=store.source_metadata(root,entry)
    assert result['source']==source.resolve() and result['world_seed']==7


def test_external_source_still_checks_original_hash(tmp_path,monkeypatch):
    store,root,source,entry=external_metadata_fixture(tmp_path,monkeypatch)
    source.write_text('tampered')
    with pytest.raises(ValueError):store.source_metadata(root,entry)


def test_unapproved_external_source_rejected(tmp_path,monkeypatch):
    store,root,source,entry=external_metadata_fixture(tmp_path,monkeypatch)
    entry['game']['source_manifest']=str(tmp_path/'unapproved/source.json')
    with pytest.raises(ValueError,match='approved P data storage'):store.source_metadata(root,entry)


@pytest.mark.parametrize('frames', [1, 2, 3, 4, 5, 6, 7, 10, 13])
def test_every_true_frame_exactly_once_no_terminal_padding(tmp_path, frames):
    writer = FeatureWriter(tmp_path / 'spool', frames)
    original = np.arange(frames * 2 * 1481, dtype=np.float32).reshape(frames, 2, 1481)
    for frame in range(frames):
        writer.append(frame, original[frame])
    path = tmp_path / 'game.npz'
    writer.finish(path)
    assert not writer.folder.exists()
    seen = set()
    for phase, seat, values in observations(path, frames):
        assert len(values) == phase_frames(frames, phase)
        assert values.tobytes() == original[phase::4, seat].tobytes()
        for i in range(len(values)):
            seen.add((phase + i * 4, seat))
    assert seen == {(f, s) for f in range(frames) for s in (0, 1)}


def test_incomplete_or_wrong_frame_never_publishes(tmp_path):
    writer = FeatureWriter(tmp_path/'spool', 5)
    with pytest.raises(ValueError, match='Consecutive'):
        writer.append(1, np.zeros((2, 1481), np.float32))
    writer.append(0, np.zeros((2, 1481), np.float32))
    with pytest.raises(ValueError, match='Incomplete'):
        writer.finish(tmp_path/'bad.npz')
    writer.close()
    assert not (tmp_path/'bad.npz').exists()


@pytest.mark.parametrize('bad', [np.nan, np.inf])
def test_invalid_input_rejected(tmp_path, bad):
    writer = FeatureWriter(tmp_path/'spool', 4)
    values = np.zeros((2, 1481), np.float32)
    values[0, 10] = bad
    with pytest.raises(ValueError, match='finite'):
        writer.append(0, values)
    writer.close()


def test_target_equivalence_last_frame_and_no_outcome_leak():
    obs = np.zeros((2, 1481), np.float32)
    obs[:, ACTION63_CHARACTER_INDEX] = 1
    before = obs.tobytes()
    targets = {(1, 7): dict(acceptable_actions=[INDEX['hold2B_24'], INDEX['hold2B_48']],
                            training_group='attack_combo_followup', future_hp_damage=12345)}
    episode = target_plane(obs, targets, 3, 1)
    assert episode['valid'].tolist() == [False, True]
    assert episode['actions'].tolist() == [-1, -1]
    assert episode['acceptable_actions'][1].sum() == 2
    assert episode['obs'].tobytes() == before
    assert episode['groups'] == ['unsupervised', 'attack_combo_followup']


def test_busy_attack_context_not_silently_ignored():
    obs = np.zeros((1, 1481), np.float32)
    obs[0, ACTION63_CONTROL_INDEX] = (INDEX['5A'] + 1)/63
    with pytest.raises(ValueError, match='Executor context'):
        target_plane(obs, {(0, 0):dict(acceptable_actions=[INDEX['6A']], training_group='attack_no_contact')}, 0, 0)


def test_malformed_archive_fails(tmp_path):
    path = tmp_path/'bad.npz'
    with ZipFile(path,'w',compression=ZIP_DEFLATED) as archive:
        archive.writestr('observations_0_0.npy', b'not an array')
    with pytest.raises(ValueError, match='Eight unique'):
        list(observations(path, 4))


def test_sealed_test_not_exposed_to_training_iterator(tmp_path, monkeypatch):
    import soku_rl.rl.event_feature_store as store
    entries=[dict(game_id='train',split='train'),dict(game_id='sealed',split='test')]
    dataset=tmp_path/'dataset.json'
    dataset.write_text(json.dumps(dict(schema=LABEL_SCHEMA,status='PASS',games=entries)))
    report=dict(schema=store.SCHEMA,status='PASS_NATIVE_FEATURE_EXPORT',
                dataset_sha256=sha256(dataset),cases=entries)
    (tmp_path/'report.json').write_text(json.dumps(report))
    monkeypatch.setattr(store,'game_episodes',lambda folder,case,*args: iter([case]))
    assert [e['game_id'] for e in iter_feature_episodes(tmp_path,dataset)]==['train']
    assert [e['game_id'] for e in iter_feature_episodes(tmp_path,dataset,include_sealed_test=True)]==['train','sealed']


def test_no_implicit_partial_dataset_admission(tmp_path):
    import soku_rl.rl.event_feature_store as store
    dataset=tmp_path/'dataset.json'
    dataset.write_text(json.dumps(dict(schema=LABEL_SCHEMA,status='PASS',games=[dict(game_id='missing')])))
    (tmp_path/'report.json').write_text(json.dumps(dict(schema=store.SCHEMA,
        status='PASS_NATIVE_FEATURE_EXPORT',dataset_sha256=sha256(dataset),cases=[])))
    with pytest.raises(ValueError,match='Full feature coverage'):
        list(iter_feature_episodes(tmp_path,dataset))


def reuse_fixture(tmp_path, monkeypatch):
    import soku_rl.rl.event_feature_store as store
    old=tmp_path/'old';old.mkdir()
    out=tmp_path/'new';out.mkdir()
    dataset=tmp_path/'data';dataset.mkdir()
    (dataset/'dataset.json').write_text('{}')
    label=dict(frame=6,seat=1,acceptable_actions=[INDEX['5A']],training_group='attack_block_contact')
    monkeypatch.setattr(store,'load_corrected_shard',lambda *args:dict(labels=[label]))
    writer=FeatureWriter(old/'spool',7)
    for frame in range(7):
        obs=np.zeros((2,1481),np.float32);obs[:,ACTION63_CHARACTER_INDEX]=1
        writer.append(frame,obs)
    writer.finish(old/'g.npz')
    case=dict(game_id='g',split='train',frames=7,source_sha256='source',labels_sha256='labels',
        control_contract=store.CONTROL,shard='g.npz',sha256=sha256(old/'g.npz'),valid_labels=1,
        native_parity='PASS_EVERY_FRAME_INCLUDING_KO',input_consumption='PASS_EVERY_FRAME_BOTH_SEATS')
    (old/'g.case.json').write_text(json.dumps(case))
    report=dict(schema=store.SCHEMA,private_dll_restored=True,dataset_sha256=sha256(dataset/'dataset.json'),
                status='BLOCKED',cases=[case])
    (old/'report.json').write_text(json.dumps(report))
    entry=dict(game_id='g',split='train',labels_sha256='labels',game=dict(frames=7,source_sha256='source'))
    return old,out,dataset,entry,case,report


def test_preserve_accepted_game_from_blocked_batch_without_replaying(tmp_path,monkeypatch):
    import soku_rl.rl.event_feature_store as store
    old,out,dataset,entry,case,_=reuse_fixture(tmp_path,monkeypatch)
    assert store.reuse_verified_cases(out,[old],dataset,[entry])==['g']
    assert sha256(out/'g.npz')==case['sha256']==sha256(old/'g.npz')
    copied=json.loads((out/'g.case.json').read_text())
    assert copied['reused_from']['source']==str(old/'g.npz')
    assert copied['reused_from']['receipt_sha256']==sha256(old/'g.case.json')
    assert sum(e['valid'].sum() for e in store.game_episodes(out,copied,dataset,entry))==1
    assert store.reuse_verified_cases(out,[old],dataset,[entry])==[]


@pytest.mark.parametrize('kind',['receipt','partial','restore','hash'])
def test_reuse_never_accepts_missing_partial_or_changed_artifacts(tmp_path,monkeypatch,kind):
    import soku_rl.rl.event_feature_store as store
    old,out,dataset,entry,case,report=reuse_fixture(tmp_path,monkeypatch)
    if kind=='receipt':
        (old/'g.case.json').unlink()
    elif kind=='partial':
        case['native_parity']='PASS_PREFIX_ONLY'
        (old/'g.case.json').write_text(json.dumps(case))
    elif kind=='restore':
        report['private_dll_restored']=False
    else:
        (old/'g.npz').write_bytes(b'changed')
    (old/'report.json').write_text(json.dumps(report))
    with pytest.raises((ValueError,FileNotFoundError)):
        store.reuse_verified_cases(out,[old],dataset,[entry])
    assert not (out/'g.case.json').exists()
