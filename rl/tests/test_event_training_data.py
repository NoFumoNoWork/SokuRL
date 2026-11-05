import gzip
import json

import numpy as np
import pytest

from soku_rl.policy.action63 import INDEX
from soku_rl.rl.danger_contract import (ACTION63_CHARACTER_INDEX as CHARACTER_INDEX,
                                      ACTION63_CONTROL_INDEX as CONTROL_INDEX)
from soku_rl.rl.settlement_labels import PARENT_SCHEMA as SCHEMA, sha256
from soku_rl.rl.event_training_data import bind_features


def fixture(tmp_path):
    old=tmp_path/'old';old.mkdir()
    (old/'dataset.json').write_text(json.dumps(dict(games=[dict(game_id='g',game=dict(source_sha256='source'))])))
    labels=[dict(frame=1,seat=0,acceptable_actions=[INDEX['hold2B_24'],INDEX['hold2B_48']],attack_root='r')]
    data=dict(labels=labels,execution_annotations=dict(roots=dict(r=dict(role='FOLLOWUP'))))
    label=tmp_path/'labels.json.gz';label.write_bytes(gzip.compress(json.dumps(data).encode()))
    dataset=tmp_path/'dataset.json'
    dataset.write_text(json.dumps(dict(schema=SCHEMA,games=[dict(game_id='g',split='train',
        game=dict(source_sha256='source'),labels=label.name,labels_sha256=sha256(label))])))
    obs=np.zeros((4,2,1,1481),np.float32)
    obs[:,:,:,CHARACTER_INDEX]=1
    shard=tmp_path/'g.npz';np.savez_compressed(shard,observations=obs)
    report=dict(dataset=str(old),dataset_sha256=sha256(old/'dataset.json'),cases=[dict(
        game_id='g',split='train',shard=shard.name,sha256=sha256(shard),frames=4,phases=[0,1,2,3])])
    return dataset,report,obs


def test_full_timeline_and_exact_onset_no_role_leak(tmp_path):
    dataset,report,_=fixture(tmp_path)
    episodes,receipt=bind_features(tmp_path,report,dataset)
    assert len(episodes)==8 and sum(e['valid'].sum() for e in episodes)==1
    e=next(e for e in episodes if e['phase']==1 and e['seat']==0)
    assert e['groups']==['attack_execution_followup'] and e['actions'][0]==-1
    assert e['acceptable_actions'][0,INDEX['hold2B_24']]
    assert e['acceptable_actions'][0,INDEX['hold2B_48']]
    expected=np.zeros((1,1481),np.float32);expected[:,CHARACTER_INDEX]=1
    assert np.array_equal(e['obs'],expected)
    assert receipt['counts']['equivalent_targets']==1
    assert receipt['role_axis']=='LEGACY_EXECUTION_ONLY_NOT_COMBO'


@pytest.mark.parametrize('kind',['split','hash','source','busy'])
def test_identity_and_context_conflicts_fail_without_fallback(tmp_path,kind):
    dataset,report,obs=fixture(tmp_path)
    if kind=='split':report['cases'][0]['split']='test'
    if kind=='hash':report['cases'][0]['sha256']='bad'
    if kind=='source':
        d=json.loads(dataset.read_bytes());d['games'][0]['game']['source_sha256']='different'
        dataset.write_text(json.dumps(d))
    if kind=='busy':
        obs[1,0,0,CONTROL_INDEX]=(INDEX['5A']+1)/63
        np.savez_compressed(tmp_path/'g.npz',observations=obs)
        report['cases'][0]['sha256']=sha256(tmp_path/'g.npz')
    with pytest.raises(ValueError):bind_features(tmp_path,report,dataset)


def test_feature_layout_constants_unchanged():
    from soku_rl.rl.danger_contract import NUMERIC, FIGHTER_WIDTH
    assert len(NUMERIC) == 20 and FIGHTER_WIDTH == 142
    assert CHARACTER_INDEX == 28 and CONTROL_INDEX == 299


def test_streaming_observations_match_numpy_reader_bytes(tmp_path):
    from soku_rl.rl.event_training_data import observation_stream
    values=np.arange(4*2*3*1481,dtype=np.float32).reshape(4,2,3,1481)
    values[0,0,0,0]=-0.0
    path=tmp_path/'values.npz';np.savez_compressed(path,observations=values)
    planes=list(observation_stream(path,12))
    assert len(planes)==8
    for phase,seat,plane in planes:
        assert plane.tobytes()==values[phase,seat].tobytes()


@pytest.mark.parametrize('kind',['shape','dtype','fortran','truncated','trailing'])
def test_streaming_observation_corruption_fails(tmp_path,kind):
    import io
    from zipfile import ZipFile
    from soku_rl.rl.event_training_data import observation_stream
    values=np.zeros((4,2,1,1481),np.float32)
    if kind=='shape':values=values[:3]
    if kind=='dtype':values=values.astype(np.float64)
    if kind=='fortran':values=np.asfortranarray(values)
    raw=io.BytesIO();np.lib.format.write_array(raw,values,allow_pickle=False)
    data=raw.getvalue()
    if kind=='truncated':data=data[:-4]
    if kind=='trailing':data+=b'extra'
    path=tmp_path/'bad.npz'
    with ZipFile(path,'w') as archive:archive.writestr('observations.npy',data)
    with pytest.raises(ValueError):list(observation_stream(path,4))


def test_corrected_native_roles_reach_actual_feature_binder_without_policy_leak(tmp_path):
    from test_settlement_labels import corrected_files
    from soku_rl.rl.settlement_labels import SCHEMA as NATIVE_SCHEMA, LEDGER_SCHEMA
    entry, fixed = corrected_files(tmp_path)
    parent_manifest = tmp_path/'parent-dataset.json'
    parent_entry = dict(game_id='g', split='train', labels='parent.json.gz',
                        labels_sha256=entry['parent_labels_sha256'])
    parent_manifest.write_text(json.dumps(dict(schema=SCHEMA, games=[parent_entry])))
    native_report = tmp_path/'native-report.json'
    native_report.write_text(json.dumps(dict(schema=LEDGER_SCHEMA, status='PASS', failed=0,
        dataset_sha256=sha256(parent_manifest), results=[dict(game_id='g', status='PASS',
            file='native.json.gz', sha256=entry['native_settlement_sha256'])])))
    entry.update(game_id='g', split='train', game=dict(source_sha256='source'))
    dataset=tmp_path/'corrected-dataset.json'
    dataset.write_text(json.dumps(dict(schema=NATIVE_SCHEMA,status='PASS',
        parent=str(parent_manifest),parent_sha256=sha256(parent_manifest),
        native_report=str(native_report),native_report_sha256=sha256(native_report),games=[entry])))
    old=tmp_path/'old';old.mkdir()
    (old/'dataset.json').write_text(json.dumps(dict(games=[dict(game_id='g',game=dict(source_sha256='source'))])))
    obs=np.zeros((4,2,2,1481),np.float32);obs[:,:,:,CHARACTER_INDEX]=1
    shard=tmp_path/'features.npz';np.savez_compressed(shard,observations=obs)
    report=dict(dataset=str(old),dataset_sha256=sha256(old/'dataset.json'),cases=[dict(game_id='g',
        split='train',shard=shard.name,sha256=sha256(shard),frames=8,phases=[0,1,2,3])])
    episodes, receipt=bind_features(tmp_path,report,dataset)
    assert sum(e['valid'].sum() for e in episodes)==len(fixed['labels'])==6
    for e in episodes:
        assert np.array_equal(e['obs'],obs[e['phase'],e['seat']])
        for i, valid in enumerate(e['valid']):
            if valid:
                label=next(l for l in fixed['labels'] if (l['seat'],l['frame'])==(e['seat'],e['phase']+4*i))
                assert e['groups'][i]==label['training_group']
                assert np.flatnonzero(e['acceptable_actions'][i]).tolist()==label['acceptable_actions']
    assert receipt['role_axis']=='NATIVE_DAMAGE_COMBO'
    assert receipt['counts']['train:attack_combo_starter']==2
    assert receipt['counts']['train:attack_combo_followup']==1
    assert receipt['counts']['train:attack_block_contact']==1
    assert receipt['counts']['train:attack_no_contact']==1
