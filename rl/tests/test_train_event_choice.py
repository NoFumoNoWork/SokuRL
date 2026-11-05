"""Full-campaign gate checks proofs, sealed splits and completed restoration."""
import json
import sys
from types import SimpleNamespace

import pytest

import train_event_choice as tool
from soku_rl.rl.event_feature_store import SCHEMA, CONTROL
from soku_rl.rl.settlement_labels import SCHEMA as LABEL_SCHEMA, sha256


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value),encoding='utf-8')


def fixture(tmp_path):
    features=(tmp_path/'features').resolve()
    dataset=tmp_path/'dataset.json'
    entries=[];cases=[];workers=[[] for _ in range(8)]
    for i in range(720):
        split='train' if i<569 else 'validation' if i<643 else 'test'
        game_id=f'game{i}'
        entries.append(dict(game_id=game_id,split=split,labels_sha256='labels',game=dict(frames=42)))
        original=dict(game_id=game_id,split=split,frames=42,labels_sha256='labels',shard=game_id+'.npz',
            native_parity='PASS_EVERY_FRAME_INCLUDING_KO',input_consumption='PASS_EVERY_FRAME_BOTH_SEATS',
            control_contract=CONTROL)
        workers[i%8].append(original)
        cases.append(dict(original,shard=f'worker-{i%8}/'+game_id+'.npz'))
        dump(features/f'worker-{i%8}'/(game_id+'.case.json'),original)
    dump(dataset,dict(schema=LABEL_SCHEMA,status='PASS',games=entries))
    digest=sha256(dataset)
    for i,values in enumerate(workers):
        dump(features/f'worker-{i}'/'report.json',dict(schema=SCHEMA,status='PASS_NATIVE_FEATURE_EXPORT',
            dataset_sha256=digest,private_dll_restored=True,cases=values))
    report=dict(schema=SCHEMA,status='PASS_NATIVE_FEATURE_EXPORT',dataset_sha256=digest,
        completed_games=720,cases=cases,worker_failures=[],missing_games=[])
    dump(features/'report.json',report)
    return features,dataset,report


def test_complete720_metadata_admission(tmp_path):
    features,dataset,_=fixture(tmp_path)
    report,entries,cases=tool.admit(features,dataset)
    assert len(entries)==len(cases)==720
    assert sum(e['split']=='test' for e in entries.values())==77


@pytest.mark.parametrize('kind',['partial','count','duplicate','restore','receipt','consumption'])
def test_bad_full_campaign_cannot_start_training(tmp_path,kind):
    features,dataset,report=fixture(tmp_path)
    if kind=='partial':report['status']='RUNNING'
    if kind=='count':report['completed_games']=719
    if kind=='duplicate':report['cases'][-1]=report['cases'][0]
    if kind=='consumption':report['cases'][0]['input_consumption']='PASS_PREFIX_ONLY'
    if kind=='restore':
        p=features/'worker-0/report.json';v=json.loads(p.read_text());v['private_dll_restored']=False;dump(p,v)
    if kind=='receipt':
        p=features/'worker-0/game0.case.json';v=json.loads(p.read_text());v['frames']=41;dump(p,v)
    dump(features/'report.json',report)
    with pytest.raises(ValueError):tool.admit(features,dataset)


def test_windows_source_identity_copies_every_rl_file(tmp_path,monkeypatch):
    relative='rl/src/soku_rl/rl/recurrent_action63.py'
    original=dict(files={relative.replace('/','\\'):sha256(tool.ROOT/relative)})
    monkeypatch.setitem(sys.modules,'event_bc',SimpleNamespace(identity=lambda:original))
    identity=tool.freeze_identity(tmp_path)
    assert relative in identity['files']
    assert not any('\\' in name for name in identity['files'])
    for name,digest in identity['files'].items():
        assert sha256(tmp_path/'code'/name)==digest
    tool.check_sources(identity)
