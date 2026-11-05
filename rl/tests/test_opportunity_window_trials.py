import copy
import gzip
import json
from pathlib import Path

import pytest

from opportunity_window_trials import analyze, first_window


def test_scan_evidence_requires_identical_pre_submission_state():
    s=dict(frame=600,segment=1,action=0,frame_flags=0x20,hitstop=0,sequence=0,subsequence=0)
    t=dict(s,frame=601,action=400,frame_flags=1)
    u=dict(t,frame=602,frame_flags=0x20)
    baseline=dict(command_start=600,states=[s,t,u,dict(s,frame=640)])
    row=dict(baseline,submit_age=1,successor='22B',recipe_tap=1,character=1,
        actual_submission=601,submission_state=t,source='5B',condition_requested='whiff',
        events=[],contacts=[],states_sha256='test')
    assert first_window(baseline)==2
    assert analyze(row,baseline)['outcome']=='NO_ACCEPTANCE_OBSERVED'
    different=copy.deepcopy(row);different['states'][1]['action']=410
    with pytest.raises(RuntimeError,match='fixture differs'):analyze(different,baseline)


def test_reimu_ordinary_shot_is_not_marisa22b_skill_success():
    s=dict(frame=600,segment=1,action=400,frame_flags=0x20,hitstop=0,
           sequence=2,subsequence=0)
    baseline=dict(command_start=599,states=[dict(s,frame=599),s,dict(s,frame=640,action=0)])
    row=dict(baseline,submit_age=1,successor='22B',recipe_tap=1,character=0,
        actual_submission=600,submission_state=s,source='5B',condition_requested='whiff',
        events=[dict(kind='ACTION_TRANSITION',attacker_seat=0,frame=604,
                     action_before=400,action_after=402,accepted=True)],contacts=[],states_sha256='test')
    assert analyze(row,baseline)['accepted_action'] is None


def test_preserved_native_transition_matches_frame_boundary_state():
    base=Path(__file__).resolve().parents[1]/'runs/action-opportunities-20261020'
    summary=base/'window_results.json'
    if not summary.exists():pytest.skip('local native evidence not distributed in Git')
    result=json.loads(summary.read_text())
    count=0
    for folder,records in ((base/'windows2/run',json.loads((base/'windows2/run/report.json').read_text())['results']),
                           (base/'controller1/run',result['controller'])):
        cache={}
        for r in records:
            if r['accepted_action'] is None:continue
            if r['file'] not in cache:
                with gzip.open(folder/r['file'],'rt') as f:cache[r['file']]=json.load(f)
            row=next(x for x in cache[r['file']] if x['character']==r['character'])
            start=row.get('command_start',row.get('start'))
            at=next(s for s in row['states'] if s['frame']==start+r['accepted_age'])
            assert at['action']==r['accepted_action']
            count+=1
    assert count>0
