"""No key-state fallback; explicit source effects and conservative execution proof."""
import copy
import numpy as np
import pytest

from soku_rl.env.encoding import decode_action
from soku_rl.policy.god.command_intents import intent_catalog
from soku_rl.policy.god.executed_intents import RecordedGodActor
from soku_rl.policy.god.runtime import GodActor
from soku_rl.policy.god.shared_native import SharedNativeAPI
from soku_rl.rl.cross_teaching import OriginalGodPolicy
from soku_rl.rl.delayed_commands import source_window_label
from test_teacher_continuous import teacher

def window():
    return [dict(frame=i,states=[dict(frame=i,segment=1,facing=1,action=0,hitstop=0)]*2,
        source_intents=[[],[]],consumed=[(0,)*8]*2,proposal_consumed=[True,True],
        helper_active=[False,False],helper_unknown=[False,False],active_plan_ids=[[],[]]) for i in range(4)]

def label(rows):return source_window_label(rows,0,dict(frame=4))
def choice(name):return next(i for i,e in enumerate(intent_catalog()) if e['name']==name)

@pytest.mark.parametrize('inputs',[(0,)*8,(-1,0,0,0,0,0,0,0),(1,0,0,0,0,1,0,0)])
def test_no_source_never_supervises_current_direction_or_idle(inputs):
    rows=window()
    for r in rows:r['consumed']=[inputs]*2
    result=label(rows)
    assert not result['valid'] and result['action'] is None
    assert result['reason']=='NO_PROVEN_SOURCE_INTENT_FALLBACK_DISABLED'

def test_unknown_or_changed_plan_never_becomes_continue():
    rows=window()
    for r in rows:r.update(helper_active=[True,False],active_plan_ids=[[7],[]])
    assert label(rows)['valid'] and label(rows)['command']==choice('CONTINUE')
    rows[1]['helper_unknown'][0]=True
    assert not label(rows)['valid']
    rows[1]['helper_unknown'][0]=False;rows[2]['active_plan_ids']=[[8],[]]
    assert not label(rows)['valid']
    rows[2]['active_plan_ids']=[[7],[]];rows[0]['helper_active'][0]=False
    assert not label(rows)['valid']

def test_input_disagreement_and_missing_evidence_mask_real_helper():
    rows=window();rows[0]['source_intents'][0]=[dict(helper='lvr623',choice=choice('623B'),frame=0)]
    assert label(rows)['valid']
    rows[2]['proposal_consumed'][0]=False
    assert label(rows)['reason']=='INPUT_SUBMISSION_SAMPLE_MISMATCH'
    del rows[2]['proposal_consumed']
    assert label(rows)['reason']=='MISSING_INPUT_EXECUTION_EVIDENCE'

def test_legacy_raw_effect_cannot_be_trusted_from_final_keys():
    rows=window();rows[0]['source_intents'][0]=[dict(helper='key_on',choice=choice('6move'),frame=0)]
    assert label(rows)['reason']=='LEGACY_INPUT_EFFECT_NOT_CAPTURED'

def make_actor(recorded=True):
    pinned=teacher();policy=OriginalGodPolicy(pinned.package,'01_marisa_main.ai').policy
    actor=(RecordedGodActor if recorded else GodActor)(policy,17,api_type=SharedNativeAPI)
    actor.lua.execute(pinned.package.files['function_command.txt'])
    actor.lua.execute(pinned.package.files['def_clc.lua'])
    g=actor.lua.globals()
    g[b'my_dir']=1;g[b'is_dir_front']=True
    for i,name in enumerate(('ACT_UP','ACT_DOWN','ACT_LEFT','ACT_RIGHT','ACT_A','ACT_B','ACT_C','ACT_D','ACT_AB','ACT_BC')):
        g[name.encode()]=i
    if recorded:actor.install()
    actor.lua.globals()[b'RnI_B']=0;actor.lua.globals()[b'RnI_C']=0
    return actor

def runner(actor,body):
    return actor.lua.eval(('function() local co=coroutine.create(function() '+body+'''
        end);return function() local ok,e=coroutine.resume(co);if not ok then error(e) end
        return coroutine.status(co)=='dead' end end''').encode())()

def test_reset_source_is_release_and_wait_is_only_passive_feedback():
    actor=make_actor();actor.api.requested[3]=1;actor.api.applied[3]=1
    run=runner(actor,'key_resetEX();wait(3)')
    actor.record_frame=0;run();keys=actor.api.inputs();entries=actor.intents(keys)
    assert keys==(0,)*8 and len(entries)==1
    entry=entries[0]
    assert entry['helper']=='key_resetEX' and entry['choice']==choice('RELEASE')
    assert entry['requested'][3]==1 and not any(entry['requested_after'])
    assert {'wait','yield'}<={e['helper'] for e in actor.passive_events}
    assert not actor.stack and not actor.active_plan_ids(keys)
    rows=window();rows[0]['source_intents'][0]=entries
    result=label(rows)
    assert result['valid'] and result['command']==choice('RELEASE')
    for f in range(1,4):
        actor.entries=[];actor.record_frame=f
        done=run();actor.api.inputs()
    assert done

def test_reset_noop_and_partial_charged_reset_never_fake_neutral():
    actor=make_actor();actor.record_frame=0
    runner(actor,'key_reset()')();entries=actor.intents(actor.api.inputs())
    assert entries[0]['choice'] is None and entries[0]['reason']=='SOURCE_INPUT_NO_CHANGE'
    actor=make_actor();actor.api.requested[3]=actor.api.requested[5]=1
    actor.lua.globals()[b'RnI_B']=1;actor.record_frame=0
    runner(actor,'key_resetEX()')();entries=actor.intents(actor.api.inputs())
    assert entries[0]['requested_after'][5]==1 and entries[0]['choice'] is None
    rows=window();rows[0]['source_intents'][0]=entries
    assert not label(rows)['valid']

def test_same_frame_supersession_records_each_effect_without_relabeling_it():
    actor=make_actor();actor.record_frame=0
    runner(actor,'key_on(2);key_on(3)')();entries=actor.intents(actor.api.inputs())
    assert entries[0]['requested_after'][2]==1 and entries[0]['requested_after'][3]==0
    assert entries[0]['choice'] is None and entries[0]['reason']=='SOURCE_INPUT_EFFECT_SUPERSEDED_BEFORE_FLUSH'
    assert entries[1]['requested_after'][3]==1 and entries[1]['choice']==choice('6move')
    rows=window();rows[0]['source_intents'][0]=entries
    result=label(rows)
    assert result['valid'] and result['command']==choice('6move')

def test_different_delay_supersession_remains_masked():
    actor=make_actor();actor.record_frame=0
    runner(actor,'key_on(2);key_on(3)')();keys=actor.api.inputs()
    actor.entries[0]['input_delay']=1
    entries=actor.intents(keys);rows=window();rows[0]['source_intents'][0]=entries
    assert entries[0]['reason']=='SOURCE_INPUT_EFFECT_SUPERSEDED'
    assert not label(rows)['valid']

def test_passive_wrappers_preserve_original_helper_inputs_and_yield_timing():
    original=make_actor(False);recorded=make_actor(True)
    a=runner(original,'lvr623(5);wait(3);key_reset();yield()')
    b=runner(recorded,'lvr623(5);wait(3);key_reset();yield()')
    for frame in range(30):
        recorded.record_frame=frame;recorded.entries=[];recorded.passive_events=[]
        da,db=a(),b()
        assert da==db and original.api.inputs()==recorded.api.inputs()
        assert original.api.requested==recorded.api.requested
        if da:break
    else:raise AssertionError('helper did not finish')
