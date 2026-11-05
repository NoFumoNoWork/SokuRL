from soku_rl.policy.god.strategy_probe import StrategyTrace,ppo_mapping
from soku_rl.policy.action63 import INDEX


def test_multiple_helpers_and_nested_choices_share_one_root_strategy():
    metadata=dict(branches=[dict(branch_id=1,root=True,line=10),dict(branch_id=2,root=False,line=20)])
    emitted=[];trace=StrategyTrace(0,metadata,emitted.append)
    trace.begin_frame(10,{f:dict(frame=f,digest=str(f)) for f in range(1,11)})
    trace.callback('LOOP',0);trace.callback('BRANCH',1)
    owner=trace.strategy_id
    trace.plan['helper_calls'].append(dict(command='5A',frame=10))
    trace.begin_frame(16,{f:dict(frame=f,digest=str(f)) for f in range(7,17)})
    trace.callback('BRANCH',2)
    trace.plan['helper_calls'].append(dict(command='623B',frame=16))
    assert trace.strategy_id==owner and not emitted
    trace.begin_frame(20,{f:dict(frame=f,digest=str(f)) for f in range(11,21)})
    trace.callback('LOOP',0)
    assert len(emitted)==1 and len(emitted[0]['helper_calls'])==2
    assert [x['frame'] for x in emitted[0]['pre_choice_states']]==[10,7,4,1]
    assert emitted[0]['nested_choices'][0]['frame']==16
    assert emitted[0]['helper_calls'][1]['ppo']['exact_action']==INDEX['623B']


def test_repeated_same_branch_is_marked_not_asserted_independent():
    out=[];trace=StrategyTrace(0,dict(branches=[dict(branch_id=1,root=True)]),out.append)
    for f in (0,4):
        trace.begin_frame(f,{f:dict(frame=f)})
        trace.callback(b'LOOP',0);trace.callback(b'BRANCH',1)
    trace.close('END')
    assert not out[0]['same_branch_as_previous'] and out[1]['same_branch_as_previous']
    assert out[1]['ppo_strategy_mapping']=='COMPOUND_PLAN_NOT_ASSUMED_SINGLE_ACTION'


def test_vocab_mapping_does_not_fabricate_duration_or_program_equivalence():
    assert ppo_mapping(dict(command='623B'))['exact_action']==INDEX['623B']
    assert ppo_mapping(dict(command='tap6B'))['status']=='INTENT_ONLY_NOT_EXECUTION_EQUIVALENCE'
    hold=ppo_mapping(dict(command='hold2B'))
    assert hold['status']=='DURATION_REQUIRED' and len(hold['candidates'])==2
    assert ppo_mapping(dict(command='421B'))['exact_action'] is None


def test_root_requires_actual_main_entry_not_helper():
    import pytest
    trace=StrategyTrace(0,dict(branches=[dict(branch_id=1,root=True)]),lambda p:None)
    with pytest.raises(RuntimeError,match='pre-choice'):trace.callback('BRANCH',1)
