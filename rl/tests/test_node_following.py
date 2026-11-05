"""Full original-main rendezvous tests with explicitly SYNTHETIC feedback."""
import pytest

from soku_rl.env.encoding import encode_action,decode_action
from soku_rl.env.observation.shared_native import SCHEMA,assemble_shared
from soku_rl.policy.god.continuous import ContinuousSourceTeacher,ExecutionReceipt
from soku_rl.policy.god.node_following import NodeFollowingTeacher,adapted_main,SCRIPT
from soku_rl.policy.god.source_adapter import split_loop
from test_teacher_continuous import teacher,MASK
from test_teacher_shared_native import native_example,public_example


def make(routed=True,seed=17):
    template=teacher()
    cls=NodeFollowingTeacher if routed else ContinuousSourceTeacher
    return cls(template.package,SCRIPT,seed,template.interface,initial_action=template.initial_action,
               allow_hitstop_replan=True)


def state(frame,node='far_a',*,enemy=150,threat=False):
    native=native_example(frame)
    for p in native.players:
        p.update(fflags=0,aflags=0,objects=(),obj_n=0,keys=(0,)*10,xspeed=0,yspeed=0)
    native.players[0].update(char=1,act=301 if node=='far_a' else 321,hitstop=2,y=0,dir=1)
    native.players[1].update(char=0,act=enemy,y=0)
    if threat:native.players[1]['aflags']=32768
    return assemble_shared(public_example(native),native,public_frame=frame)


def drive(actor,node,choice='ORIGINAL',*,feedback=False):
    rows=[];previous=None
    for frame in range(12):
        packet=state(frame,node,enemy=220 if feedback and frame>=2 else 150)
        response=actor.query(packet,schema=SCHEMA,legal_actions=MASK,trusted_boundary=frame==0,
            receipt=None if previous is None else ExecutionReceipt(frame-1,previous,1,frame-1,True))
        if response['reason']=='SOURCE_NODE_CHOICE_REQUIRED':
            offer=response['node_offer'];assert actor.pending is None
            response=actor.resolve_node(offer['token'],choice)
        label=response.get('execution_label',response['training_label'])
        assert label is not None,response
        rows.append(dict(frame=frame,keys=decode_action(actor.interface.command(label)).inputs,
                         execution_label=label))
        previous=label
        if actor.pending['done']:break
    return rows


@pytest.mark.parametrize('node',['far_a','aaa'])
@pytest.mark.parametrize('seed',[0,1,2,17,99])
def test_full_main_original_selection_output_rng_equivalence(node,seed):
    original=make(False,seed);routed=make(seed=seed)
    a=drive(original,node);b=drive(routed,node)
    assert a==b
    assert original.api.random_state==routed.api.random_state
    assert routed.counts['node_resolutions']==1
    assert original.counts['observations']==routed.counts['observations']
    assert all(r['training_label'] is None for r in routed.trace)


@pytest.mark.parametrize('node,choice',[
    ('far_a','6A'),('far_a','3A'),('aaa','WAIT4_THEN_3A_OR_5A'),('aaa','5C')])
def test_student_branch_same_plan_real_receipts_not_fake_acceptance(node,choice):
    actor=make();rows=drive(actor,node,choice)
    assert actor.serial==1 and actor.counts['invalidations']==0
    record=actor.report()['node_history'][0]
    assert record['selection']==choice
    assert record['recommendation'] in ('6A','3A','5C','WAIT4_THEN_3A_OR_5A',None)
    assert actor.counts['accepted']==0
    assert actor.counts['node_offers']==1
    if choice=='WAIT4_THEN_3A_OR_5A':
        assert [r['keys'] for r in rows[:4]]==[(0,)*8]*4
        assert rows[4]['keys']==(1,1,1,0,0,0,0,0)


@pytest.mark.parametrize('node',['far_a','aaa'])
def test_outside_choice_discards_runner_then_new_plan_with_memory(node):
    actor=make()
    offer=actor.query(state(0,node),schema=SCHEMA,trusted_boundary=True,legal_actions=MASK)['node_offer']
    before=actor.serial
    rejected=actor.resolve_node(offer['token'],'236B')
    assert rejected['training_label'] is rejected['execution_label'] is None
    assert actor.runner is actor.pending is None
    actual=actor.interface.action(encode_action((0,1,0,0,0,0,0,0)))
    waiting=actor.query(state(1,node),schema=SCHEMA,
        receipt=ExecutionReceipt(0,actual,1,0,True),trusted_boundary=False,legal_actions=MASK)
    assert waiting['execution_label'] is None
    response=actor.query(state(2,node),schema=SCHEMA,
        receipt=ExecutionReceipt(1,actual,1,1,True),trusted_boundary=True,legal_actions=MASK)
    assert response['reason']=='SOURCE_NODE_CHOICE_REQUIRED'
    assert actor.serial==before+1 and actor.counts['observations']==3
    assert actor.memory[b'old_bt']==2


def test_current_feedback_after_wait_selects_suffix():
    actor=make();normal=drive(actor,'aaa','WAIT4_THEN_3A_OR_5A')
    changed=drive(make(),'aaa','WAIT4_THEN_3A_OR_5A',feedback=True)
    assert normal[:4]==changed[:4]
    assert normal[4]['keys'][:2]==(1,1) and changed[4]['keys'][:2]==(0,0)


@pytest.mark.parametrize('seed',[0,1,2,17,99])
def test_alternative_c_second_draw_executes_in_lua_without_reentrant_env(seed):
    actor=make(seed=seed)
    offer=actor.query(state(0,'aaa'),schema=SCHEMA,trusted_boundary=True,legal_actions=MASK)['node_offer']
    rng_before=actor.api.random_state
    row=actor.resolve_node(offer['token'],'5C')
    assert row['execution_label'] is not None and actor.pending is not None
    assert decode_action(actor.interface.command(row['execution_label'])).inputs==(0,0,0,0,1,0,0,0)
    record=actor.report()['node_history'][0]
    if offer['original_second'] is None:
        assert record['selected_branch_extra_draw'] in (1,2)
        assert actor.api.random_state==((214013*rng_before+2531011)&0xFFFFFFFF)
    else:
        assert actor.api.random_state==rng_before


def test_unresolved_node_no_time_advance_and_stale_token_rejected():
    actor=make()
    response=actor.query(state(0),schema=SCHEMA,trusted_boundary=True,legal_actions=MASK)
    token=response['node_offer']['token']
    with pytest.raises(ValueError,match='resolve'):actor.query(state(1),schema=SCHEMA)
    assert actor.frame==0 and actor.counts['observations']==1
    with pytest.raises(ValueError,match='stale'):actor.resolve_node(token+1,'6A')
    with pytest.raises(ValueError,match='stale'):actor.resolve_node(True,'6A')
    actor.resolve_node(token,'6A')
    with pytest.raises(ValueError,match='stale'):actor.resolve_node(token,'6A')


def test_early_input_cannot_advance_teacher_wait_without_matching_receipt():
    actor=make()
    response=actor.query(state(0,'aaa'),schema=SCHEMA,trusted_boundary=True,legal_actions=MASK)
    response=actor.resolve_node(response['node_offer']['token'],'WAIT4_THEN_3A_OR_5A')
    actual=actor.interface.action(encode_action((1,1,1,0,0,0,0,0)))
    assert actual!=response['execution_label']
    blocked=actor.query(state(1,'aaa'),schema=SCHEMA,
        receipt=ExecutionReceipt(0,actual,1,0,True),trusted_boundary=False,legal_actions=MASK)
    assert blocked['execution_label'] is None
    assert actor.last_reconciliation['reason']=='STUDENT_DIVERGED'
    assert actor.runner is None


def test_higher_priority_original_guard_not_bypassed():
    original=make(False);routed=make()
    a=original.query(state(0,threat=True),schema=SCHEMA,trusted_boundary=True,legal_actions=MASK)
    b=routed.query(state(0,threat=True),schema=SCHEMA,trusted_boundary=True,legal_actions=MASK)
    assert a['training_label']==b['execution_label']
    assert routed.waiting_node is None and not routed.node_history


def test_only_three_seams_changed_in_full_main():
    actor=make()
    original,_=split_loop(actor.package.files[SCRIPT],b'main',b'teacher_decide')
    new=adapted_main(actor.package.files[SCRIPT])
    assert len(original.splitlines())==len(new.splitlines())
    assert [i for i,(a,b) in enumerate(zip(original.splitlines(),new.splitlines()),1) if a!=b]==[1813,1929,1936]
    with pytest.raises(ValueError,match='unreviewed'):adapted_main(actor.package.files[SCRIPT]+b'\n')


def test_recommendation_never_relabelled_as_student_choice():
    actor=make()
    offer=actor.query(state(0),schema=SCHEMA,trusted_boundary=True,legal_actions=MASK)['node_offer']
    original=offer['recommendation']
    alternative=next(c for c in offer['candidates'] if c!=original)
    response=actor.resolve_node(offer['token'],alternative)
    assert response['teacher_recommendation']==original
    assert response['followed_choice']==alternative
    assert response['training_label'] is None and response['execution_label'] is not None
    assert offer['status']=='OFFERED'  # immutable caller snapshot
    assert actor.report()['valid_label_fraction']==0
    assert actor.report()['counts']['execution_candidates']>0
    assert 'labels' not in actor.report()['counts']


def test_two_instances_do_not_share_pending_nodes_or_choice_state():
    a,b=make(),make()
    x=a.query(state(0),schema=SCHEMA,trusted_boundary=True,legal_actions=MASK)
    y=b.query(state(0),schema=SCHEMA,trusted_boundary=True,legal_actions=MASK)
    a.resolve_node(x['node_offer']['token'],'6A')
    assert b.waiting_node['status']=='OFFERED' and b.pending is None
    b.resolve_node(y['node_offer']['token'],'3A')
    assert a.pending['candidate']!=b.pending['candidate']


def test_selected_input_mask_and_unconsumed_receipt_still_fail_closed():
    actor=make()
    offer=actor.query(state(0),schema=SCHEMA,trusted_boundary=True,legal_actions=(False,)*90)['node_offer']
    blocked=actor.resolve_node(offer['token'],'6A')
    assert blocked['reason']=='MASKED_OR_UNREPRESENTABLE_INPUT'
    assert actor.runner is None and actor.pending is None
    actor=make()
    offer=actor.query(state(0,'aaa'),schema=SCHEMA,trusted_boundary=True,legal_actions=MASK)['node_offer']
    selected=actor.resolve_node(offer['token'],'WAIT4_THEN_3A_OR_5A')
    blocked=actor.query(state(1,'aaa'),schema=SCHEMA,
        receipt=ExecutionReceipt(0,selected['execution_label'],1,None,False),
        trusted_boundary=False,legal_actions=MASK)
    assert blocked['execution_label'] is None and actor.runner is None
    assert actor.last_reconciliation['reason']=='INPUT_CONSUMPTION_UNPROVEN'
