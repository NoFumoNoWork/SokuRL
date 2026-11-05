"""Situation-choice loss selection does not invent data or compress history."""
import copy
import numpy as np
import pytest

from soku_rl.policy.action63 import INDEX
from soku_rl.rl.danger_contract import FIGHTER_WIDTH
from soku_rl.rl.event_choice import objective_group, choice_episode, ChoiceMetrics, situation_keys


def label(frame=0, roles=None, continuation=False):
    return dict(group='attack', training_group='attack_no_contact', seat=0, frame=frame,
        attack_root='root', native_activation_frame=frame+2, acceptable_actions=[INDEX['5A']],
        attack_context=dict(root='root', token=[0,0,1], frame=frame+2,
            damage_combo_roles=[] if roles is None else roles,
            execution=dict(kind='CONTINUATION' if continuation else 'HEAD',
                parent_root='previous' if continuation else None, stage=2 if continuation else 1)))


def episode():
    contexts = [label(), label(4, ['FOLLOWUP']), None, label(12, continuation=True),
        dict(group='movement', training_group='movement', seat=0, frame=16,
             attack_root=None, acceptable_actions=[INDEX['6D']]), label(20, ['STARTER'])]
    targets = np.zeros((6,63),bool)
    for i,l in enumerate(contexts):
        if l is not None: targets[i,l['acceptable_actions']]=True
    actions = np.full(6,-1,np.int64)
    for i in np.flatnonzero(targets.any(1)): actions[i]=targets[i].argmax()
    obs=np.zeros((6,1481),np.float32)
    obs[:,8]=np.arange(6)*100
    return dict(obs=obs, valid=targets.any(1),acceptable_actions=targets,actions=actions,
        contexts=contexts,seat=0,phase=0,game_id='test',split='train')


def test_complete_partition_and_originals_unchanged():
    original=episode(); before=copy.deepcopy(original)
    selected=choice_episode(original)
    assert selected['obs'] is original['obs']
    assert len(selected['obs'])==6
    assert selected['valid'].tolist()==[True,False,False,False,True,True]
    assert selected['objective_counts']==dict(attack_initiation=2,deferred_native_followup=1,
        no_recorded_decision=1,deferred_execution_continuation=1,recorded_movement=1)
    assert selected['original_valid'].sum()==5 and selected['valid'].sum()==3
    for key in ('obs','valid','acceptable_actions','actions'):
        np.testing.assert_array_equal(original[key],before[key])
    assert selected['contexts']==original['contexts']


def test_natural_link_excluded_even_with_execution_head():
    assert objective_group(label(roles=['FOLLOWUP']))=='deferred_native_followup'
    assert objective_group(label(roles=['FOLLOWUP','STARTER']))=='deferred_native_followup'


def test_block_and_no_contact_do_not_become_negative_labels():
    x=label();x['training_group']='attack_block_contact'
    assert objective_group(x)=='attack_initiation'
    x['attack_context']['hp_damage']=0
    x['attack_context']['block_events']=0
    assert objective_group(x)=='attack_initiation'


def test_native_acceptance_is_not_substituted_for_decision_onset():
    original=episode()
    original['contexts'][0]['frame']=2
    with pytest.raises(ValueError,match='onset'):
        choice_episode(original)


@pytest.mark.parametrize('field',['seat','target','parent','missing'])
def test_bad_evidence_fails_not_neutral_fallback(field):
    original=episode()
    if field=='seat': original['contexts'][0]['seat']=1
    if field=='target': original['contexts'][0]['acceptable_actions']=[INDEX['6A']]
    if field=='parent': original['contexts'][0]['attack_context']['execution']['parent_root']='orphan'
    if field=='missing': original['contexts'][0]=None
    with pytest.raises(ValueError): choice_episode(original)


def test_charge_equivalence_and_future_outcomes_do_not_change_observations():
    original=episode()
    choices=[INDEX['hold2B_24'],INDEX['hold2B_48']]
    original['contexts'][0]['acceptable_actions']=choices
    original['acceptable_actions'][0]=False
    original['acceptable_actions'][0,choices]=True
    original['actions'][0]=-1
    first=choice_episode(original)
    original['contexts'][0]['attack_context']['hp_damage']=9999
    second=choice_episode(original)
    assert second['acceptable_actions'][0].sum()==2
    np.testing.assert_array_equal(first['obs'],second['obs'])
    np.testing.assert_array_equal(first['valid'],second['valid'])


def test_metrics_and_contexts_use_actual_selected_rows_only():
    selected=choice_episode(episode());scores=ChoiceMetrics()
    logp=np.full((6,63),-np.log(63),np.float32)
    scores.add(selected,logp)
    result=scores.result()
    assert result['labels']==3
    assert sum(g['labels'] for g in result['groups'].values())==3
    assert result['nll']==pytest.approx(np.log(63),rel=1e-6)
    assert result['best_constant_accuracy']==pytest.approx(2/3)
    assert 'distance:0_50' in situation_keys(selected['obs'][0])
    changed=selected['obs'][0].copy();changed[8+FIGHTER_WIDTH]=200
    assert 'distance:200_400' in situation_keys(changed)
    with pytest.raises(ValueError,match='Unnormalized'):
        scores.add(selected,np.zeros((6,63)))
