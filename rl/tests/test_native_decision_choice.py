"""Execution links cannot silently exclude independent command supervision."""
import copy
import numpy as np
import pytest

from test_event_choice import label,episode
from test_recurrent_action63 import model,obs
from test_event_choice_checkpoint import saved
from train_event_choice import initialize_weights,selected_label_count
from soku_rl.rl.event_choice import (objective_group,objective_schema,choice_episode,
    SCHEMA,CORRECTED_SCHEMA)
from soku_rl.rl.event_choice_checkpoint import read_recovery
from soku_rl.rl.recurrent_action63 import SequenceActorBC
from soku_rl.rl.ppo import parameter_hash
from soku_rl.policy.action63 import INDEX


@pytest.mark.parametrize('roles',[[],['STARTER']])
def test_recorded_skill_decision_not_excluded_by_execution_link(roles):
    item=label(roles=roles,continuation=True)
    item['acceptable_actions']=[INDEX['236B']]
    original=copy.deepcopy(item)
    assert objective_group(item,'execution_heads')=='deferred_execution_continuation'
    assert objective_group(item,'native_decisions')=='attack_decision'
    assert item==original


@pytest.mark.parametrize('roles',[['FOLLOWUP'],['FOLLOWUP','STARTER']])
def test_native_damage_followup_still_deferred(roles):
    assert objective_group(label(roles=roles,continuation=True),'native_decisions')=='deferred_native_followup'


def test_corrected_objective_preserves_all_time_original_targets_and_facts():
    original=episode();before=copy.deepcopy(original)
    selected=choice_episode(original,'native_decisions')
    assert selected['valid'].tolist()==[True,False,False,True,True,True]
    assert selected['objective_counts']==dict(attack_decision=3,deferred_native_followup=1,
        no_recorded_decision=1,recorded_movement=1)
    assert selected['obs'] is original['obs']
    for key in ('obs','valid','actions','acceptable_actions'):
        np.testing.assert_array_equal(original[key],before[key])
    assert original['contexts']==before['contexts']
    assert selected['original_valid'].sum()==5
    assert objective_schema('execution_heads')==SCHEMA
    assert objective_schema('native_decisions')==CORRECTED_SCHEMA
    with pytest.raises(ValueError):objective_group(label(),'guess_missing_labels')


def test_charge_equivalence_survives_continuation_selection():
    original=episode();choices=[INDEX['22holdC_24'],INDEX['22holdC_48']]
    original['contexts'][3]['acceptable_actions']=choices
    original['acceptable_actions'][3]=False
    original['acceptable_actions'][3,choices]=True
    original['actions'][3]=-1
    selected=choice_episode(original,'native_decisions')
    assert selected['valid'][3]
    assert set(np.flatnonzero(selected['acceptable_actions'][3]))==set(choices)


def test_policy_warmstart_exact_new_optimizer_and_no_training_counter_import(tmp_path):
    source=model();bc=SequenceActorBC(source,coefficient=1,learning_rate=.001)
    bc.step(np.stack([obs()]*4),np.full(4,INDEX['236B']),np.ones(4,bool),
            np.array([1,0,0,0],np.float32))
    source._n_updates=77;source.num_timesteps=123
    checkpoint=tmp_path/'source.zip';source.save(checkpoint)
    target=model();assert parameter_hash(target.policy)!=parameter_hash(source.policy)
    receipt=initialize_weights(target,checkpoint)
    assert receipt['parameter_hash']==parameter_hash(target.policy)==parameter_hash(source.policy)
    assert target._n_updates==target.num_timesteps==0
    assert not target.policy.optimizer.state
    new_bc=SequenceActorBC(target,coefficient=1,learning_rate=.001)
    assert new_bc.updates==0 and not new_bc.optimizer.state


def test_legacy_recovery_cannot_silently_enter_new_objective(tmp_path):
    _,_,config,_,receipt=saved(tmp_path)
    config['schema']=CORRECTED_SCHEMA
    with pytest.raises(ValueError,match='contract changed'):read_recovery(receipt,config)


def test_epoch_count_accepts_distinct_supported_objective_group_names():
    assert selected_label_count(dict(counts={'train:attack_initiation':2,
        'train:recorded_movement':1,'train:deferred_native_followup':8}),'train')==3
    assert selected_label_count(dict(counts={'train:attack_decision':5,
        'train:recorded_movement':1,'train:deferred_native_followup':8}),'train')==6
