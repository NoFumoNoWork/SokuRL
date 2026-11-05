"""Admission tests: no future-state actor labels, guessed neutral or time shifts."""
import copy
import pytest
from sokurl_platform.command_input import Keys
from soku_rl.policy.action63 import INDEX
from soku_rl.rl.event_dataset import candidates, label_game, recipe_receipt, whole_game_split, native_target_matches


class FiniteSource:
    def program(self, entry):
        return (Keys(5,'A',1,1),Keys(5,'',1,1))


def game(frame=0):
    rows=[]
    for f in range(12):
        states=[dict(frame=f,segment=1,facing=1,action=0,hitstop=0,frame_flags=0) for _ in (0,1)]
        entry=dict(frame=frame,command='5A',ppo_mapping=dict(exact_action=INDEX['5A']))
        rows.append(dict(frame=f,states=states,source_intents=[[entry] if f==frame else [],[]],
            consumed=[(0,0,int(f==frame),0,0,0,0,0),(0,)*8],proposal_consumed=[True,True],events=[]))
    node=dict(frame=frame,native_frame=frame+1,seat=0,category='attack',decision_id='root',action_id=300)
    return dict(game_id='fixture',records=rows,index=dict(decisions=[node],combos=[]))


def test_exact_program_and_native_root_are_both_required():
    g=game();r=label_game(g,FiniteSource())
    assert len(r['labels'])==1
    assert r['labels'][0]['frame']==0 and r['labels'][0]['native_activation_frame']==1
    assert r['labels'][0]['future_metadata_policy_input'] is False
    g['index']['decisions']=[]
    assert not label_game(g,FiniteSource())['labels']


def test_off_grid_is_phase_aligned_without_shifting_or_neutralizing():
    label=label_game(game(1),FiniteSource())['labels'][0]
    assert label['frame']==1 and label['policy_phase']==1 and label['native_activation_frame']==2
    g=game();g['records'][0]['source_intents'][0][0]=dict(frame=0,command=None)
    assert not label_game(g,FiniteSource())['labels']


@pytest.mark.parametrize('frame',[0,1,2,3])
def test_all_four_phases_keep_the_exact_preoperation_frame(frame):
    labels=label_game(game(frame),FiniteSource())['labels']
    assert len(labels)==1 and labels[0]['frame']==frame and labels[0]['policy_phase']==frame


def test_consumption_mismatch_and_passive_state_are_masked():
    g=game();g['records'][0]['proposal_consumed'][0]=False
    assert not label_game(g,FiniteSource())['labels']
    g=game();g['records'][0]['states'][0]['action']=50
    assert not label_game(g,FiniteSource())['labels']


def test_character_mask_and_shared_game_split():
    assert candidates(dict(command='421B'),1)==[]
    assert candidates(dict(command='421B'),0)==[INDEX['421B']]
    assert whole_game_split('same-game')==whole_game_split('same-game')


def test_future_receipt_changes_validity_not_onset():
    g=game();r=label_game(g,FiniteSource())
    g['records'][2]['consumed'][0]=(1,0,0,0,0,0,0,0)
    assert not label_game(g,FiniteSource())['labels']
    assert r['labels'][0]['frame']==0


def test_two_sources_same_recipe_are_not_two_labels():
    g=game();g['records'][0]['source_intents'][0]*=2
    assert len(label_game(g,FiniteSource())['labels'])==1


def test_hitstop_alone_is_not_proof_of_unusable_input():
    g=game();g['records'][0]['states'][0]['hitstop']=1
    assert len(label_game(g,FiniteSource())['labels'])==1


def test_old_motion_buffer_cannot_turn_a_5a_label_into_a_skill():
    g=game();g['index']['decisions'][0]['action_id']=520
    assert not label_game(g,FiniteSource())['labels']


def test_default_marisa_source_mapping_not_card_id_order():
    assert native_target_matches(INDEX['236B'],dict(action_id=560))
    assert native_target_matches(INDEX['214C'],dict(action_id=500))
    assert native_target_matches(INDEX['22B'],dict(action_id=542))
    assert not native_target_matches(INDEX['236B'],dict(action_id=500))


def test_audit_does_not_change_admission_or_create_default_five_a():
    g=game()
    plain=label_game(g,FiniteSource())
    audited=label_game(g,FiniteSource(),audit=True)
    assert audited['labels']==plain['labels'] and audited['counts']==plain['counts']
    assert audited['audit']['source_commands']=={'5A':1}
    g['records'][0]['source_intents'][0][0]=dict(frame=0,command=None)
    unknown=label_game(g,FiniteSource(),audit=True)
    assert unknown['labels']==[]
    assert unknown['audit']['source_commands']=={'<UNMAPPED>':1}
    assert unknown['audit']['native_attacks'][0]['admitted_command'] is None
