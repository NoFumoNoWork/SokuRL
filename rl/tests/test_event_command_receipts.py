import copy

from soku_rl.rl.event_command_receipts import convert_game,helper_parameter,source_name


class FiniteHelper:
    def frames(self,helper,parameter,facing,front,requested):
        assert helper=='key_event2' and parameter==(3,4)
        return ((1,0,1,0,0,0,0,0),(1,0,1,0,0,0,0,0),(0,)*8)


def fixture():
    entry=dict(helper='key_event2',arguments=[4,3],requested=[0]*10,is_dir_front=True,
               facing=1,frame=0,input_delay=0,command='tap6A',entry_id=10)
    records=[]
    for f in range(10):
        keys=(1,0,1,0,0,0,0,0) if f<2 else (0,)*8
        records.append(dict(frame=f,states=[dict(frame=f,segment=1,action=301,facing=1)]*2,
            source_intents=[[entry] if f==0 else [],[]],consumed=[keys,(0,)*8],proposal_consumed=[True,True]))
    node=dict(frame=3,native_frame=4,seat=0,category='attack',decision_id='root',action_id=302)
    return dict(game_id='test',source_sha256='hash',records=records,index=dict(decisions=[node]))


def test_real_helper_receipt_and_native_target_admit_tap_without_canonical_identity():
    result=convert_game(fixture(),FiniteHelper())
    assert len(result['labels'])==1
    row=result['labels'][0]
    assert row['command']=='6A' and row['frame']==0 and row['native_activation_frame']==4
    assert row['canonical_counterfactual_acceptance']=='NOT_TESTED'


def test_wrong_target_or_wrong_actual_input_is_not_replaced_by_five_a():
    game=fixture();game['index']['decisions'][0]['action_id']=300
    result=convert_game(game,FiniteHelper());assert result['labels']==[]
    assert result['native_attacks'][0]['labeled'] is False
    game=fixture();game['records'][0]['consumed'][0]=(0,)*8
    assert convert_game(game,FiniteHelper())['labels']==[]


def test_no_future_observation_shift_or_unbounded_acceptance_search():
    game=fixture();game['index']['decisions'][0].update(frame=6,native_frame=7)
    assert convert_game(game,FiniteHelper())['labels']==[]
    assert fixture()['records'][0]['states'][0]['frame']==0


def test_source_metadata_must_match_real_arguments():
    game=fixture();game['records'][0]['source_intents'][0][0]['command']='5A'
    import pytest
    with pytest.raises(ValueError,match='SOURCE_NAME_MISMATCH'):convert_game(game,FiniteHelper())


def test_helper_argument_order_not_changed_to_a_different_direction():
    entry=fixture()['records'][0]['source_intents'][0][0]
    assert helper_parameter(entry)==(3,4)
    assert source_name(entry)[0]=='tap6A'
    entry=copy.deepcopy(entry);entry['helper']='unknown';entry['arguments']=[]
    assert source_name(entry)[0] is None


def test_stale_candidate_id_cannot_override_source_command():
    game=fixture()
    entry=game['records'][0]['source_intents'][0][0]
    entry['ppo_mapping']=dict(exact_action=5,candidate_action=5)
    result=convert_game(game,FiniteHelper())
    assert result['labels'][0]['command']=='6A'


def test_equally_plausible_repeated_source_launches_stay_ambiguous():
    game=fixture()
    entry=copy.deepcopy(game['records'][0]['source_intents'][0][0]);entry['frame']=3;entry['entry_id']=11
    game['records'][3]['source_intents'][0].append(entry)
    for f in (3,4):game['records'][f]['consumed'][0]=(1,0,1,0,0,0,0,0)
    game['index']['decisions'][0].update(frame=4,native_frame=5)
    # Both genuine pulses fit the2F acceptance interval; neither is invented
    # as the uniquely responsible source of this one accepted native attack.
    result=convert_game(game,FiniteHelper())
    assert result['labels']==[]
    assert [o['status'] for o in result['operations']]==['MULTIPLE_SOURCE_ONSETS_FOR_ONE_ROOT']*2
