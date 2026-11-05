import importlib.util
from pathlib import Path

from sokurl_platform.combat_capture import decode_event


def load_verifier():
    p=Path(__file__).resolve().parents[1]/'runs/provenance-v10-three-20261026/verify_creator.py'
    spec=importlib.util.spec_from_file_location('creator_test',p)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_v10_candidate_is_explicit_and_preserves_state_identity():
    values=[0]*52
    values[4]=5;values[7]=0x200;values[8]=801;values[30]=4;values[31]=10;values[32]=3
    values[10:15]=[19,0x100,3,0x4b1600,0x46eb6e]
    event=decode_event(values,version=10)
    assert event['lineage']=='CREATOR_CANDIDATE'
    assert event['attack_instance']==10 and event['source_state_instance']==19
    assert event['creator_instance']==3 and event['creator_address']==0x100


def test_v10_body_keeps_raw_state_and_contact_root_separate():
    values=[0]*52
    values[4]=1;values[6]=1;values[30]=1;values[31]=10;values[32]=1;values[35]=20
    values[17]=values[19]=0x3f800000;values[18]=0xffffffff
    event=decode_event(values,version=10)
    assert event['attack_instance']==10 and event['source_state_instance']==20


def test_creator_requires_static_proof_and_matching_verified_parent():
    module=load_verifier()
    class Verifier:
        def __init__(self,valid):self.valid=valid
        def site(self,ret,helper):return self.valid
    action=dict(kind='ACTION_TRANSITION',segment=1,attacker_seat=0,source_instance=1,
                independent_action_instance=10,action_after=410,attack_instance=10,lineage='DIRECT')
    parent=dict(kind='OBJECT_CREATED',segment=1,attacker_seat=0,source_instance=3,
                source_address=0x100,attack_instance=10,lineage='DIRECT')
    child=dict(kind='OBJECT_CREATED',segment=1,attacker_seat=0,source_instance=4,
               source_address=0x200,attack_instance=10,lineage='CREATOR_CANDIDATE',
               creator_address=0x100,creator_instance=3,creator_helper_return=0x46eb6e,creator_callsite=0x1234)
    for valid in (False,True):
        ledger=module.ProvenanceLedger(Verifier(valid))
        result=ledger.apply([action,parent,child])
        assert result[-1]['lineage']==('CREATOR_VERIFIED' if valid else 'CREATOR_CANDIDATE')
    ledger=module.ProvenanceLedger(Verifier(True))
    assert ledger.apply([action,dict(parent,source_address=0x300),child])[-1]['lineage']=='CREATOR_CANDIDATE'


def test_original_helper_stack_contract_and_negative_site():
    module=load_verifier()
    verifier=module.CreatorVerifier(Path(__file__).resolve().parents[2]/'th123_jp/th123.exe')
    assert not verifier.site(0x46eb70)
    assert verifier.site(0x4d59f7,0x59b70a)
    assert verifier.site(0x4d5c4c,0x59b70a)
    assert not verifier.site(0x4d59f7,0x46eb6e)
    assert verifier.site(0x4d82d5,0x46eb6e)
