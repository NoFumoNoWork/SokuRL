import copy,hashlib,json
from types import SimpleNamespace
import pytest
from export_action_input_receipts import input_receipt

def fixture():
    key=(0,0,1,0,0,0,0,0);entry=dict(frame=0,entry_id=7,helper='key_event',arguments=[4],source='@original/test',line=2)
    event=dict(kind='ACTION_TRANSITION',attacker_seat=0,attack_instance=9,action_after=300,accepted=True,frame=2,native_input_scope=4)
    rows=[dict(record=dict(frame=i,states=[dict(segment=1,facing=1),dict(segment=1,facing=-1)],consumed=[key,(0,)*8],proposal_consumed=[True,True],source_intents=[[entry] if i==0 else [],[]],events=[event] if i==1 else [])) for i in range(2)]
    label=dict(seat=0,frame=0,source_call=entry,native_activation_frame=2,command='5A',acceptable_commands=['5A'],evidence='fixture',receipt=dict(valid=True,start_frame=0,end_frame=2,input_sha256=hashlib.sha256(json.dumps((key,key)).encode()).hexdigest()))
    fact=dict(root='root',token=[1,0,9],frame=2,native_action=300);return rows,label,fact

def test_exact_segment_keeps_original_decision_and_consumed_suffix():
    rows,label,fact=fixture();x=input_receipt(label,fact,SimpleNamespace(row=lambda n:rows[n]));assert x['source_decision_frame']==0 and x['native_input_frame']==1 and x['native_activation_frame']==2;assert x['input_runs']==[dict(start=0,end_exclusive=2,keys=[0,0,1,0,0,0,0,0],facing=1)]

@pytest.mark.parametrize('change',['keys','unconsumed','segment','seat','root','source','activation'])
def test_invalid_identity_or_input_is_rejected(change):
    rows,label,fact=fixture()
    if change=='keys':rows[0]['record']['consumed'][0]=(0,)*8
    if change=='unconsumed':rows[0]['record']['proposal_consumed'][0]=False
    if change=='segment':rows[1]['record']['states'][0]['segment']=2
    if change=='seat':fact['token'][1]=1
    if change=='root':fact['token'][2]=10
    if change=='source':label['source_call']=dict(label['source_call'],entry_id=8)
    if change=='activation':fact['frame']=3
    with pytest.raises(ValueError):input_receipt(label,fact,SimpleNamespace(row=lambda n:rows[n]))

@pytest.mark.parametrize('count',[1,2])
def test_missing_label_requires_unique_original_program_not_nearest(monkeypatch,count):
    import event_bc
    from soku_rl.policy.god import command_intents
    from soku_rl.rl import event_command_receipts,event_dataset
    from export_action_input_receipts import recover_missing
    rows,label,fact=fixture();entry=label['source_call'];rows[0]['record']['source_intents'][0]=[dict(entry,entry_id=i) for i in range(count)]
    monkeypatch.setattr(event_bc,'package',lambda _:None);monkeypatch.setattr(command_intents,'SourceCommandCompiler',lambda _:None)
    monkeypatch.setattr(event_command_receipts,'source_name',lambda _:('5A','fixture'))
    monkeypatch.setattr(event_command_receipts,'semantic_candidates',lambda *_:[5]);monkeypatch.setattr(event_dataset,'native_target_matches',lambda *_:True)
    monkeypatch.setattr(event_command_receipts,'actual_source_receipt',lambda *_:dict(valid=True,start_frame=0,end_frame=2))
    reader=SimpleNamespace(row=lambda n:rows[n],manifest=dict(frames=2))
    if count==1:assert recover_missing(fact,reader)['frame']==0
    else:
        with pytest.raises(ValueError,match='not unique'):recover_missing(fact,reader)
