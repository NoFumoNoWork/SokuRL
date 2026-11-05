"""Exact next-update recovery, bounded storage and failed publication controls."""
import copy
import json

import numpy as np
import pytest
import torch

from test_recurrent_action63 import model,obs
from soku_rl.policy.action63 import INDEX
from soku_rl.rl.event_choice_checkpoint import FIELDS,save_recovery,read_recovery
from soku_rl.rl.recurrent_action63 import Action63RecurrentPPO,SequenceActorBC,CONTRACT
from soku_rl.rl.settlement_labels import sha256
from soku_rl.rl.ppo import parameter_hash


def step(bc):
    x=np.stack([obs(1)]*4);x[:,8]=[0,100,200,300]
    return bc.step(x,np.full(4,INDEX['5A'],np.int64),np.ones(4,bool),np.array([1,0,0,0],np.float32))


def saved(tmp_path):
    m=model();bc=SequenceActorBC(m,coefficient=1,learning_rate=.001)
    m.save(tmp_path/'initial.zip');result=step(bc)
    config=dict.fromkeys(FIELDS)
    config.update(schema='native_event_situation_choice_v1',contract=CONTRACT,
        training_games=['g1','g2'],validation_games=['v'],epochs=1,seed=17,smoke=False,
        device='cpu',learning_rate=.001,sequence_length=256,bc_coefficient=1)
    rng=np.random.default_rng(17)
    state=dict(epoch=1,next_game=1,order=['g1','g2'],online_loss=result['nll']*4,
        valid_total=4,gradient_norms=[result['gradient_norm']],epoch_seconds=.1,
        numpy_rng=rng.bit_generator.state,metrics=[],best=4.,
        best_checkpoint=dict(path=str((tmp_path/'initial.zip').resolve()),sha256=sha256(tmp_path/'initial.zip')))
    receipt=save_recovery(m,bc,tmp_path,config,1,state)
    return m,bc,config,state,receipt


def test_restore_next_update_is_bit_identical(tmp_path):
    m,bc,config,state,receipt=saved(tmp_path)
    path,recovered,metadata=read_recovery(receipt,config)
    restored=Action63RecurrentPPO.load(path,device='cpu')
    assert parameter_hash(restored.policy)==parameter_hash(m.policy)==metadata['policy_hash']
    next_bc=SequenceActorBC(restored,coefficient=1,learning_rate=.001)
    next_bc.optimizer.load_state_dict(recovered['optimizer']);next_bc.updates=recovered['updates']
    assert next_bc.updates==1 and recovered['next_game']==1
    assert recovered['order'][recovered['next_game']:]==['g2']
    rng=np.random.default_rng();rng.bit_generator.state=recovered['numpy_rng']
    assert rng.integers(100000)==np.random.default_rng(17).integers(100000)
    a,b=step(bc),step(next_bc)
    assert a==b and next_bc.updates==bc.updates==2
    for name,value in m.policy.state_dict().items():
        assert torch.equal(value,restored.policy.state_dict()[name])


def test_only_two_model_slots_and_no_silent_hash_fallback(tmp_path):
    m,bc,config,state,receipt=saved(tmp_path)
    save_recovery(m,bc,tmp_path,config,2,state)
    save_recovery(m,bc,tmp_path,config,3,state)
    assert len(list((tmp_path/'recovery').glob('*.zip')))==2
    assert len(list((tmp_path/'recovery').glob('*.pt')))==2
    path,_,meta=read_recovery(receipt,config)
    assert meta['generation']==3
    path.write_bytes(path.read_bytes()+b'corrupt')
    with pytest.raises(ValueError,match='hash mismatch'):
        read_recovery(receipt,config)


def test_contract_and_cursor_tampering_are_rejected(tmp_path):
    _,_,config,_,receipt=saved(tmp_path)
    changed=copy.deepcopy(config);changed['seed']=123
    with pytest.raises(ValueError,match='contract'):
        read_recovery(receipt,changed)
    metadata=json.loads(receipt.read_text());metadata['next_game']=2
    receipt.write_text(json.dumps(metadata))
    with pytest.raises(ValueError,match='cursor'):
        read_recovery(receipt,config)


def test_publication_failure_keeps_previous_committed_slot(tmp_path,monkeypatch):
    import soku_rl.rl.event_choice_checkpoint as store
    m,bc,config,state,receipt=saved(tmp_path)
    original=store.atomic_json
    def fail_latest(path,value):
        if path.name=='latest.json':raise OSError('simulated interruption')
        return original(path,value)
    monkeypatch.setattr(store,'atomic_json',fail_latest)
    with pytest.raises(OSError,match='interruption'):
        save_recovery(m,bc,tmp_path,config,2,state)
    _,_,meta=read_recovery(receipt,config)
    assert meta['generation']==1
