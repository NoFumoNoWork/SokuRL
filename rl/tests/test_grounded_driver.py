"""Offline driver contracts; never create a private game or run PPO."""
from copy import deepcopy
import json
from pathlib import Path
import random
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest
import torch

import train_grounded_ppo as driver


def episode(role, ordinal):
    seat = (role+ordinal) % 2
    match = {f'player_{seat}':dict(character=1),
             f'player_{1-seat}':dict(character=driver.ROLES[role]['character'])}
    return dict(learner_seat=seat, context=dict(grounded_role_index=role,
        grounded_role=driver.ROLES[role]['name'], grounded_episode_index=ordinal,
        match=match), outcome=f'p{seat+1}_win', episode=dict(r=1., l=100), frame=100)


def games_at(counts):
    return [episode(role, ordinal) for role, count in enumerate(counts) for ordinal in range(count)]


class Raw:
    def __init__(self, lanes):
        self.rng = np.random.default_rng(7)
        self.episode_context = [{} for _ in range(lanes)]
        self.lengths = np.zeros(lanes, dtype=int)
        self.calls = []

    def _reset_slots(self, seeds):
        for slot, seed in seeds.items():
            role = int(np.argmax(self.probabilities))
            seat = self.player
            self.episode_context[slot] = dict(world_seed=seed,
                opponent_seed=int(self.rng.integers(2**31)), match={
                    f'player_{seat}':dict(character=1),
                    f'player_{1-seat}':dict(character=driver.ROLES[role]['character'])})
            self.lengths[slot] = 0
            self.calls.append((slot, role, seat, seed))


def schedule(raw, games=(), target=100):
    return driver.FixedRoleStarts(raw, None, list(games), target, 123,
                                  opponents=list(range(4)), setups=list(range(4)))


def test_four_distinct_roles_start_and_balance_seats_with_deterministic_restart():
    raw = Raw(4)
    start = schedule(raw)
    start.reset({i:0 for i in range(4)})
    assert [x[1] for x in raw.calls] == [0,1,2,3]
    assert [x[2] for x in raw.calls] == [0,1,0,1]
    start.reset({0:999})
    assert raw.calls[-1][2] == 1
    assert raw.episode_context[0]['grounded_episode_index'] == 1
    restart = Raw(4)
    schedule(restart).reset({i:1234 for i in range(4)})
    assert restart.calls == raw.calls[:4]  # Incoming worker seed cannot scramble role seeds.


def test_final_role_terminal_suppresses_all_auto_resets_before_callback():
    games = games_at([24]*4)
    raw = Raw(4)
    start = schedule(raw, games)
    start.reset(dict.fromkeys(range(4),0))
    raw.curriculum.observe(raw.episode_context[0], {})
    assert start.stop_after_step and not raw.auto_reset
    before = list(raw.calls)
    with pytest.raises(RuntimeError, match='beyond'):
        start.reset({1:0})
    assert raw.calls == before
    # All terminals from the same native batch remain charged, despite the first quota.
    games += [episode(0,24), episode(2,24)]
    assert driver.active_roles(games,100) == (1,3)
    raw.lengths[:] = [100,57,100,42]
    discarded = start.discarded(games)
    assert [(r['role'],r['frames']) for r in discarded] == [('youmu_god',57),('marisa_passive',42)]
    tail = Raw(2)
    schedule(tail,games).reset({0:0,1:0})
    assert [x[1] for x in tail.calls] == [1,3]
    assert [x[2] for x in tail.calls] == [1,1]


def test_blocks_restore_four_lanes_and_bound_role_tail_to25():
    assert driver.block_target([],800) == 100
    uneven = games_at([25,25,25,3])
    assert driver.block_target(uneven,800) == 100
    assert driver.active_roles(uneven,100) == (3,)
    assert 25-driver.role_counts(uneven)[3] == 22
    complete = games_at([25]*4)
    assert driver.block_target(complete,800) == 200
    assert driver.active_roles(complete,200) == (0,1,2,3)
    assert driver.block_target(games_at([199]*4),800) == 800
    assert driver.active_roles(games_at([200]*4),800) == ()


@pytest.mark.parametrize('change', ['duplicate','seat','character','identity'])
def test_wrong_or_duplicated_completed_games_fail_closed(change):
    row = episode(1,0)
    if change == 'duplicate':
        rows = [row,deepcopy(row)]
    else:
        rows = [row]
        if change == 'seat': row['learner_seat'] = 0
        if change == 'character': row['context']['match']['player_0']['character'] = 16
        if change == 'identity': row['context']['grounded_role'] = 'marisa_god'
    with pytest.raises(ValueError): driver.role_counts(rows)


def test_budget_smokes_and_cli_never_imply_bc_or_training_on_import():
    assert driver.effective_target(800,None) == 800
    assert driver.effective_target(800,0) == 0
    assert driver.effective_target(800,4) == 4
    for target in (0,3,801,804):
        with pytest.raises(ValueError): driver.effective_target(target,None)
    args=driver.parser().parse_args(['--checkpoint','model.zip','--checkpoint-sha','a'*64,
        '--parent-games','5000','--output','P:/SokuRL/runs/new','--smoke','0'])
    assert args.target == 800 and args.smoke == 0


def write_zip(path, data, optimizer=True):
    with zipfile.ZipFile(path,'w') as archive:
        archive.writestr('data',json.dumps(data))
        archive.writestr('policy.pth','policy')
        if optimizer: archive.writestr('policy.optimizer.pth','optimizer')


def test_classifier_rejects_wrong_schema_and_missing_optimizer(tmp_path):
    p=tmp_path/'model.zip'
    data=dict(policy_kwargs=dict(features_extractor_class='CurrentFeatures1547'))
    write_zip(p,data)
    assert driver.checkpoint_kind(p) == 'factual'
    write_zip(p,dict(data,grounding_contract='id_preserving_physical_prediction_v1'))
    assert driver.checkpoint_kind(p) == 'grounded'
    write_zip(p,dict(data,grounding_contract='unknown'))
    with pytest.raises(ValueError): driver.checkpoint_kind(p)
    write_zip(p,data,optimizer=False)
    with pytest.raises(ValueError): driver.checkpoint_kind(p)


def test_loader_injection_never_falls_back_after_grounded_load_failure():
    calls=[]
    class Loader:
        @classmethod
        def from_factual(cls,path,env,seed):
            calls.append(('convert',path,env,seed)); return 'converted'
        @classmethod
        def load(cls,*args,**kwargs):
            calls.append(('load',)); raise ValueError('corrupt grounded checkpoint')
    assert driver.load_model('source',env='view',seed=5,model_class=Loader,
                             classifier=lambda p:'factual') == 'converted'
    with pytest.raises(ValueError,match='corrupt'):
        driver.load_model('source',model_class=Loader,classifier=lambda p:'grounded')
    assert [c[0] for c in calls] == ['convert','load']


class FakeModel:
    def __init__(self):
        self.weights = dict(weight=torch.tensor([1.,2.]))
        self.adam = dict(state={0:dict(step=torch.tensor(17.), exp_avg=torch.tensor([.4]))},
                         param_groups=[dict(params=[0],lr=.00003)])
        self.policy = SimpleNamespace(state_dict=lambda:self.weights,
            optimizer=SimpleNamespace(state_dict=lambda:self.adam))
        self.num_timesteps, self._n_updates = 100, 4

    def save(self,path):
        torch.save(dict(weights=self.weights,adam=self.adam,steps=self.num_timesteps,updates=self._n_updates),path)

    @classmethod
    def load(cls,path,**kwargs):
        random.random(); np.random.random(); torch.rand(1)
        saved=torch.load(path,weights_only=True)
        model=cls(); model.weights=saved['weights']; model.adam=saved['adam']
        model.num_timesteps,model._n_updates=saved['steps'],saved['updates']
        return model


def test_roundtrip_covers_adam_counters_and_preserves_sampling_rng(tmp_path):
    from soku_rl.rl.source_training import tree_equal
    model=FakeModel(); before=driver.rng_state()
    restored=driver.save_verified(model,tmp_path/'model.zip',model_class=FakeModel)
    assert tree_equal(model.adam,restored.adam)
    after=driver.rng_state()
    assert before['python'] == after['python']
    assert torch.equal(before['torch'],after['torch'])
    assert before['numpy'][0] == after['numpy'][0] and before['numpy'][2:] == after['numpy'][2:]
    np.testing.assert_array_equal(before['numpy'][1],after['numpy'][1])
    class WrongAdam(FakeModel):
        @classmethod
        def load(cls,path,**kwargs):
            m=super().load(path,**kwargs); m.adam['state'][0]['step']+=1; return m
    with pytest.raises(RuntimeError,match='roundtrip'):
        driver.save_verified(model,tmp_path/'bad.zip',model_class=WrongAdam)


def report(games):
    return dict(training_games=games,checkpoints=[],milestones={},parent_games=5000,
                discarded_native=[],discarded_rollouts=[])


def test_publication_records_actual_crossing_count_and_keeps_old_receipt_on_failure(tmp_path):
    model=FakeModel(); state=report(games_at([51,50,50,50]))
    verify=lambda m,p:driver.save_verified(m,p,model_class=FakeModel)
    receipt=driver.publish_checkpoint(model,tmp_path,state,'full_update',verifier=verify)
    assert receipt['completed_games'] == 201
    assert state['milestones']['200']['completed_games'] == 201
    assert driver.read_json(receipt['receipt']) == receipt
    assert driver.read_json(receipt['ledger'])['games'] == state['training_games']
    assert driver.digest(receipt['path']) == receipt['sha256']
    def fail(model,path):
        path.write_bytes(b'incomplete'); raise RuntimeError('failed verification')
    with pytest.raises(RuntimeError,match='verification'):
        driver.publish_checkpoint(model,tmp_path,state,'full_update',verifier=fail)
    assert driver.read_json(tmp_path/'latest-checkpoint.json') == receipt
    assert len(state['checkpoints']) == 1
    assert not (tmp_path/'checkpoints/000002/receipt.json').exists()


def test_completed_pilot_is_charged_and_inconsistent_ledger_rejected(tmp_path):
    state=report(games_at([1]*4)); model=FakeModel()
    receipt=driver.publish_checkpoint(model,tmp_path,state,'fresh_match_boundary',
        verifier=lambda m,p:driver.save_verified(m,p,model_class=FakeModel))
    final=tmp_path/'final.zip'; final.write_bytes(Path(receipt['path']).read_bytes())
    state.update(schema=driver.SCHEMA,status='PASS_TRAINING',dll_restored=True,seed=17,
        roles=list(driver.ROLES),stage_target=4,final_sha256=receipt['sha256'],
        final_checkpoint_receipt=receipt['receipt'])
    (tmp_path/'report.json').write_text(json.dumps(state))
    args=SimpleNamespace(previous_completed=tmp_path,seed=17,parent_games=5000,
                         checkpoint=final,checkpoint_sha=receipt['sha256'])
    previous,_=driver.previous_stage(args,800)
    assert len(previous)==4 and 800-len(previous)==796
    state['training_games'][0]['frame']=101
    (tmp_path/'report.json').write_text(json.dumps(state))
    with pytest.raises(ValueError,match='ledger differs'):
        driver.previous_stage(args,800)


def test_timing_removes_temporary_method_even_when_update_fails():
    class Model:
        def train(self): raise RuntimeError('failure')
    model=Model()
    with pytest.raises(RuntimeError):
        with driver.measure_update(model) as timer:
            model.train()
    assert 'train' not in model.__dict__ and timer['seconds'] >= 0


def test_native_identity_requires_all_distinct_assigned_processes(monkeypatch,tmp_path):
    import psutil
    exe=str((tmp_path/'th123.exe').resolve())
    processes=[SimpleNamespace(pid=i,info=dict(name='th123.exe',exe=exe,create_time=i)) for i in range(4)]
    monkeypatch.setattr(psutil,'process_iter',lambda fields:processes)
    assert len(driver.native_processes(tmp_path,4))==4
    processes.pop()
    with pytest.raises(RuntimeError,match='Expected4|Expected 4'):
        driver.native_processes(tmp_path,4)
