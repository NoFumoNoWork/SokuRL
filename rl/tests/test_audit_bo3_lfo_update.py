"""Offline synthetic bundle/checkpoint acceptance; never launches a native game."""
import json

import gymnasium as gym
import numpy as np
import pytest
import torch
from gymnasium import spaces

from audit_bo3_lfo_update import audit, file_sha, state_sha
from soku_rl.rl.factual65_policy import CardFactualPPO, CardFactualPolicy
from test_grounded_ppo import observations


@pytest.fixture
def bundle(tmp_path):
    x = observations(9)
    starts = np.zeros(9,bool); starts[[0,5]] = True
    data = tmp_path/'synthetic.npz'
    np.savez(data,observations=x,episode_starts=starts,rows=np.array([3,8]),
             actions=np.array([63,64]),legal_masks=np.ones((2,65),bool))
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps(dict(schema='bo3_lfo_dataset_v1',synthetic=True,
        teacher_actions_used_for_labels=False,accepted_for='pilot',data_file=data.name,
        data_sha256=file_sha(data))),encoding='utf-8')
    return manifest, file_sha(manifest)


def checkpoint(path):
    class Env(gym.Env):
        observation_space=spaces.Box(-np.inf,np.inf,(1547,),np.float32)
        action_space=spaces.Discrete(65)
    torch.set_num_threads(1)
    model = CardFactualPPO(CardFactualPolicy,Env(),n_steps=8,batch_size=8,
                           n_epochs=1,gamma=1,device='cpu',seed=42)
    # Nonempty known Adam state without any PPO/model update.
    for p in model.policy.parameters():
        model.policy.optimizer.state[p] = dict(step=torch.tensor(7.),
            exp_avg=torch.full_like(p,.001),exp_avg_sq=torch.full_like(p,.002))
    model.num_timesteps=1234; model._n_updates=7
    model.save(path)


def test_synthetic_actual_bundle_checkpoint_roundtrip_and_source_preservation(tmp_path,bundle):
    source = tmp_path/'source.zip'; checkpoint(source)
    before = source.read_bytes()
    manifest, digest = bundle
    result = audit(manifest,digest,source,tmp_path/'audit',synthetic=True)
    assert result['status'] == 'PASS', result
    assert result['synthetic'] and result['evidence_kind'] == 'synthetic'
    assert result['prefix_lengths'] == [4,4]  # Second episode does not burn earlier match.
    assert result['labels'] == [63,64]
    assert all(result['checks'].values())
    assert result['source_unchanged'] and result['bundle_unchanged']
    assert source.read_bytes() == before
    assert result['lfo_steps'] == 1 and result['ppo_updates'] == result['native_games'] == 0
    assert result['before']['nll'] > result['after']['nll']
    saved = json.loads((tmp_path/'audit/report.json').read_text())
    assert saved == result
    assert file_sha(tmp_path/'audit/updated.zip') == result['updated_sha256']


@pytest.mark.parametrize('failure', ['manifest_sha', 'data_sha', 'formal', 'synthetic_flag'])
def test_invalid_bundle_rejected_before_model_load_or_output(tmp_path,bundle,failure):
    manifest, digest = bundle
    source = tmp_path/'source.zip'; source.write_bytes(b'not loaded')
    if failure == 'manifest_sha': digest = '0'*64
    if failure == 'data_sha': (tmp_path/'synthetic.npz').write_bytes(b'altered')
    with pytest.raises(ValueError):
        audit(manifest,digest,source,tmp_path/'audit',formal=failure=='formal',
              synthetic=failure!='synthetic_flag')
    assert not (tmp_path/'audit').exists()
    assert source.read_bytes() == b'not loaded'


def test_existing_output_never_overwritten(tmp_path,bundle):
    source = tmp_path/'source.zip'; source.write_bytes(b'untouched')
    with pytest.raises(ValueError,match='Fresh output'):
        audit(*bundle,source,tmp_path,synthetic=True)
    assert source.read_bytes() == b'untouched'


def test_bit_digest_detects_signed_zero_and_optimizer_changes():
    assert state_sha(torch.tensor([0.])) != state_sha(torch.tensor([-0.]))
    assert state_sha({'step':7,'x':torch.ones(2)}) == state_sha({'x':torch.ones(2),'step':7})
    assert state_sha({'step':7}) != state_sha({'step':8})
