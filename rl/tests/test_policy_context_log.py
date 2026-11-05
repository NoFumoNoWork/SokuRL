import gzip,json
import numpy as np
import torch
from test_recurrent_action63 import model,obs
from soku_rl.rl.policy_context_log import PolicyContextLog
from soku_rl.rl.ppo import parameter_hash


def test_logger_keeps_exact_pre_action_inputs_without_rng_or_policy_changes(tmp_path):
    m=model();m._last_episode_starts=np.ones(2,bool)
    logger=PolicyContextLog(tmp_path);logger.init_callback(m)
    values=np.stack([obs(),obs()]);events=[dict(kind='HIT_RESOLUTION',frame=4,damage=123)]
    infos=[dict(frame=4,learner_seat=seat,segment=1,
                decision_frame_infos=[dict(native_combat_events=events)]) for seat in (0,1)]
    p=parameter_hash(m.policy);rng=torch.get_rng_state().clone()
    logger.on_rollout_start();logger.locals=dict(obs_tensor=torch.tensor(values),actions=np.array([5,6]),
        dones=np.zeros(2,bool),infos=infos)
    assert logger.on_step()
    logger.on_training_end()
    assert p==parameter_hash(m.policy) and torch.equal(rng,torch.get_rng_state())
    data=np.load(tmp_path/'rollout-00001.npz');np.testing.assert_array_equal(data['obs'][0],values)
    assert data['actions'].tolist()==[[5,6]]
    receipt=json.loads((tmp_path/'rollout-00001.json').read_text());assert not receipt['full_rollout']
    with gzip.open(tmp_path/'rollout-00001.jsonl.gz','rt') as stream:rows=[json.loads(line) for line in stream]
    assert rows[0]['events']==events and len(rows)==2
    assert rows[0]['segment']==1 and 'training_context' not in rows[0]


def test_optional_exact_training_tensors_only_for_completed_rollout(tmp_path):
    m=model();m._last_episode_starts=np.ones(2,bool)
    logger=PolicyContextLog(tmp_path,training_tensors=True);logger.init_callback(m)
    logger.on_rollout_start()
    for i in range(m.n_steps):
        logger.locals=dict(obs_tensor=torch.tensor(np.stack([obs(),obs()])),actions=np.array([5,6]),dones=np.zeros(2,bool),
            infos=[dict(frame=(i+1)*4,learner_seat=j,segment=1,decision_frame_infos=[dict(native_combat_events=[])]) for j in (0,1)])
        logger.on_step()
    b=m.rollout_buffer;b.full=True;b.advantages[:]=np.arange(b.advantages.size).reshape(b.advantages.shape)
    before=parameter_hash(m.policy);rng=torch.get_rng_state().clone();logger.on_rollout_end()
    z=np.load(tmp_path/'rollout-00001.training.npz')
    np.testing.assert_array_equal(z['advantages'],b.advantages)
    assert z['hidden_states_pi'].shape==b.hidden_states_pi[0].shape
    assert parameter_hash(m.policy)==before and torch.equal(rng,torch.get_rng_state())
    receipt=json.loads((tmp_path/'rollout-00001.json').read_text())
    assert receipt['training_tensors']['sha256']
