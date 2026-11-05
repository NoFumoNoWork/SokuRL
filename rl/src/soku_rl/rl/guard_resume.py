"""Completed-stage PPO continuation; fresh native matches, retained optimizer."""
from pathlib import Path
import numpy as np
import torch
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from soku_rl.rl.recurrent_action63 import Action63RecurrentPPO
from soku_rl.rl.source_training import tree_equal
from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.settlement_labels import read_json,sha256,check_file

ROOT=Path(__file__).resolve().parents[4]


def remaining_quota(previous,requested,cap=2000):
    if type(previous) is not int or type(requested) is not int or not 0<=previous<cap or requested<1:
        raise ValueError('Explicit completed-stage and positive episode counts required')
    # Two lanes may terminate together; reserve one episode below the hard cap.
    if previous+requested>cap-1:raise ValueError('Two-lane quota needs one-game headroom below hard cap2000')
    return requested


def resume_completed_ppo(folder,checkpoint,env,reference_sha256):
    folder=Path(folder).resolve();checkpoint=Path(checkpoint).resolve()
    if not folder.is_relative_to(ROOT/'rl/runs') or checkpoint!=folder/'final.zip':
        raise ValueError('Only an explicit completed project-local final checkpoint can continue')
    report=read_json(folder/'report.json')
    if report.get('key_retention') is not None:
        raise ValueError('Key retention joint optimizer/schedule resume is not validated')
    if (report['status']!='PASS_BOUNDED_GUARD_ANCHORED_PPO' or not report['checkpoint_restore']
            or not report['private_dll_restored'] or report['teacher_controls_student']):
        raise ValueError('Source PPO stage did not pass complete execution/evaluation acceptance')
    reference=report.get('reference_bc_sha256',report['checkpoint_sha256'])
    if reference!=reference_sha256:raise ValueError('Frozen BC reference changed')
    if report['guard_bc_coefficient']!=.1 or report['guard_bc_learning_rate']!=.001:
        raise ValueError('Guard anchor settings changed')
    identity=read_json(folder/'identity.json')
    for name,digest in identity['files'].items():
        # The completed driver's new budget/resume flags are the only migration.
        # Retain its old bytes and hash, and verify every other executable dependency.
        check_file(folder/'code'/name,digest)
        if name!='rl/tools/train_hit_guard.py':check_file(ROOT/name,digest)
    source=Action63RecurrentPPO.load(checkpoint,device='cpu')
    if (source._n_updates!=report['ppo_updates'] or
            parameter_hash(source.policy)!=report['cycles'][-1]['parameter_hash'] or
            not source.policy.optimizer.state):
        raise ValueError('Source policy/optimizer/update receipt does not agree')
    model=Action63RecurrentPPO.load(checkpoint,env=env,device='cpu',force_reset=True)
    if (parameter_hash(source.policy)!=parameter_hash(model.policy) or
            not tree_equal(source.policy.optimizer.state_dict(),model.policy.optimizer.state_dict()) or
            (source.num_timesteps,source._n_updates)!=(model.num_timesteps,model._n_updates)):
        raise ValueError('Continuation changed policy, Adam state or counters')
    # Trusted self-generated local artifact only. It also contains numpy history;
    # that history is deliberately discarded at the fresh-match stage boundary.
    guard_path=folder/'guard-state.pt'
    guard=torch.load(guard_path,map_location='cpu',weights_only=False)
    if guard['updates']!=report['guard_bc_updates']:raise ValueError('Guard optimizer/counter receipt differs')
    model.rollout_buffer.reset();model._last_obs=None
    model._last_episode_starts=np.ones(env.num_envs,bool)
    shape=(1,env.num_envs,model.policy.lstm_actor.hidden_size)
    zero=lambda:tuple(torch.zeros(shape,device=model.device) for _ in range(2))
    model._last_lstm_states=RNNStates(zero(),zero())
    completed=report.get('cumulative_training_games',len(report['training_games']))
    cycles=report.get('completed_cycles_before',0)+len(report['cycles'])
    return model,guard,dict(source_run=str(folder),source_checkpoint_sha256=sha256(checkpoint),
        source_report_sha256=sha256(folder/'report.json'),guard_state_sha256=sha256(guard_path),
        policy_parameter_hash=parameter_hash(model.policy),adam_state_exact=True,
        previous_completed_games=completed,previous_completed_cycles=cycles,
        previous_num_timesteps=model.num_timesteps,previous_ppo_updates=model._n_updates,
        fresh_matches_and_zero_lstm=True,old_rollout_discarded=True,
        in_flight_native_restore_claimed=False,rng='Explicit new stage seed; not bitwise uninterrupted native execution')
